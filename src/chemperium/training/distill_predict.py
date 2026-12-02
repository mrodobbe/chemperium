"""Load trained distillation models and predict text embeddings from SMILES.

Provides the :class:`DistilledPredictor` class which loads a saved
distillation model directory and predicts SentenceTransformer-equivalent
embeddings directly from molecular graphs — no LLM or text encoder needed.

Example::

    predictor = DistilledPredictor("/path/to/distill_model")
    embeddings = predictor.predict(["CCO", "CC(=O)O"])
    # embeddings.shape == (2, 384)  # for MiniLM
"""

import json
import logging
import os
from typing import Any, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn

from chemperium.data.load_data import DataLoader as ChemperiumDataLoader
from chemperium.inp import InputArguments
from chemperium.model.mpnn import MPNN
from chemperium.molecule.batch import create_data_loader
from chemperium.utils.safe_io import load_model_safe

logger = logging.getLogger("chemperium.training.distill_predict")


class DistilledPredictor:
    """Predict text embeddings from SMILES using a distilled MPNN.

    Loads a trained distillation model (single or ensemble) from a directory
    containing ``distill_config.json`` and SafeTensors weight files.  Follows
    the same pattern as :class:`~chemperium.training.represent.Representation`.

    Args:
        model_dir: Path to directory with distill_config.json and model weights.

    Example::

        >>> predictor = DistilledPredictor("./distill_model")
        >>> embs = predictor.predict(["CCO", "c1ccccc1"])
        >>> embs.shape
        (2, 384)
    """

    def __init__(self, model_dir: str) -> None:
        """Initialize the distilled-text-embedding predictor.

        The model weights themselves are loaded lazily on the first
        :meth:`predict` call so a sample graph can be used to infer the
        feature dimensions.

        Args:
            model_dir: Path to a directory containing
                ``distill_config.json`` and the SafeTensors weight files.
        """
        self.model_dir = model_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load config
        config_path = os.path.join(model_dir, "distill_config.json")
        with open(config_path) as f:
            self.config = json.load(f)

        self.embedding_dim: int = self.config["embedding_dim"]
        self.is_ensemble: bool = self.config.get("ensemble", False)
        self.n_folds: int = self.config.get("n_folds", 1)
        self.text_encoder_model: str = self.config.get("text_encoder_model", "")

        logger.info(
            "DistilledPredictor loaded from %s (dim=%d, ensemble=%s, folds=%d)",
            model_dir, self.embedding_dim, self.is_ensemble, self.n_folds,
        )

        # Models are lazily loaded on first predict call (need sample graph)
        self._models: Optional[List[nn.Module]] = None

    def _build_mpnn(self, sample_graph: Any) -> nn.Module:
        """Build a distillation MPNN from the saved config."""
        arch = self.config["architecture"]
        kwargs = dict(
            d_atoms=sample_graph.atom_features.shape[1],
            d_bonds=sample_graph.bond_representations.shape[1],
            d_out=self.embedding_dim,
            hidden_message=arch["hidden_message"],
            representation_size=arch["representation_size"],
            depth=arch["depth"],
            hidden_size=arch["hidden_size"],
            layers=arch["num_layers"],
            include_3d=False,
            mean_readout=True,
            mfd=False,
            activation="linear",
            hidden_activation=arch["hidden_activation"],
            message_activation=arch.get("message_activation", "ReLU"),
            dropout=arch["dropout"],
            batch_normalization=arch.get("batch_normalization", False),
            l2_value=arch["l2"],
        )
        return MPNN(**kwargs)

    def _load_models(self, sample_graph: Any) -> List[nn.Module]:
        """Load model weight files, building the architecture from a sample graph."""
        models = []
        if self.is_ensemble:
            for i in range(self.n_folds):
                path = os.path.join(self.model_dir, f"model_{i}.safetensors")
                if not os.path.exists(path):
                    break
                m = self._build_mpnn(sample_graph)
                m = load_model_safe(path, m)
                m.to(self.device)
                m.eval()
                models.append(m)
            logger.info("Loaded %d ensemble distillation models", len(models))
        else:
            path = os.path.join(self.model_dir, "model.safetensors")
            m = self._build_mpnn(sample_graph)
            m = load_model_safe(path, m)
            m.to(self.device)
            m.eval()
            models.append(m)
        return models

    def predict(
        self,
        smiles: Union[str, List[str]],
        batch_size: int = 64,
    ) -> np.ndarray:
        """Predict text embeddings from SMILES strings.

        Args:
            smiles: A single SMILES or a list of SMILES.
            batch_size: Batch size for inference.

        Returns:
            Array of shape (n_molecules, embedding_dim).
        """
        if isinstance(smiles, str):
            smiles = [smiles]

        from chemperium.data.load_test_data import read_csv, TestInputArguments

        test_inp = TestInputArguments("2d")
        test_inp.property = ["dummy"]
        test_inp.save_dir = self.model_dir
        test_inp.batch_size = batch_size

        df = read_csv(test_inp, smiles=smiles)

        dl = ChemperiumDataLoader(input_pars=test_inp, transfer=False, test=True, df=df)
        graphs = dl.graphs

        return self.predict_from_graphs(graphs, batch_size)

    def predict_from_graphs(
        self,
        graphs: List[Any],
        batch_size: int = 64,
    ) -> np.ndarray:
        """Predict text embeddings from pre-built molecular graphs.

        Args:
            graphs: List of Mol3DGraph objects.
            batch_size: Batch size for inference.

        Returns:
            Array of shape (n_molecules, embedding_dim).
        """
        if not graphs:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        # Lazy model loading
        if self._models is None:
            self._models = self._load_models(graphs[0])

        dummy_y = np.zeros((len(graphs), self.embedding_dim), dtype=np.float32)
        loader = create_data_loader(
            graphs, dummy_y, batch_size=batch_size, shuffle=False,
        )

        all_model_preds = []
        for model in self._models:
            preds = []
            with torch.no_grad():
                for batch in loader:
                    (atom_f, bond_f, bond_pairs, xyz, bond_n, atom_n,
                     atom_bond_n, mol_f, _) = batch
                    atom_f = atom_f.to(self.device); bond_f = bond_f.to(self.device)
                    bond_pairs = bond_pairs.to(self.device); xyz = xyz.to(self.device)
                    bond_n = bond_n.to(self.device); atom_n = atom_n.to(self.device)
                    atom_bond_n = atom_bond_n.to(self.device); mol_f = mol_f.to(self.device)
                    p = model(atom_f, bond_f, bond_pairs, xyz,
                              bond_n, atom_n, atom_bond_n, mol_f)
                    preds.append(p.cpu().numpy())
            all_model_preds.append(np.concatenate(preds, axis=0))

        return np.mean(all_model_preds, axis=0).astype(np.float32)

    def save_embeddings(
        self,
        smiles: List[str],
        output_path: str,
        batch_size: int = 64,
    ) -> None:
        """Predict and save embeddings as .npz with SMILES for alignment.

        Args:
            smiles: List of SMILES strings.
            output_path: Output .npz file path.
            batch_size: Batch size for inference.
        """
        embeddings = self.predict(smiles, batch_size=batch_size)
        smiles_array = np.array(smiles, dtype=object)
        np.savez(output_path, X=embeddings, smiles=smiles_array)
        logger.info("Saved %s embeddings to %s", embeddings.shape, output_path)

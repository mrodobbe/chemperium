"""Unified predictor that auto-detects model architecture.

Provides a single ``Predictor`` class and convenience ``predict()`` function
that work with any Chemperium model type: standard MPNN/FFN, distillation,
embedding and fusion models.  Architecture is inferred from config files in the model
directory.
"""

import json
import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from chemperium.utils.safe_io import load_config_json


def detect_model_type(model_dir: str) -> str:
    """Auto-detect model architecture from config files in *model_dir*.

    Detection priority:

    1. ``distill_config.json`` exists → ``"distillation"``
    2. ``mpnn_model/`` + ``distill_model/`` subdirs → ``"fusion"``
    3. ``model_config.json`` with ``model_type`` starting with ``"Fusion"`` → ``"fusion"``
    4. ``model_config.json`` with MPNN / NeuralNetwork → ``"standard"``
    5. Otherwise → ``FileNotFoundError``

    Args:
        model_dir: Path to saved model directory.

    Returns:
        One of ``"distillation"``, ``"fusion"``, ``"embedding"``, ``"standard"``.

    Raises:
        FileNotFoundError: If no recognisable config is found.
    """
    d = Path(model_dir)

    if (d / "distill_config.json").exists():
        return "distillation"

    if (d / "mpnn_model").is_dir() and (d / "distill_model").is_dir():
        return "fusion"

    config_path = d / "model_config.json"
    if config_path.exists():
        with open(config_path) as f:
            config = json.load(f)
        model_type = config.get("model_type", "")
        if model_type and model_type.startswith("Fusion"):
            return "fusion"
        if config.get("fusion_type") is not None:
            return "fusion"
        if model_type == "EmbeddingFFN":
            return "embedding"
        if model_type in ("MPNN", "NeuralNetwork", None, ""):
            return "standard"

    raise FileNotFoundError(
        f"Cannot detect model type in '{model_dir}'. "
        "Expected one of: model_config.json, "
        "distill_config.json, or mpnn_model/ + distill_model/ subdirs."
    )


class Predictor:
    """Unified predictor that auto-detects architecture and loads models once.

    Models are loaded eagerly during ``__init__`` so that repeated calls to
    :meth:`predict` do not incur loading overhead.

    Args:
        model_dir: Path to the saved model directory.
        device: Torch device string (``"cuda"``, ``"cpu"``).  *None* for
            automatic selection.
        model_type: Override auto-detection (``"standard"``,
            ``"distillation"``, ``"fusion"``, ``"embedding"``).

    Example::

        import chemperium as cp

        predictor = cp.Predictor("./my_model")
        result = predictor.predict(["CCO", "c1ccccc1"])
        print(result["predictions"])
    """

    def __init__(
        self,
        model_dir: str,
        *,
        device: Optional[str] = None,
        model_type: Optional[str] = None,
        mpnn_dir: Optional[str] = None,
        distill_model_dir: Optional[str] = None,
    ) -> None:
        """Initialize the unified predictor and eagerly load model weights.

        See the class docstring for a description of each argument.

        Args:
            distill_model_dir: Explicit path to a distillation model when
                resolving a fusion model whose ``distill_model/``
                subdirectory is missing.

        Raises:
            ValueError: If ``model_type`` is provided but unrecognised.
        """
        self.model_dir = str(model_dir)
        self.model_type = model_type or detect_model_type(self.model_dir)
        self._property_names: Optional[List[str]] = None

        if self.model_type == "standard":
            self._init_standard()
        elif self.model_type == "distillation":
            self._init_distillation()
        elif self.model_type == "fusion":
            self._init_fusion(device=device, mpnn_dir=mpnn_dir,
                              distill_model_dir=distill_model_dir)
        elif self.model_type == "embedding":
            self._init_embedding(device=device, mpnn_dir=mpnn_dir)
        else:
            raise ValueError(f"Unknown model_type '{self.model_type}'")

    # ------------------------------------------------------------------
    # Architecture-specific initialisation
    # ------------------------------------------------------------------

    def _init_standard(self) -> None:
        """Load a standard MPNN / FFN model from ``model_dir``.

        Populates ``self._models`` (single or ensemble), ``self._scaler``,
        ``self._inp``, and ``self._property_names`` for later prediction.
        """
        from chemperium.data.load_test_data import TestInputArguments, load_models

        inp = TestInputArguments()
        inp.save_dir = self.model_dir
        self._models, self._scaler = load_models(inp)
        self._inp = inp
        self._property_names = list(inp.property) if inp.property else None

    def _init_distillation(self) -> None:
        """Wrap a :class:`DistilledPredictor` for text-embedding prediction."""
        from chemperium.training.distill_predict import DistilledPredictor

        self._predictor = DistilledPredictor(self.model_dir)

    def _init_embedding(
        self,
        device: Optional[str],
        mpnn_dir: Optional[str] = None,
    ) -> None:
        """Load an embedding-FFN model (frozen MPNN embeddings + FFN head).

        Resolves the pretrained MPNN, builds the FFN architecture from the
        saved hyperparameters, reconciles property names with the actual
        checkpoint output size, and loads the FFN weights (single or
        ensemble) onto ``self._device``.

        Args:
            device: Torch device string. ``None`` auto-detects CUDA.
            mpnn_dir: Override for the pretrained MPNN directory. Falls
                back to ``config["embedding_dir"]`` when omitted.

        Raises:
            FileNotFoundError: If the MPNN directory cannot be located.
        """
        from chemperium.training.represent import Representation
        from chemperium.model.ffn import NeuralNetwork
        from chemperium.utils.safe_io import load_model_safe
        from chemperium.training.run import get_output_activation_by_task

        self._device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        with open(os.path.join(self.model_dir, "model_config.json")) as f:
            config = json.load(f)
        self._embedding_config = config

        self._property_names = config.get("input_args", {}).get("property")
        task_type = config.get("task_type", "regression")
        params = config["hyperparameters"]
        input_size = config["input_size"]
        embedding_layer = config.get("embedding_layer", "readout")

        # Resolve MPNN directory
        if mpnn_dir is None or not os.path.isdir(mpnn_dir):
            mpnn_dir = config.get("embedding_dir", "")
        if not os.path.isdir(mpnn_dir):
            raise FileNotFoundError(
                f"MPNN embedding directory not found: '{config.get('embedding_dir', '')}'. "
                f"Use mpnn_dir= to specify it."
            )

        self._mpnn_rep = Representation(
            data_location=mpnn_dir, dimension="2d", layer=embedding_layer,
        )

        # Determine output size and activation. Source-of-truth order:
        # explicit config["output_size"] > the saved checkpoint's
        # output_layer.weight shape > heuristic from task_type/property list.
        num_classes = config.get("num_classes")
        output_size = config.get("output_size")
        is_ensemble = config.get("ensemble", False)
        if output_size is None:
            if is_ensemble:
                ckpt_path = os.path.join(self.model_dir, "model_0.safetensors")
            else:
                ckpt_path = os.path.join(self.model_dir, "model.safetensors")
                if not os.path.exists(ckpt_path):
                    ckpt_path = os.path.join(self.model_dir, "model_0.safetensors")
            if os.path.exists(ckpt_path):
                from safetensors import safe_open
                with safe_open(ckpt_path, framework="pt") as f:
                    for key in f.keys():
                        if key.endswith("output_layer.weight"):
                            output_size = int(f.get_tensor(key).shape[0])
                            break
        if output_size is None:
            if task_type == "multiclass" and num_classes:
                output_size = num_classes
            elif task_type in ("multilabel", "regression") and self._property_names:
                output_size = len(self._property_names)
            else:
                output_size = 1

        # Reconcile property names with the actual model output dimension.
        # A historical training bug in multi-target regression silently dropped all
        # columns past the first, so a config can claim 37 properties while the
        # checkpoint only has 1. Truncate so downstream consumers (e.g. CLI's
        # per-property column emission) line up with what the model actually
        # predicts, and warn loudly so the mismatch is visible.
        if (
            self._property_names
            and len(self._property_names) != output_size
            and task_type in ("regression", "multilabel")
        ):
            warnings.warn(
                f"model_config.json lists {len(self._property_names)} properties "
                f"({self._property_names!r}) but the saved checkpoint only has "
                f"output_size={output_size}. The model was likely trained on "
                f"only the first {output_size} target(s). Truncating "
                f"property_names to match.",
                stacklevel=2,
            )
            self._property_names = list(self._property_names[:output_size])

        activation = get_output_activation_by_task(task_type)
        self._embedding_task_type = task_type
        self._embedding_threshold = config.get("optimal_threshold", 0.5)
        ml_thresholds = config.get("optimal_thresholds", None)
        if task_type == 'multilabel' and ml_thresholds is not None:
            self._embedding_threshold = np.array(ml_thresholds).reshape(1, -1)

        def _make_model() -> nn.Module:
            """Construct a fresh FFN head from the embedding hyperparameters.

            Returns:
                Newly instantiated :class:`NeuralNetwork` on
                ``self._device``.
            """
            return NeuralNetwork(
                input_size=input_size,
                output_size=output_size,
                hidden_size=params["hidden_size"],
                num_layers=params["num_layers"],
                hidden_activation=params.get("hidden_activation", "LeakyReLU"),
                activation=activation,
                dropout=params.get("dropout", 0.0),
                batch_normalization=params.get("batch_normalization", False),
                l2=params.get("l2", 0.0),
                bias=params.get("bias", True),
            ).to(self._device)

        self._embedding_models: List[nn.Module] = []
        if is_ensemble:
            n_folds = config.get("n_folds", 10)
            for i in range(n_folds):
                model_path = os.path.join(self.model_dir, f"model_{i}.safetensors")
                if not os.path.exists(model_path):
                    break
                m = _make_model()
                m = load_model_safe(model_path, m)
                m.eval()
                self._embedding_models.append(m)
        else:
            model_path = os.path.join(self.model_dir, "model.safetensors")
            if not os.path.exists(model_path):
                model_path = os.path.join(self.model_dir, "model_0.safetensors")
            m = _make_model()
            m = load_model_safe(model_path, m)
            m.eval()
            self._embedding_models.append(m)

    def _init_fusion(
        self,
        device: Optional[str],
        mpnn_dir: Optional[str] = None,
        distill_model_dir: Optional[str] = None,
    ) -> None:
        """Load a fusion model together with its MPNN and distill sub-models.

        Resolves sub-model directories from explicit arguments,
        ``mpnn_model/`` / ``distill_model/`` subdirectories, sibling
        layouts, then ``config["embedding_dir"]`` / ``distill_model_dir``.
        Builds the fusion architecture (concat or cross-attention) from
        ``params`` and loads weights (single or ensemble).

        Args:
            device: Torch device string. ``None`` auto-detects CUDA.
            mpnn_dir: Override for the pretrained MPNN encoder directory.
            distill_model_dir: Override for the distilled text-embedding
                model directory.

        Raises:
            FileNotFoundError: If neither sub-model directory can be
                located after all fallbacks.
        """
        from chemperium.training.represent import Representation
        from chemperium.training.distill_predict import DistilledPredictor
        from chemperium.utils.safe_io import load_model_safe
        from chemperium.model.fusion import ConcatFusionModel, CrossAttentionFusionModel

        self._device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Load config first — needed for fallback paths
        with open(os.path.join(self.model_dir, "model_config.json")) as f:
            self._fusion_config = json.load(f)
        config = self._fusion_config

        self._property_names = config.get("input_args", {}).get("property")

        # Resolve MPNN directory: explicit arg > subdirectory > config embedding_dir > error
        if mpnn_dir is not None and os.path.isdir(mpnn_dir):
            pass  # use explicit argument
        else:
            mpnn_dir = os.path.join(self.model_dir, "mpnn_model")
        if not os.path.isdir(mpnn_dir):
            mpnn_dir = config.get("embedding_dir", "")
            if not os.path.isdir(mpnn_dir):
                input_args = config.get("input_args", {})
                mpnn_dir = input_args.get("embedding_dir", "")
            if not os.path.isdir(mpnn_dir):
                raise FileNotFoundError(
                    f"MPNN model directory not found. Looked in: "
                    f"'{os.path.join(self.model_dir, 'mpnn_model')}' (subdir) "
                    f"and config 'embedding_dir'. "
                    f"Use Predictor with mpnn_dir= to specify manually, or "
                    f"place the MPNN model in a 'mpnn_model/' subdirectory."
                )

        # Resolve distill directory: explicit arg > subdirectory > sibling > config > error
        if distill_model_dir is not None and os.path.isdir(distill_model_dir):
            pass  # use explicit argument
        else:
            distill_model_dir = os.path.join(self.model_dir, "distill_model")
        if not os.path.isdir(distill_model_dir):
            # Check sibling directory (common layout: parent/model/, parent/distill_model/)
            parent = os.path.dirname(self.model_dir.rstrip(os.sep))
            distill_model_dir = os.path.join(parent, "distill_model")
        if not os.path.isdir(distill_model_dir):
            input_args = config.get("input_args", {})
            distill_model_dir = input_args.get("distill_model_dir", "")
        if not os.path.isdir(distill_model_dir):
            raise FileNotFoundError(
                f"Distilled model directory not found. Looked in: "
                f"'{os.path.join(self.model_dir, 'distill_model')}' (subdir), "
                f"'{os.path.join(parent, 'distill_model')}' (sibling). "
                f"Use Predictor with distill_model_dir= to specify manually, or "
                f"place the distill model in a 'distill_model/' subdirectory."
            )

        # Calibrator
        calibrator_path = os.path.join(self.model_dir, "calibrator.json")
        self._calibrator = None
        if os.path.exists(calibrator_path):
            with open(calibrator_path) as f:
                self._calibrator = json.load(f)

        # Build sub-models
        self._mpnn_rep = Representation(
            data_location=mpnn_dir, dimension="2d", layer="readout"
        )
        self._distiller = DistilledPredictor(distill_model_dir)

        # Fusion model(s)
        from chemperium.training.run import get_output_activation_by_task

        threshold = config.get("optimal_threshold", 0.5)
        ml_thresholds = config.get("optimal_thresholds", None)
        task_type = config.get("task_type", "binary")
        if task_type == 'multilabel' and ml_thresholds is not None:
            self._threshold = np.array(ml_thresholds).reshape(1, -1)
        else:
            self._threshold = threshold
        mpnn_dim = config["mpnn_dim"]
        text_dim = config["text_dim"]
        params = config["hyperparameters"]
        fusion_type = config.get("fusion_type", "concat")
        use_logits = config.get("use_logits", False)
        self._use_logits = use_logits
        activation = "linear" if use_logits else get_output_activation_by_task(
            config.get("task_type", "binary"),
        )
        ModelClass = (
            CrossAttentionFusionModel
            if fusion_type == "cross_attention"
            else ConcatFusionModel
        )

        def _make_model() -> nn.Module:
            """Construct a fresh fusion model from the saved hyperparameters.

            Returns:
                Newly instantiated fusion model on ``self._device``.
            """
            return ModelClass(
                mpnn_dim=mpnn_dim,
                text_dim=text_dim,
                projection_dim=params.get("projection_dim", 128),
                hidden_size=params["hidden_size"],
                num_layers=params["num_layers"],
                output_size=1,
                hidden_activation=params["hidden_activation"],
                activation=activation,
                dropout=params["dropout"],
                l2=params["l2"],
                num_heads=params.get("num_heads", 4),
            ).to(self._device)

        is_ensemble = config.get("ensemble", False)
        self._fusion_models: List[nn.Module] = []
        if is_ensemble:
            n_folds = config.get("n_folds", 10)
            for i in range(n_folds):
                model_path = os.path.join(self.model_dir, f"model_{i}.safetensors")
                if not os.path.exists(model_path):
                    break
                m = _make_model()
                m = load_model_safe(model_path, m)
                m.eval()
                self._fusion_models.append(m)
        else:
            model_path = os.path.join(self.model_dir, "model.safetensors")
            if not os.path.exists(model_path):
                model_path = os.path.join(self.model_dir, "model_0.safetensors")
            m = _make_model()
            m = load_model_safe(model_path, m)
            m.eval()
            self._fusion_models.append(m)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def property_names(self) -> Optional[List[str]]:
        """Property names from model config, or *None* if unavailable."""
        return self._property_names

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(
        self,
        smiles: Union[str, List[str]],
        *,
        xyz: Optional[Union[str, List[str]]] = None,
        batch_size: int = 64,
    ) -> Dict[str, Any]:
        """Run inference on SMILES using pre-loaded models.

        Args:
            smiles: One or more SMILES strings.
            xyz: XYZ coordinate strings (required for 3D models; a model trained on
                generated geometries, ``ff_3d``, generates them the same way when omitted).
            batch_size: Batch size for inference.

        Returns:
            Dictionary with at minimum:

            * ``smiles`` — successfully parsed SMILES
            * ``predictions`` — primary prediction array
            * ``uncertainty`` — ensemble std or *None*
            * ``model_type`` — detected architecture string
            * ``property_names`` — property names or *None*

            Architecture-specific keys are documented in the individual
            ``_predict_*`` methods.
        """
        if isinstance(smiles, str):
            smiles = [smiles]

        if self.model_type == "standard":
            return self._predict_standard(smiles, xyz=xyz, batch_size=batch_size)
        elif self.model_type == "distillation":
            return self._predict_distillation(smiles, batch_size=batch_size)
        elif self.model_type == "fusion":
            return self._predict_fusion(smiles)
        elif self.model_type == "embedding":
            return self._predict_embedding(smiles, batch_size=batch_size)
        else:
            raise ValueError(f"Unknown model_type '{self.model_type}'")

    # ------------------------------------------------------------------
    # Architecture-specific prediction
    # ------------------------------------------------------------------

    def _predict_standard(
        self,
        smiles: List[str],
        *,
        xyz: Optional[Union[str, List[str]]] = None,
        batch_size: int = 64,
    ) -> Dict[str, Any]:
        """Run inference with a standard MPNN / FFN model.

        Args:
            smiles: List of SMILES strings.
            xyz: Optional XYZ coordinate strings for 3D models.
            batch_size: Inference batch size.

        Returns:
            Dictionary containing ``smiles``, ``predictions``,
            ``uncertainty``, ``model_type``, ``property_names``, and the
            raw ``dataframe`` produced by ``test_external_dataset``.
        """
        from chemperium.data.load_test_data import read_csv
        from chemperium.data.load_data import DataLoader
        from chemperium.training.run import test_external_dataset

        inp = self._inp
        inp.batch_size = batch_size

        xyz_list: Optional[List[str]] = None
        if xyz is not None:
            xyz_list = [xyz] if isinstance(xyz, str) else list(xyz)

        df = read_csv(inp, smiles=smiles, xyz_list=xyz_list)

        dl_test = DataLoader(input_pars=inp, transfer=False, test=True, df=df)
        dl_test.scaler = self._scaler

        df_pred = test_external_dataset(
            self._models, self._scaler, inp, dl_test, return_results=True
        )

        # Extract predictions and uncertainty from the DataFrame
        props = self._property_names or []
        pred_cols = [c for c in df_pred.columns if c.endswith("_prediction")]
        unc_cols = [c for c in df_pred.columns if c.endswith("_uncertainty")]

        predictions = df_pred[pred_cols].values if pred_cols else df_pred.values
        uncertainty = df_pred[unc_cols].values if unc_cols else None

        result_smiles = (
            df_pred["smiles"].tolist()
            if "smiles" in df_pred.columns
            else smiles[:len(df_pred)]
        )

        return {
            "smiles": result_smiles,
            "predictions": predictions,
            "uncertainty": uncertainty,
            "model_type": self.model_type,
            "property_names": self._property_names,
            "dataframe": df_pred,
        }

    def _predict_embedding(
        self,
        smiles: List[str],
        *,
        batch_size: int = 64,
    ) -> Dict[str, Any]:
        """Run inference with a pretrained-embedding FFN model.

        Extracts MPNN embeddings, runs each ensemble member, and
        applies the saved threshold for classification tasks.

        Args:
            smiles: List of SMILES strings.
            batch_size: Inference batch size.

        Returns:
            Dictionary with ``smiles``, ``predictions``, ``uncertainty``,
            ``model_type``, ``property_names``, and (classification only)
            ``probabilities`` and ``threshold``.
        """
        from torch.utils.data import TensorDataset, DataLoader as TorchDataLoader

        # Extract MPNN embeddings
        correct_smiles, X_emb = self._mpnn_rep.predict(smiles)

        if len(correct_smiles) == 0:
            return {
                "smiles": [],
                "predictions": np.array([]),
                "uncertainty": None,
                "model_type": self.model_type,
                "property_names": self._property_names,
            }

        all_preds = []
        for model in self._embedding_models:
            model.eval()
            loader = TorchDataLoader(
                TensorDataset(
                    torch.FloatTensor(X_emb),
                    torch.zeros(len(X_emb), 1),
                ),
                batch_size=batch_size,
                shuffle=False,
            )
            preds = []
            with torch.no_grad():
                for X_batch, _ in loader:
                    preds.append(model(X_batch.to(self._device)).cpu().numpy())
            all_preds.append(np.concatenate(preds, axis=0))

        preds_mean = np.mean(all_preds, axis=0)
        uncertainty = np.std(all_preds, axis=0) if len(all_preds) > 1 else None

        task_type = self._embedding_task_type
        if task_type in ("binary", "multilabel"):
            predictions = (preds_mean >= self._embedding_threshold).astype(int)
        else:
            predictions = preds_mean

        result: Dict[str, Any] = {
            "smiles": list(correct_smiles),
            "predictions": predictions,
            "uncertainty": uncertainty,
            "model_type": self.model_type,
            "property_names": self._property_names,
        }
        if task_type in ("binary", "multilabel"):
            result["probabilities"] = preds_mean
            result["threshold"] = self._embedding_threshold

        return result

    def _predict_distillation(
        self,
        smiles: List[str],
        *,
        batch_size: int = 64,
    ) -> Dict[str, Any]:
        """Predict text embeddings via the wrapped :class:`DistilledPredictor`.

        Args:
            smiles: List of SMILES strings.
            batch_size: Inference batch size.

        Returns:
            Dictionary with ``smiles``, ``predictions`` (equal to
            ``embeddings``), ``uncertainty=None``, ``model_type``, and
            ``property_names=None``.
        """
        embeddings = self._predictor.predict(smiles, batch_size=batch_size)
        return {
            "smiles": smiles,
            "predictions": embeddings,
            "uncertainty": None,
            "model_type": self.model_type,
            "property_names": None,
            "embeddings": embeddings,
        }

    def _predict_fusion(
        self,
        smiles: List[str],
    ) -> Dict[str, Any]:
        """Run a fusion model on SMILES, combining MPNN and text embeddings.

        Distilled text embeddings stand in for the LLM at inference, so
        no API call is needed. The optimal threshold from training is
        applied for classification tasks.

        Args:
            smiles: List of SMILES strings.

        Returns:
            Dictionary with ``smiles``, ``predictions``, ``probabilities``,
            ``threshold``, ``uncertainty``, ``per_model``, ``model_type``,
            and ``property_names``.
        """
        # MPNN embeddings
        correct_smiles, X_mpnn = self._mpnn_rep.predict(smiles)
        mpnn_smi_to_idx = {s: i for i, s in enumerate(correct_smiles)}

        # Text embeddings
        X_text = self._distiller.predict(smiles)

        # Align molecules
        keep = [i for i, smi in enumerate(smiles) if smi in mpnn_smi_to_idx]
        final_smiles = [smiles[i] for i in keep]
        mpnn_idx = [mpnn_smi_to_idx[smiles[i]] for i in keep]
        X_mpnn_aligned = X_mpnn[mpnn_idx]
        X_text_aligned = X_text[keep]

        if len(final_smiles) == 0:
            return {
                "smiles": [],
                "predictions": np.array([]),
                "uncertainty": None,
                "model_type": self.model_type,
                "property_names": self._property_names,
                "probabilities": np.array([]),
                "threshold": self._threshold,
            }

        # Predict
        all_preds = []
        with torch.no_grad():
            mpnn_t = torch.FloatTensor(X_mpnn_aligned).to(self._device)
            text_t = torch.FloatTensor(X_text_aligned).to(self._device)
            for m in self._fusion_models:
                raw = m(mpnn_t, text_t)
                if self._use_logits:
                    raw = torch.sigmoid(raw)
                preds = raw.cpu().numpy().flatten()
                all_preds.append(preds)

        preds_mean = np.mean(all_preds, axis=0)

        # Calibrate
        preds_calibrated = self._calibrate(preds_mean)

        result: Dict[str, Any] = {
            "smiles": final_smiles,
            "predictions": (preds_mean >= self._threshold).astype(int),
            "uncertainty": None,
            "model_type": self.model_type,
            "property_names": self._property_names,
            "probabilities_raw": preds_mean,
            "probabilities": preds_calibrated,
            "threshold": self._threshold,
        }
        if len(self._fusion_models) > 1:
            ensemble_std = np.std(all_preds, axis=0)
            confidence = np.clip(1.0 - ensemble_std / 0.5, 0.0, 1.0)
            result["uncertainty"] = ensemble_std
            result["confidence"] = confidence
            result["per_model"] = np.array(all_preds)

        return result

    def _calibrate(self, preds_mean: np.ndarray) -> np.ndarray:
        """Apply probability calibration if a calibrator was loaded."""
        if self._calibrator is None:
            return preds_mean
        method = self._calibrator["method"]
        if method == "platt":
            coef = self._calibrator["coef"]
            intercept = self._calibrator["intercept"]
            logit = coef * preds_mean + intercept
            return 1.0 / (1.0 + np.exp(-logit))  # type: ignore[return-value]
        elif method == "isotonic":
            x_thresholds = np.array(self._calibrator["X_thresholds"])
            y_thresholds = np.array(self._calibrator["y_thresholds"])
            return np.clip(np.interp(preds_mean, x_thresholds, y_thresholds), 0.0, 1.0)
        return preds_mean


def predict(
    model_dir: str,
    smiles: Union[str, List[str]],
    *,
    xyz: Optional[Union[str, List[str]]] = None,
    batch_size: int = 64,
    device: Optional[str] = None,
    model_type: Optional[str] = None,
    mpnn_dir: Optional[str] = None,
    distill_model_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """One-shot prediction: create a :class:`Predictor`, run inference, return results.

    Convenience wrapper for cases where models need not be kept in memory.
    For repeated predictions, instantiate :class:`Predictor` directly.

    Args:
        model_dir: Path to saved model directory.
        smiles: One or more SMILES strings.
        xyz: XYZ coordinate strings (3D models only).
        batch_size: Inference batch size.
        device: Torch device string or *None*.
        model_type: Override auto-detection.
        mpnn_dir: Path to MPNN model (fusion only).
        distill_model_dir: Path to distilled model (fusion only).

    Returns:
        Prediction dictionary — see :meth:`Predictor.predict`.
    """
    predictor = Predictor(
        model_dir,
        device=device,
        model_type=model_type,
        mpnn_dir=mpnn_dir,
        distill_model_dir=distill_model_dir,
    )
    return predictor.predict(
        smiles, xyz=xyz, batch_size=batch_size,
    )

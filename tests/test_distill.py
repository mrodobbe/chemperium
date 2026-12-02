"""Tests for the distillation module.

Tests InputArguments.from_dict(), distillation metrics, and the
DistilledPredictor round-trip (build graph -> predict -> verify shape).
"""

import numpy as np
import pytest
import tempfile
import shutil
from pathlib import Path

from chemperium.inp import InputArguments


# ---------------------------------------------------------------------------
# InputArguments.from_dict
# ---------------------------------------------------------------------------

class TestInputArgumentsFromDict:
    """Tests for the from_dict factory method."""

    def test_defaults_applied(self):
        """from_dict with empty dict should produce all defaults."""
        inp = InputArguments.from_dict({})
        assert inp.batch_size == 128
        assert inp.depth == 6
        assert inp.include_3d is False
        assert inp.simple_features is True
        assert inp.dropout == 0.0
        assert inp.ensemble is False
        assert inp.distill is False
        assert inp.cosine_weight == 0.1

    def test_overrides(self):
        """from_dict should override defaults with provided values."""
        inp = InputArguments.from_dict({
            "input_file": "data.csv",
            "property": ["logP"],
            "batch_size": 64,
            "depth": 4,
            "hidden_size": 256,
            "cosine_weight": 0.5,
        })
        assert inp.input_file == "data.csv"
        assert inp.property == ["logP"]
        assert inp.batch_size == 64
        assert inp.depth == 4
        assert inp.hidden_size == 256
        assert inp.cosine_weight == 0.5
        # Defaults still applied for unspecified fields
        assert inp.dropout == 0.0
        assert inp.patience == 75

    def test_text_encoder_short_name_resolved(self):
        """Short names like 'minilm' should resolve to full HuggingFace IDs."""
        inp = InputArguments.from_dict({"text_encoder_model": "minilm"})
        assert inp.text_encoder_model == "sentence-transformers/all-MiniLM-L6-v2"

    def test_text_encoder_full_name_passthrough(self):
        """Full HuggingFace IDs should pass through unchanged."""
        inp = InputArguments.from_dict({
            "text_encoder_model": "intfloat/e5-large-v2"
        })
        assert inp.text_encoder_model == "intfloat/e5-large-v2"

    def test_transfer_property_defaults_to_property(self):
        """transfer_property should default to property if not set."""
        inp = InputArguments.from_dict({"property": ["Hf"]})
        assert inp.transfer_property == ["Hf"]

    def test_transfer_property_explicit(self):
        """Explicit transfer_property should override."""
        inp = InputArguments.from_dict({
            "property": ["Hf"],
            "transfer_property": ["logP"],
        })
        assert inp.transfer_property == ["logP"]

    def test_has_dir_attribute(self):
        """from_dict should set the dir attribute."""
        inp = InputArguments.from_dict({})
        assert hasattr(inp, "dir")
        assert isinstance(inp.dir, str)

    def test_distillation_defaults(self):
        """Distillation-specific defaults should be set."""
        inp = InputArguments.from_dict({})
        assert inp.distill is False
        assert inp.distill_data is None
        assert inp.distill_model_dir is None
        assert inp.distill_hpo_dir is None
        assert inp.cosine_weight == 0.1


# ---------------------------------------------------------------------------
# evaluate_distillation
# ---------------------------------------------------------------------------

class TestEvaluateDistillation:
    """Tests for the evaluate_distillation metrics function."""

    def test_perfect_predictions(self):
        """Perfect predictions should give MSE=0, cos_sim=1, R2=1."""
        from chemperium.training.distill import evaluate_distillation

        n, d = 50, 384
        rng = np.random.RandomState(42)
        true = rng.randn(n, d).astype(np.float32)
        metrics = evaluate_distillation(true, true)

        assert metrics["mse"] == pytest.approx(0.0, abs=1e-6)
        assert metrics["cosine_similarity_mean"] == pytest.approx(1.0, abs=1e-4)
        assert metrics["mean_r2"] == pytest.approx(1.0, abs=1e-4)
        assert metrics["n_samples"] == n

    def test_random_predictions(self):
        """Random predictions should have low similarity."""
        from chemperium.training.distill import evaluate_distillation

        n, d = 100, 384
        rng = np.random.RandomState(42)
        true = rng.randn(n, d).astype(np.float32)
        preds = rng.randn(n, d).astype(np.float32)

        metrics = evaluate_distillation(preds, true)
        assert metrics["mse"] > 0.1
        assert metrics["cosine_similarity_mean"] < 0.5
        assert metrics["n_samples"] == n

    def test_empty_dimensions_handled(self):
        """Single-dimension embeddings should work."""
        from chemperium.training.distill import evaluate_distillation

        true = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
        preds = np.array([[1.1], [2.1], [3.1]], dtype=np.float32)
        metrics = evaluate_distillation(preds, true)
        assert metrics["n_samples"] == 3
        assert metrics["cosine_similarity_mean"] > 0.99


# ---------------------------------------------------------------------------
# predict_embeddings shape
# ---------------------------------------------------------------------------

class TestPredictEmbeddings:
    """Tests for the predict_embeddings function."""

    def test_output_shape(self):
        """predict_embeddings should return (n_molecules, embedding_dim)."""
        import torch
        from chemperium.training.distill import predict_embeddings, _create_distill_mpnn
        from chemperium.molecule.graph import Mol3DGraph
        from rdkit import Chem

        # Build graphs using InputArguments (Mol3DGraph requires input_pars)
        graph_inp = InputArguments.from_dict({})
        smiles_list = ["C", "CC", "CCO"]
        graphs = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            mol = Chem.AddHs(mol)
            g = Mol3DGraph(mol, smi, graph_inp)
            graphs.append(g)

        embedding_dim = 16
        inp = InputArguments.from_dict({
            "depth": 2,
            "hidden_message": 32,
            "representation_size": 16,
            "hidden_size": 32,
            "num_layers": 2,
            "dropout": 0.0,
            "l2": 0.0,
            "batch_normalization": False,
            "hidden_activation": "ReLU",
        })

        model = _create_distill_mpnn(graphs[0], embedding_dim, inp)
        result = predict_embeddings(model, graphs, batch_size=2)

        assert result.shape == (3, embedding_dim)
        assert result.dtype == np.float32 or result.dtype == np.float64

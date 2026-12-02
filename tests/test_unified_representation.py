"""Tests for the unified representation extractor.

Focuses on dispatch, layer-menu correctness, and input validation. Heavy
components (`DistilledPredictor`, `Representation`,
`_load_ensemble`) are mocked — these are covered by their own test files.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn


# ----------------------------------------------------------------------
# Module-level helpers
# ----------------------------------------------------------------------


class TestSplitSequentialBlocks:
    """Sanity checks for the Sequential-splitter helper used by hooks."""

    def test_splits_on_linear_layers(self):
        from chemperium.training.unified_represent import _split_sequential_blocks

        seq = nn.Sequential(
            nn.Linear(10, 20), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(20, 30), nn.ReLU(),
            nn.Linear(30, 40),
        )
        blocks = _split_sequential_blocks(seq)
        assert len(blocks) == 3
        # Each block starts with a Linear.
        assert all(isinstance(b[0], nn.Linear) for b in blocks)
        # Last block is just a Linear.
        assert len(blocks[-1]) == 1

    def test_empty_sequential(self):
        from chemperium.training.unified_represent import _split_sequential_blocks

        assert _split_sequential_blocks(nn.Sequential()) == []


class TestWalkFcLayers:
    """Test the standalone MPNN FC-walk helper."""

    def _fake_mpnn(self, n_fc: int):
        """Build a tiny fake MPNN-like object exposing fc_layers."""
        mpnn = MagicMock()
        mpnn.fc_layers = nn.ModuleList(
            [nn.Linear(256 if i == 0 else 64, 64) for i in range(n_fc)]
        )
        mpnn.batch_norms = None
        mpnn.dropouts = None
        mpnn.hidden_activation = "ReLU"
        return mpnn

    def test_readout_passthrough(self):
        from chemperium.training.unified_represent import _walk_fc_layers

        mpnn = self._fake_mpnn(3)
        x = torch.randn(2, 256)
        out = _walk_fc_layers(mpnn, x, layer="readout")
        assert torch.equal(out, x)

    def test_penultimate_returns_last_fc(self):
        from chemperium.training.unified_represent import _walk_fc_layers

        mpnn = self._fake_mpnn(3)
        x = torch.randn(2, 256)
        out = _walk_fc_layers(mpnn, x, layer="penultimate")
        assert out.shape == (2, 64)

    def test_fc_layer_index(self):
        from chemperium.training.unified_represent import _walk_fc_layers

        mpnn = self._fake_mpnn(3)
        x = torch.randn(2, 256)
        out = _walk_fc_layers(mpnn, x, layer="readout", fc_layer_index=0)
        assert out.shape == (2, 64)

    def test_fc_layer_index_out_of_range(self):
        from chemperium.training.unified_represent import _walk_fc_layers

        mpnn = self._fake_mpnn(2)
        x = torch.randn(2, 256)
        with pytest.raises(ValueError, match="out of range"):
            _walk_fc_layers(mpnn, x, layer="readout", fc_layer_index=5)

    def test_all_concatenates(self):
        from chemperium.training.unified_represent import _walk_fc_layers

        mpnn = self._fake_mpnn(2)
        x = torch.randn(2, 256)
        out = _walk_fc_layers(mpnn, x, layer="all")
        # readout (256) + fc_0 (64) + fc_1 (64) == 384
        assert out.shape == (2, 256 + 64 + 64)


# ----------------------------------------------------------------------
# UnifiedRepresentation — per-type init dispatch
# ----------------------------------------------------------------------


def _write_distill_config(tmp_path, **overrides):
    cfg = {
        "embedding_dim": 384,
        "ensemble": False,
        "n_folds": 1,
        "text_encoder_model": "all-MiniLM-L6-v2",
        "architecture": {
            "hidden_message": 128, "representation_size": 256,
            "depth": 3, "hidden_size": 512, "num_layers": 3,
            "hidden_activation": "LeakyReLU", "message_activation": "ReLU",
            "dropout": 0.0, "batch_normalization": False, "l2": 0.0,
        },
    }
    cfg.update(overrides)
    (tmp_path / "distill_config.json").write_text(json.dumps(cfg))


def _write_fusion_config(tmp_path, **overrides):
    cfg = {
        "model_type": "Fusion_concat",
        "task_type": "binary",
        "ensemble": False,
        "n_folds": 1,
        "fusion_type": "concat",
        "mpnn_dim": 256,
        "text_dim": 384,
        "input_args": {"property": ["y"]},
        "hyperparameters": {
            "projection_dim": 128,
            "hidden_size": 256,
            "num_layers": 2,
            "hidden_activation": "LeakyReLU",
            "dropout": 0.0, "l2": 0.0,
        },
    }
    cfg.update(overrides)
    (tmp_path / "model_config.json").write_text(json.dumps(cfg))
    (tmp_path / "mpnn_model").mkdir()
    (tmp_path / "distill_model").mkdir()


def _write_embedding_config(tmp_path, **overrides):
    cfg = {
        "model_type": "EmbeddingFFN",
        "task_type": "regression",
        "ensemble": False,
        "n_folds": 1,
        "embedding_dir": str(tmp_path / "mpnn_sub"),
        "embedding_layer": "readout",
        "input_size": 256,
        "input_args": {"property": ["y"]},
        "hyperparameters": {
            "hidden_size": 512, "num_layers": 3,
            "hidden_activation": "LeakyReLU",
            "dropout": 0.0, "l2": 0.0, "bias": True,
        },
    }
    cfg.update(overrides)
    (tmp_path / "model_config.json").write_text(json.dumps(cfg))
    (tmp_path / "mpnn_sub").mkdir(exist_ok=True)


class TestUnifiedRepresentationInit:
    """Dispatch to the correct per-type init based on config files."""

    def test_standard_delegates_to_legacy(self, tmp_path):
        (tmp_path / "model_config.json").write_text(
            json.dumps({"model_type": "MPNN", "input_args": {}})
        )
        legacy_mock = MagicMock()
        legacy_mock.num_fc_layers = 4
        legacy_mock.representation_size = 256
        legacy_mock.hidden_size = 512
        with patch(
            "chemperium.training.represent.Representation", return_value=legacy_mock,
        ) as ctor:
            from chemperium.training.unified_represent import UnifiedRepresentation
            rep = UnifiedRepresentation(str(tmp_path))
        assert rep.model_type == "standard"
        ctor.assert_called_once()
        assert rep._num_fc_layers == 4
        assert rep._fc_hidden_size == 512

    def test_distillation_loads_distilled_predictor(self, tmp_path):
        _write_distill_config(tmp_path)
        distiller_mock = MagicMock()
        distiller_mock.config = {"architecture": {
            "num_layers": 3, "hidden_size": 512, "representation_size": 256}}
        distiller_mock.embedding_dim = 384
        with patch(
            "chemperium.training.distill_predict.DistilledPredictor",
            return_value=distiller_mock,
        ):
            from chemperium.training.unified_represent import UnifiedRepresentation
            rep = UnifiedRepresentation(str(tmp_path))
        assert rep.model_type == "distillation"
        assert rep._embedding_dim == 384
        assert rep._num_fc_layers == 3

    def test_fusion_resolves_subdirs(self, tmp_path):
        _write_fusion_config(tmp_path)
        with patch(
            "chemperium.training.represent.Representation", return_value=MagicMock(),
        ), patch(
            "chemperium.training.distill_predict.DistilledPredictor",
            return_value=MagicMock(),
        ), patch(
            "chemperium.training.unified_represent._load_ensemble",
            return_value=[MagicMock()],
        ):
            from chemperium.training.unified_represent import UnifiedRepresentation
            rep = UnifiedRepresentation(str(tmp_path))
        assert rep.model_type == "fusion"
        assert rep._projection_dim == 128
        assert rep._readout_size == 256
        assert rep._text_dim == 384

    def test_fusion_missing_subdir_raises(self, tmp_path):
        cfg = {"model_type": "Fusion_concat", "fusion_type": "concat",
               "mpnn_dim": 256, "text_dim": 384,
               "input_args": {},
               "hyperparameters": {"projection_dim": 128, "hidden_size": 256,
                                    "num_layers": 2,
                                    "hidden_activation": "LeakyReLU",
                                    "dropout": 0.0, "l2": 0.0}}
        (tmp_path / "model_config.json").write_text(json.dumps(cfg))
        # No mpnn_model/ or distill_model/ subdirs, no embedding_dir in config.
        # detect_model_type returns "fusion" from model_type prefix; init should fail.
        from chemperium.training.unified_represent import UnifiedRepresentation
        with pytest.raises(FileNotFoundError, match="MPNN sub-model"):
            UnifiedRepresentation(str(tmp_path))

    def test_embedding_loads_ffn_ensemble(self, tmp_path):
        _write_embedding_config(tmp_path)
        with patch(
            "chemperium.training.represent.Representation", return_value=MagicMock(),
        ), patch(
            "chemperium.training.unified_represent._load_ensemble",
            return_value=[MagicMock()],
        ):
            from chemperium.training.unified_represent import UnifiedRepresentation
            rep = UnifiedRepresentation(str(tmp_path))
        assert rep.model_type == "embedding"
        assert rep._fc_hidden_size == 512
        assert rep._num_fc_layers == 3


# ----------------------------------------------------------------------
# UnifiedRepresentation — layer-info menus per type
# ----------------------------------------------------------------------


class TestLayerInfo:
    """Each model type exposes its documented layer menu."""

    def test_distillation_layers(self, tmp_path):
        _write_distill_config(tmp_path)
        distiller_mock = MagicMock()
        distiller_mock.config = {"architecture": {
            "num_layers": 3, "hidden_size": 512, "representation_size": 256}}
        distiller_mock.embedding_dim = 384
        with patch(
            "chemperium.training.distill_predict.DistilledPredictor",
            return_value=distiller_mock,
        ):
            from chemperium.training.unified_represent import UnifiedRepresentation
            rep = UnifiedRepresentation(str(tmp_path))
        info = rep.get_layer_info()
        assert info["readout"] == 256
        assert info["penultimate"] == 512
        assert info["output"] == 384
        assert info["text_embedding"] == 384
        assert info["fc_0"] == 512 and info["fc_2"] == 512
        assert info["all"] == 256 + 3 * 512

    def test_fusion_concat_layers(self, tmp_path):
        _write_fusion_config(tmp_path)
        with patch(
            "chemperium.training.represent.Representation", return_value=MagicMock(),
        ), patch(
            "chemperium.training.distill_predict.DistilledPredictor",
            return_value=MagicMock(),
        ), patch(
            "chemperium.training.unified_represent._load_ensemble",
            return_value=[MagicMock()],
        ):
            from chemperium.training.unified_represent import UnifiedRepresentation
            rep = UnifiedRepresentation(str(tmp_path))
        info = rep.get_layer_info()
        assert info["mpnn_readout"] == 256
        assert info["readout"] == 256  # alias
        assert info["text_embedding"] == 384
        assert info["mpnn_proj"] == 128
        assert info["text_proj"] == 128
        assert info["fused"] == 2 * 128  # concat
        assert info["penultimate"] == 256
        assert "fc_0" in info and "fc_1" in info

    def test_fusion_cross_attention_fused_dim(self, tmp_path):
        _write_fusion_config(tmp_path, fusion_type="cross_attention",
                              model_type="Fusion_cross_attention")
        with patch(
            "chemperium.training.represent.Representation", return_value=MagicMock(),
        ), patch(
            "chemperium.training.distill_predict.DistilledPredictor",
            return_value=MagicMock(),
        ), patch(
            "chemperium.training.unified_represent._load_ensemble",
            return_value=[MagicMock()],
        ):
            from chemperium.training.unified_represent import UnifiedRepresentation
            rep = UnifiedRepresentation(str(tmp_path))
        info = rep.get_layer_info()
        # Residual output has projection_dim (128), not 2 * projection_dim.
        assert info["fused"] == 128

    def test_embedding_layers(self, tmp_path):
        _write_embedding_config(tmp_path)
        with patch(
            "chemperium.training.represent.Representation", return_value=MagicMock(),
        ), patch(
            "chemperium.training.unified_represent._load_ensemble",
            return_value=[MagicMock()],
        ):
            from chemperium.training.unified_represent import UnifiedRepresentation
            rep = UnifiedRepresentation(str(tmp_path))
        info = rep.get_layer_info()
        assert info["mpnn_readout"] == 256
        assert info["readout"] == 256
        assert info["penultimate"] == 512
        assert "fc_2" in info


# ----------------------------------------------------------------------
# UnifiedRepresentation — input validation
# ----------------------------------------------------------------------


class TestValidation:
    """Unknown layer names are rejected with a helpful error."""

    def test_unknown_layer_raises(self, tmp_path):
        _write_distill_config(tmp_path)
        distiller_mock = MagicMock()
        distiller_mock.config = {"architecture": {
            "num_layers": 3, "hidden_size": 512, "representation_size": 256}}
        distiller_mock.embedding_dim = 384
        with patch(
            "chemperium.training.distill_predict.DistilledPredictor",
            return_value=distiller_mock,
        ):
            from chemperium.training.unified_represent import UnifiedRepresentation
            rep = UnifiedRepresentation(str(tmp_path))
        # `fused` exists only for fusion models.
        with pytest.raises(ValueError, match="not available"):
            rep.predict(["CCO"], layer="fused")

    def test_legacy_signature_accepted(self, tmp_path):
        (tmp_path / "model_config.json").write_text(
            json.dumps({"model_type": "MPNN", "input_args": {}})
        )
        legacy_mock = MagicMock()
        legacy_mock.num_fc_layers = 2
        legacy_mock.representation_size = 256
        legacy_mock.hidden_size = 512
        with patch(
            "chemperium.training.represent.Representation", return_value=legacy_mock,
        ):
            from chemperium.training.unified_represent import UnifiedRepresentation
            # Old kwargs still work.
            rep = UnifiedRepresentation(
                data_location=str(tmp_path),
                dimension="2d",
                layer="penultimate",
                fc_layer_index=None,
            )
        assert rep._default_layer == "penultimate"
        assert rep.model_type == "standard"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

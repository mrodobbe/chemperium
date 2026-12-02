"""Tests for distilled fusion inference (test_fusion_external)."""

import json
import numpy as np
import pytest
import tempfile
import shutil
import os
from pathlib import Path
from unittest.mock import patch, MagicMock

import torch

from chemperium.inp import InputArguments


class TestTestFusionExternal:
    """Tests for the test_fusion_external function."""

    @pytest.fixture
    def fusion_model_dir(self, tmp_path):
        """Create a temporary fusion model directory with config and weights."""
        from chemperium.model.fusion import ConcatFusionModel
        from chemperium.utils.safe_io import save_model_safe

        mpnn_dim = 16
        text_dim = 8
        model = ConcatFusionModel(
            mpnn_dim=mpnn_dim,
            text_dim=text_dim,
            projection_dim=8,
            hidden_size=16,
            num_layers=2,
            output_size=1,
            hidden_activation="ReLU",
            activation="linear",
            dropout=0.0,
            l2=0.0,
        )

        save_dir = str(tmp_path / "fusion_model")
        os.makedirs(save_dir, exist_ok=True)
        save_model_safe(model, os.path.join(save_dir, "model"))

        config = {
            "model_type": "Fusion_concat",
            "task_type": "binary",
            "num_classes": None,
            "hyperparameters": {
                "hidden_size": 16,
                "num_layers": 2,
                "hidden_activation": "ReLU",
                "dropout": 0.0,
                "l2": 0.0,
                "init_lr": 1e-4,
                "decay": 0.95,
                "batch_size": 32,
                "projection_dim": 8,
                "num_heads": 1,
            },
            "optimal_threshold": 0.5,
            "embedding_layer": "readout",
            "embedding_dir": "",
            "mpnn_dim": mpnn_dim,
            "text_dim": text_dim,
            "fusion_type": "concat",
            "ensemble": False,
            "use_logits": True,
        }
        with open(os.path.join(save_dir, "model_config.json"), "w") as f:
            json.dump(config, f)

        return save_dir, mpnn_dim, text_dim

    def test_fusion_with_precomputed_text(self, fusion_model_dir, tmp_path):
        """Test fusion inference with pre-computed text embeddings (.npz)."""
        import pandas as pd
        from chemperium.training.run import test_fusion_external

        save_dir, mpnn_dim, text_dim = fusion_model_dir
        smiles = ["C", "CC", "CCO", "CCCC"]

        # Create test CSV
        test_csv = str(tmp_path / "test.csv")
        pd.DataFrame({
            "isosmiles": smiles,
            "prop": [0, 1, 0, 1],
        }).to_csv(test_csv, index=False)

        # Create fake text embeddings
        text_emb_path = str(tmp_path / "text_emb.npz")
        np.savez(
            text_emb_path,
            X=np.random.randn(len(smiles), text_dim).astype(np.float32),
            smiles=np.array(smiles, dtype=object),
        )

        # Mock MPNN Representation to avoid loading a real model
        mock_rep = MagicMock()
        mock_rep.predict.return_value = (
            np.array(smiles),
            np.random.randn(len(smiles), mpnn_dim).astype(np.float64),
        )

        with patch("chemperium.training.represent.Representation", return_value=mock_rep):
            df_pred = test_fusion_external(
                save_dir=save_dir,
                test_csv=test_csv,
                mpnn_dir="/fake/mpnn",
                fusion_type="concat",
                prop="prop",
                test_text_emb=text_emb_path,
            )

        assert len(df_pred) == len(smiles)
        assert "prop_prediction" in df_pred.columns
        assert "prop_class" in df_pred.columns
        assert all(df_pred["prop_class"].isin([0, 1]))

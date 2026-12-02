"""
Tests for out-of-fold (OOF) predictions and decision thresholds of ensembles.
"""

import json

import numpy as np
import pandas as pd
import pytest

# (SMILES, binary label: molecular weight > 50)
BINARY_MOLECULES = [
    ("C", 0), ("CC", 0), ("CCC", 0), ("CCCC", 1), ("CCCCC", 1), ("CCCCCC", 1),
    ("CCO", 0), ("CCCO", 1), ("CC(C)C", 1), ("c1ccccc1", 1), ("Cc1ccccc1", 1), ("CCc1ccccc1", 1),
    ("O", 0), ("N", 0), ("CO", 0), ("CN", 0), ("CCN", 0), ("CCCCO", 1),
]


class TestOOFThreshold:
    """Tests for the threshold rule and the saved files."""

    def test_oof_threshold_separable_data_separates_classes(self):
        """Test that the MCC-optimal threshold lies between the two classes of separable data."""
        from chemperium.training.oof import oof_threshold

        thr, score = oof_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        assert 0.2 < thr <= 0.8
        assert score == pytest.approx(1.0)

    def test_save_oof_writes_predictions_and_threshold(self, tmp_path):
        """Test that save_oof writes both files and that the stored threshold reproduces its MCC."""
        from sklearn.metrics import matthews_corrcoef
        from chemperium.training.oof import OOF_PREDICTIONS, OOF_THRESHOLD, save_oof

        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 60)
        p = np.clip(0.3 * y + rng.random(60) * 0.7, 0, 1)
        record = save_oof(str(tmp_path), y, p, np.arange(60) % 3, [f"m{i}" for i in range(60)])

        df = pd.read_csv(tmp_path / OOF_PREDICTIONS)
        assert list(df.columns) == ["smiles", "fold", "y_true", "y_prob"]
        assert len(df) == 60
        with open(tmp_path / OOF_THRESHOLD) as f:
            saved = json.load(f)
        assert saved == record
        assert matthews_corrcoef(y, (p >= saved["optimal_threshold_oof"]).astype(int)) == \
            pytest.approx(saved["metric_value_oof"])


class TestEnsembleOOF:
    """Integration test: OOF files written by training and reproduced afterwards."""

    def test_binary_ensemble_writes_oof_and_post_hoc_reproduces_it(self, tmp_path):
        """Test that a binary ensemble writes OOF files and oof_from_model_dir reproduces them exactly."""
        import chemperium as cp
        from chemperium.training.oof import OOF_PREDICTIONS, OOF_THRESHOLD, oof_from_model_dir

        csv_path = tmp_path / "binary_data.csv"
        pd.DataFrame(BINARY_MOLECULES, columns=["smiles", "is_large"]).to_csv(csv_path, index=False)
        save_dir = tmp_path / "ensemble"

        cp.train(
            input_file=str(csv_path),
            prop="is_large",
            save_dir=str(save_dir),
            input_args={
                "max_epochs": 5, "batch_size": 4, "depth": 2, "hidden_size": 32, "num_layers": 1,
                "representation_size": 16, "hidden_message": 16, "patience": 3, "include_3d": False,
                "simple_features": True, "mean_readout": True, "mfd": False, "rdf": False,
                "activation": "sigmoid", "task_type": "binary", "ensemble": True, "outer_folds": 3,
                "store_models": True,
            }
        )

        native = pd.read_csv(save_dir / OOF_PREDICTIONS)
        with open(save_dir / OOF_THRESHOLD) as f:
            native_thr = json.load(f)["optimal_threshold_oof"]
        assert sorted(native["fold"].unique()) == [0, 1, 2]
        assert native["smiles"].is_unique

        record = oof_from_model_dir(str(save_dir))
        post_hoc = pd.read_csv(save_dir / OOF_PREDICTIONS)
        assert record["check_max_abs_diff"] < 1e-5
        assert np.allclose(native["y_prob"].values, post_hoc["y_prob"].values, atol=1e-6)
        assert record["optimal_threshold_oof"] == pytest.approx(native_thr)

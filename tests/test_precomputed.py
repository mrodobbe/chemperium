"""Tests for --fingerprint precomputed (per-molecule feature vectors from an NPZ keyed by SMILES)."""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from chemperium.inp import InputArguments

TEST_CSV = Path(__file__).parent / "data" / "test_molecules.csv"


def _write_npz(path, smiles, dim=4):
    """NPZ with one row per SMILES, stored in reverse order; the row of smiles[i] holds i+1 in every column."""
    smiles = list(smiles)
    X = np.array([[i + 1.0] * dim for i in range(len(smiles))], dtype=np.float32)
    np.savez(path, X=X[::-1], smiles=np.array(smiles[::-1]))
    return {s: float(i + 1) for i, s in enumerate(smiles)}


def _make_inp(tmp_path, npz):
    return InputArguments.from_dict({
        "input_file": str(TEST_CSV),
        "property": ["mw"],
        "save_dir": str(tmp_path),
        "fingerprint": "precomputed",
        "fingerprint_file": str(npz) if npz else None,
        "task_type": "regression",
    })


class TestPrecomputedFingerprint:
    """Tests for DataLoader._get_precomputed_features."""

    def test_precomputed_npz_rows_follow_csv_order(self, tmp_path):
        """Each molecule gets its own NPZ row, whatever the row order in the NPZ."""
        from chemperium.data.load_data import DataLoader

        smiles = pd.read_csv(TEST_CSV)["smiles"].tolist()
        npz = tmp_path / "emb.npz"
        expected = _write_npz(npz, smiles)
        dl = DataLoader(_make_inp(tmp_path, npz))

        assert dl.x.shape == (len(dl.smiles), 4)
        assert dl.x.dtype == np.float32
        for row, smi in zip(dl.x, dl.smiles):
            assert np.all(row == expected[smi])

    def test_precomputed_missing_smiles_dropped(self, tmp_path):
        """A molecule absent from the NPZ is dropped and recorded as failed; the other rows stay aligned."""
        from chemperium.data.load_data import DataLoader

        df = pd.read_csv(TEST_CSV)
        smiles = df["smiles"].tolist()
        npz = tmp_path / "emb.npz"
        expected = _write_npz(npz, smiles[1:])
        dl = DataLoader(_make_inp(tmp_path, npz))

        assert smiles[0] not in dl.smiles
        assert smiles[0] in dl.failed_molecules
        assert len(dl.smiles) == len(dl.x) == len(dl.y) == len(smiles) - 1
        mw = dict(zip(df["smiles"], df["mw"]))
        for row, smi, y in zip(dl.x, dl.smiles, dl.scaler.inverse_transform(dl.y.reshape(-1, 1)).ravel()):
            assert np.all(row == expected[smi])
            assert y == pytest.approx(mw[smi], rel=1e-5)

    def test_precomputed_no_molecule_found_raises(self, tmp_path):
        """An NPZ that matches none of the molecules is an error."""
        from chemperium.data.load_data import DataLoader

        npz = tmp_path / "emb.npz"
        _write_npz(npz, ["not-a-smiles-in-the-csv"])
        with pytest.raises(KeyError, match="None of the molecules"):
            DataLoader(_make_inp(tmp_path, npz))

    def test_precomputed_without_file_raises(self, tmp_path):
        """--fingerprint precomputed without --fingerprint_file fails with a clear message."""
        from chemperium.data.load_data import DataLoader

        with pytest.raises(ValueError, match="requires --fingerprint_file"):
            DataLoader(_make_inp(tmp_path, None))

"""GauL-HDAD fingerprints: training, prediction and the files they leave behind."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

import chemperium as cp
from chemperium.data.load_data import DataLoader
from chemperium.data.load_test_data import TestInputArguments
from chemperium.inp import InputArguments

SMILES = ["CC", "CCC", "CCCC", "CCCCC", "CCCCCC", "CCO", "CCCO", "CCCCO", "CC(C)C", "CC(C)O",
          "C1CCCC1", "C1CCCCC1", "c1ccccc1", "Cc1ccccc1"]
SMALL = {"max_epochs": 3, "batch_size": 4, "hidden_size": 16, "num_layers": 1, "processors": 1,
         "fingerprint": "hdad", "store_models": True}


def xyz_block(smiles: str) -> str:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    return Chem.MolToXYZBlock(mol)


@pytest.fixture(scope="module")
def table(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("gaul_data") / "data.csv"
    pd.DataFrame({"smiles": SMILES,
                  "xyz": [xyz_block(s) for s in SMILES],
                  "mw": [Descriptors.MolWt(Chem.MolFromSmiles(s)) for s in SMILES]}).to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def xyz_model(table, tmp_path_factory) -> Path:
    save_dir = tmp_path_factory.mktemp("gaul_xyz")
    cp.train(str(table), "mw", str(save_dir), SMALL)
    return save_dir


@pytest.fixture(scope="module")
def ff_model(table, tmp_path_factory) -> Path:
    save_dir = tmp_path_factory.mktemp("gaul_ff")
    cp.train(str(table), "mw", str(save_dir), {**SMALL, "ff_3d": True})
    return save_dir


def test_training_from_xyz_saves_the_mixtures_and_no_plots(xyz_model):
    assert (xyz_model / "gmm_dictionary.json").is_file()
    assert not (xyz_model / "hist").exists() and not (xyz_model / "gmm").exists()


def test_prediction_uses_the_trained_mixtures_and_leaves_them_alone(xyz_model):
    before = (xyz_model / "gmm_dictionary.json").read_bytes()
    listing = sorted(p.name for p in xyz_model.iterdir())
    # two molecules: mixtures fitted on these would have far fewer feature types
    out = cp.Predictor(str(xyz_model)).predict(["CCO", "c1ccccc1"], xyz=[xyz_block("CCO"), xyz_block("c1ccccc1")])
    assert out["smiles"] == ["CCO", "c1ccccc1"] and np.isfinite(out["predictions"]).all()
    assert (xyz_model / "gmm_dictionary.json").read_bytes() == before
    assert sorted(p.name for p in xyz_model.iterdir()) == listing


def test_prediction_without_the_mixtures_fails_and_writes_nothing(xyz_model, tmp_path):
    for f in xyz_model.iterdir():
        if f.name != "gmm_dictionary.json":
            (tmp_path / f.name).write_bytes(f.read_bytes())
    with pytest.raises(FileNotFoundError, match="gmm_dictionary.json"):
        cp.Predictor(str(tmp_path)).predict(["CCO"], xyz=[xyz_block("CCO")])
    assert not (tmp_path / "gmm_dictionary.json").exists()


def test_generated_geometry_keeps_every_molecule(table, tmp_path):
    """The geometry is generated once: fingerprints and targets stay aligned (cyclopentane included)."""
    inp = TestInputArguments()
    inp.test, inp.fingerprint, inp.ff_3d, inp.processors = False, "hdad", True, 1
    inp.input_file, inp.property, inp.save_dir = str(table), ["mw"], str(tmp_path)
    dl = DataLoader(inp)
    assert len(dl.x) == len(dl.y) == len(SMILES) and not dl.failed_molecules
    assert dl.x.shape[1] > 1 and "C1CCCC1" in dl.smiles


def test_model_trained_on_generated_geometry_predicts_from_smiles(ff_model):
    predictor = cp.Predictor(str(ff_model))
    first = predictor.predict(["CCO", "C1CCCC1"])
    assert first["smiles"] == ["CCO", "C1CCCC1"] and np.isfinite(first["predictions"]).all()
    np.testing.assert_allclose(predictor.predict(["CCO", "C1CCCC1"])["predictions"], first["predictions"])
    # coordinates that are supplied are used instead
    given = predictor.predict(["CCO"], xyz=[xyz_block("CCO")])
    assert given["smiles"] == ["CCO"] and np.isfinite(given["predictions"]).all()


def test_prediction_uses_the_channels_of_the_model(table, tmp_path):
    cp.train(str(table), "mw", str(tmp_path), {**SMALL, "angles": False, "dihedrals": False, "radicals": False})
    predictor = cp.Predictor(str(tmp_path))
    assert (predictor._inp.distances, predictor._inp.angles, predictor._inp.dihedrals) == (True, False, False)
    out = predictor.predict(["CCO"], xyz=[xyz_block("CCO")])
    assert np.isfinite(out["predictions"]).all()


def test_no_geometry_is_an_error(table, tmp_path):
    inp = TestInputArguments("2d")
    inp.test, inp.fingerprint = False, "hdad"
    inp.input_file, inp.property, inp.save_dir = str(table), ["mw"], str(tmp_path)
    with pytest.raises(ValueError, match="3D coordinates"):
        DataLoader(inp)


def test_all_three_channels_unless_one_is_chosen(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["chemperium-train", "--fingerprint", "hdad"])
    inp = InputArguments()
    assert inp.distances and inp.angles and inp.dihedrals
    monkeypatch.setattr(sys, "argv", ["chemperium-train", "--fingerprint", "hdad", "--angles"])
    inp = InputArguments()
    assert (inp.distances, inp.angles, inp.dihedrals) == (False, True, False)
    inp = InputArguments.from_dict({"fingerprint": "hdad"})
    assert inp.distances and inp.angles and inp.dihedrals
    assert not InputArguments.from_dict({}).distances


def test_plots_are_written_inside_save_dir(table, tmp_path):
    pytest.importorskip("matplotlib")
    inp = TestInputArguments()
    inp.test, inp.fingerprint, inp.processors = False, "hdad", 1
    inp.plot_hist = inp.plot_gmm = True
    inp.input_file, inp.property, inp.save_dir = str(table), ["mw"], str(tmp_path)
    DataLoader(inp)
    assert list((tmp_path / "hist").glob("*.png")) and list((tmp_path / "gmm").glob("*.png"))

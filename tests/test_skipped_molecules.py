"""Molecules that the DataLoader leaves out are logged with a reason, not written to a file."""

import logging
import os

import pandas as pd

from chemperium.inp import InputArguments

LONG_ALKANE = "C" * 45  # 136 bonds after hydrogens are added: over the limit of graph models


def _load(tmp_path, smiles):
    from chemperium.data.load_data import DataLoader

    csv = tmp_path / "molecules.csv"
    pd.DataFrame({"smiles": smiles, "y": [float(i) for i in range(len(smiles))]}).to_csv(csv, index=False)
    save_dir = tmp_path / "out"
    save_dir.mkdir()
    inp = InputArguments.from_dict({
        "input_file": str(csv),
        "property": ["y"],
        "save_dir": str(save_dir),
        "include_3d": False,
        "simple_features": True,
        "rdf": False,
        "mfd": False,
        "task_type": "regression",
    })
    return DataLoader(inp), save_dir


def test_skipped_molecules_are_recorded_with_a_reason(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="chemperium.data"):
        dl, _ = _load(tmp_path, ["CCO", "not-a-smiles", LONG_ALKANE, "CC(=O)O"])

    assert list(dl.smiles) == ["CCO", "CC(=O)O"]
    assert dl.failed_molecules == ["not-a-smiles", LONG_ALKANE]
    assert dl.failure_reasons["not-a-smiles"] == "SMILES cannot be parsed"
    assert dl.failure_reasons[LONG_ALKANE].startswith("136 bonds")

    messages = [r.getMessage() for r in caplog.records if r.name == "chemperium.data"]
    assert any("not-a-smiles" in m and "SMILES cannot be parsed" in m for m in messages)
    assert any("2 molecule(s) were skipped" in m for m in messages)


def test_no_file_and_no_warning_when_nothing_fails(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="chemperium.data"):
        dl, save_dir = _load(tmp_path, ["CCO", "CC(=O)O", "c1ccccc1"])

    assert dl.failed_molecules == []
    assert dl.failure_reasons == {}
    assert [r for r in caplog.records if r.name == "chemperium.data"] == []
    assert "failed_molecules.txt" not in os.listdir(save_dir)


def test_no_file_when_molecules_are_skipped(tmp_path):
    _, save_dir = _load(tmp_path, ["CCO", "not-a-smiles"])
    assert "failed_molecules.txt" not in os.listdir(save_dir)

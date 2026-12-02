"""Tests for --init_dir (start an MPNN from pretrained weights, e.g. a distilled student)."""

import json

import pytest
import torch
from pathlib import Path

from chemperium.inp import InputArguments

TEST_CSV = Path(__file__).parent / "data" / "test_molecules.csv"
ARCH = {"hidden_message": 16, "representation_size": 12, "depth": 2, "hidden_size": 8, "num_layers": 2,
        "hidden_activation": "ReLU", "message_activation": "LeakyReLU", "dropout": 0.0,
        "batch_normalization": False, "l2": 0.0}


def _inp(tmp_path, **kw):
    cfg = {"input_file": str(TEST_CSV), "property": ["mw"], "save_dir": str(tmp_path),
           "task_type": "regression", "include_3d": False, "simple_features": True, "mean_readout": True,
           "ensemble": True, "outer_folds": 3}
    cfg.update(kw)
    return InputArguments.from_dict(cfg)


def _make_student(tmp_path, dl, n_models=2, d_out=5):
    """A distillation-style directory: distill_config.json + model_i.safetensors with d_out != the task's."""
    from chemperium.model.mpnn import MPNN
    from chemperium.utils.safe_io import save_model_safe

    student = tmp_path / "student"
    student.mkdir()
    g = dl.graphs[0]
    states = []
    for i in range(n_models):
        torch.manual_seed(100 + i)
        m = MPNN(d_atoms=g.atom_features.shape[1], d_bonds=g.bond_representations.shape[1], d_out=d_out,
                 hidden_message=ARCH["hidden_message"], representation_size=ARCH["representation_size"],
                 depth=ARCH["depth"], hidden_size=ARCH["hidden_size"], layers=ARCH["num_layers"],
                 include_3d=False, mean_readout=True, mfd=False, activation="linear",
                 hidden_activation=ARCH["hidden_activation"], message_activation=ARCH["message_activation"],
                 dropout=0.0, batch_normalization=False, l2_value=0.0)
        save_model_safe(m, str(student / f"model_{i}"))
        states.append({k: v.clone() for k, v in m.state_dict().items()})
    with open(student / "distill_config.json", "w") as f:
        json.dump({"task": "distillation", "embedding_dim": d_out, "architecture": ARCH}, f)
    return student, states


class TestInitDir:
    """Tests for training.run.load_init_models."""

    def test_load_init_models_copies_all_but_output_layer(self, tmp_path):
        """Members get the pretrained weights (member i from model_{i mod n}); the output layer fits the task."""
        from chemperium.data.load_data import DataLoader
        from chemperium.training.run import load_init_models

        inp = _inp(tmp_path)
        dl = DataLoader(inp)
        student, states = _make_student(tmp_path, dl)
        models = load_init_models(str(student), dl, inp)

        assert len(models) == 3
        assert inp.depth == ARCH["depth"] and inp.hidden_message == ARCH["hidden_message"]
        for i, m in enumerate(models):
            src = states[i % 2]
            for k, v in m.state_dict().items():
                if k.startswith("output_layer"):
                    assert v.shape[0] == 1  # rebuilt for a single regression target
                else:
                    assert torch.equal(v, src[k]), k
            assert all(p.requires_grad for p in m.parameters())

    def test_load_init_models_freeze_mpnn(self, tmp_path):
        """--init_freeze mpnn freezes message passing and readout, not the FFN head."""
        from chemperium.data.load_data import DataLoader
        from chemperium.training.run import load_init_models

        inp = _inp(tmp_path, init_freeze="mpnn")
        dl = DataLoader(inp)
        student, _ = _make_student(tmp_path, dl)
        m = load_init_models(str(student), dl, inp)[0]

        assert not any(p.requires_grad for p in m.message_passing.parameters())
        assert not any(p.requires_grad for p in m.readout.parameters())
        assert all(p.requires_grad for p in m.output_layer.parameters())

    def test_load_init_models_mismatch_raises(self, tmp_path):
        """Weights that do not fit the network built from the config are an error, not a silent partial load."""
        from chemperium.data.load_data import DataLoader
        from chemperium.training.run import load_init_models

        inp = _inp(tmp_path)
        dl = DataLoader(inp)
        student, _ = _make_student(tmp_path, dl)
        with open(student / "distill_config.json") as f:
            cfg = json.load(f)
        cfg["architecture"]["hidden_message"] = 32
        with open(student / "distill_config.json", "w") as f:
            json.dump(cfg, f)
        with pytest.raises(ValueError, match="do not match"):
            load_init_models(str(student), dl, inp)

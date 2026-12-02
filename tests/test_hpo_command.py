"""The training command that HPO recommends must be one that ``chemperium-train`` accepts and that trains the
optimized model."""

import shlex
import sys
from types import SimpleNamespace
from unittest.mock import patch

from chemperium.inp import InputArguments
from chemperium.training.hpo import generate_training_command

PARAMS = {
    "num_layers": 3, "hidden_size": 128, "dropout": 0.1, "l2": 1e-6, "init_lr": 1e-3, "decay": 0.95,
    "batch_size": 32, "hidden_activation": "ReLU",
    "depth": 4, "hidden_message": 64, "representation_size": 128, "message_activation": "ReLU",
}


def _hpo_settings(**changes):
    settings = dict(input_file="data.csv", property=["logP"], save_dir="hpo", task_type="regression",
                    fingerprint=None, fingerprint_file=None, include_3d=False, simple_features=True,
                    mean_readout=True, rdf=False, mfd=False, num_classes=None)
    settings.update(changes)
    return SimpleNamespace(**settings)


def _parse(command):
    """Parse the command as ``chemperium-train`` does. An unknown option makes argparse exit."""
    argv = shlex.split(command.replace("\\\n", " "))
    assert argv[0] == "chemperium-train"
    with patch.object(sys, "argv", argv):
        return InputArguments()


def test_2d_mpnn_command():
    inp = _parse(generate_training_command(PARAMS, _hpo_settings()))
    assert inp.store_models is True
    assert inp.include_3d is False and inp.simple_features is True and inp.mean_readout is True
    assert inp.fingerprint is None
    assert (inp.depth, inp.hidden_message, inp.representation_size) == (4, 64, 128)
    assert (inp.num_layers, inp.hidden_size, inp.batch_size) == (3, 128, 32)
    assert inp.property == ["logP"] and inp.task_type == "regression"


def test_3d_mpnn_command():
    settings = _hpo_settings(include_3d=True, simple_features=False, rdf=True, mfd=True)
    inp = _parse(generate_training_command(PARAMS, settings))
    assert inp.store_models is True
    assert inp.include_3d is True and inp.simple_features is False
    assert inp.rdf is True and inp.mfd is True


def test_fingerprint_command_does_not_ask_for_coordinates():
    inp = _parse(generate_training_command(PARAMS, _hpo_settings(fingerprint="morgan", task_type="binary")))
    assert inp.store_models is True
    assert inp.fingerprint == "morgan"
    assert inp.include_3d is False
    assert inp.task_type == "binary"

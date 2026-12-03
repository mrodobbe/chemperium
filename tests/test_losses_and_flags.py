"""Loss functions with missing labels, gradient clipping and search metric names."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from chemperium.training.hpo import check_optimize_metric
from chemperium.training.run import (
    binary_pos_weight,
    compute_multilabel_pos_weight,
    get_loss_function_by_task,
    train_epoch,
)


def test_binary_loss_ignores_missing_labels():
    y = np.array([[1.0], [0.0], [0.0], [np.nan]])
    weight = binary_pos_weight(y)
    assert weight == 2.0  # 2 negatives / 1 positive; the NaN is not counted

    loss_fn = get_loss_function_by_task("binary", masked=True, pos_weight=weight)
    y_pred = torch.tensor([[0.8], [0.3], [0.1], [0.5]])
    with_nan = loss_fn(y_pred, torch.tensor(y, dtype=torch.float32))
    without = loss_fn(y_pred[:3], torch.tensor(y[:3], dtype=torch.float32))
    assert torch.isfinite(with_nan)
    assert torch.allclose(with_nan, without)


def test_multilabel_loss_ignores_missing_labels():
    y = np.array([[1.0, 0.0], [0.0, np.nan], [0.0, 1.0], [1.0, 0.0]])
    pos_weight = compute_multilabel_pos_weight(y)
    loss_fn = get_loss_function_by_task("multilabel", pos_weight=pos_weight)
    torch.manual_seed(0)
    y_pred = torch.randn(4, 2)
    y_true = torch.tensor(y, dtype=torch.float32)
    loss = loss_fn(y_pred, y_true)
    assert torch.isfinite(loss)

    # Same value as the element-wise loss averaged over the labels that are present
    full = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")(y_pred, torch.nan_to_num(y_true))
    mask = ~torch.isnan(y_true)
    assert torch.allclose(loss, full[mask].mean())


def test_all_labels_missing_gives_zero_loss():
    loss_fn = get_loss_function_by_task("multilabel")
    loss = loss_fn(torch.randn(3, 2), torch.full((3, 2), float("nan")))
    assert loss.item() == 0.0


@pytest.mark.parametrize("clip_value", [0.1, 1e-4])
def test_train_epoch_uses_clip_value(clip_value, monkeypatch):
    seen = []
    original = torch.nn.utils.clip_grad_value_

    def spy(parameters, clip_value):
        seen.append(clip_value)
        return original(parameters, clip_value=clip_value)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_value_", spy)
    model = nn.Linear(4, 1)
    data = torch.utils.data.TensorDataset(torch.randn(8, 4), torch.randn(8, 1))
    loader = torch.utils.data.DataLoader(data, batch_size=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_epoch(model, loader, optimizer, nn.MSELoss(), torch.device("cpu"), is_mpnn=False,
                clip_value=clip_value)
    assert seen == [clip_value, clip_value]


def test_unknown_optimize_metric_is_rejected():
    check_optimize_metric("regression", "rmse")
    check_optimize_metric("binary", "mcc")
    with pytest.raises(ValueError, match="not available for task_type 'regression'"):
        check_optimize_metric("regression", "auc_roc")
    with pytest.raises(ValueError, match="Choose one of"):
        check_optimize_metric("binary", "roc_auc")


def test_multilabel_metrics_ignore_missing_labels():
    from chemperium.training.evaluate import compute_classification_metrics

    y_true = np.array([[1.0, 0.0], [0.0, np.nan], [1.0, 1.0], [np.nan, np.nan]])
    y_pred = np.array([[1, 0], [0, 1], [0, 1], [1, 1]])
    metrics = compute_classification_metrics(y_true, y_pred, y_pred.astype(float), "multilabel")
    # Present labels: 5 cells, TP=2, FP=0, FN=1 -> micro F1 = 4/5
    assert metrics["f1_micro"] == pytest.approx(0.8)
    # Rows 0 and 1 match on their present labels, row 2 does not, row 3 has no label
    assert metrics["exact_match"] == pytest.approx(2 / 3)

    complete = np.array([[1, 0], [0, 1], [1, 1]])
    pred = np.array([[1, 0], [0, 0], [1, 1]])
    from sklearn.metrics import f1_score
    metrics = compute_classification_metrics(complete, pred, pred.astype(float), "multilabel")
    assert metrics["f1_micro"] == pytest.approx(f1_score(complete, pred, average="micro"))
    assert metrics["f1_macro"] == pytest.approx(f1_score(complete, pred, average="macro"))


def test_binary_metrics_ignore_missing_labels():
    from chemperium.training.evaluate import compute_classification_metrics

    metrics = compute_classification_metrics(
        np.array([1.0, 0.0, np.nan, 1.0]), np.array([1, 0, 1, 0]), np.array([0.9, 0.2, 0.8, 0.4]), "binary")
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["auc_roc"] == pytest.approx(1.0)


class _Inp:
    def __init__(self, task_type, prop):
        self.task_type = task_type
        self.property = prop


def test_prediction_frame_for_multiclass_and_multilabel():
    from chemperium.training.evaluate import classification_prediction_frame

    smiles = np.array(["CCO", "CCC"])
    logits = np.array([[2.0, 0.0, -1.0], [0.0, 0.0, 3.0]])

    df = classification_prediction_frame(smiles, logits, _Inp("multiclass", ["cls"]))
    assert df["cls_prediction"].tolist() == [0, 2]
    proba = df[[f"cls_proba_class_{c}" for c in range(3)]].to_numpy()
    assert np.allclose(proba.sum(axis=1), 1.0)

    df = classification_prediction_frame(smiles, logits[:, :2], _Inp("multilabel", ["a", "b"]),
                                         member_predictions=np.stack([logits[:, :2], logits[:, :2] + 1.0]))
    assert np.allclose(df["a_prediction"], 1 / (1 + np.exp(-logits[:, 0])))
    assert {"a_uncertainty", "b_uncertainty"} <= set(df.columns)
    assert (df["b_prediction"].between(0, 1)).all()

    assert classification_prediction_frame(smiles, logits[:, :1], _Inp("regression", ["y"])) is None
    assert classification_prediction_frame(smiles, logits[:, :1], _Inp("binary", ["y"])) is None


def test_mpnn_l2_penalty():
    from chemperium.model.mpnn import MPNN

    kwargs = dict(d_atoms=5, d_bonds=8, d_out=1, hidden_message=4, representation_size=4, depth=2,
                  hidden_size=4, layers=1)
    torch.manual_seed(0)
    plain = MPNN(**kwargs)
    assert plain.get_l2_loss().item() == 0.0

    torch.manual_seed(0)
    penalised = MPNN(**kwargs, l2_value=0.01)
    expected = 0.01 * sum(float((p ** 2).sum()) for p in penalised.parameters())
    assert penalised.get_l2_loss().item() == pytest.approx(expected, rel=1e-5)
    assert penalised.get_l2_loss().requires_grad


def test_morgan_and_maccs_are_the_standard_fingerprints():
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    from chemperium.features.fingerprint import MACCS, Morgan

    mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
    with_h = Chem.AddHs(mol)  # the data loader hands over molecules with explicit hydrogens
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, includeChirality=True, fpSize=1024)
    assert np.array_equal(Morgan(with_h).make_fingerprint(), np.array(generator.GetFingerprint(mol)))
    assert np.array_equal(MACCS(with_h).make_fingerprint(), np.array(MACCSkeys.GenMACCSKeys(mol)))

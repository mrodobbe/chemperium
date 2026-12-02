"""Out-of-fold (OOF) predictions and decision thresholds for ensembles.

Every member of a k-fold ensemble was validated on one fold that it never trained on. Predicting each member on its
own fold gives one held-out prediction per training molecule. For binary tasks, the decision threshold is chosen on
these predictions: the value that maximises the metric (MCC by default) over the same grid as the HPO
(100 thresholds in [0.01, 0.99]). It is written to ``oof_threshold.json`` and is meant to replace 0.5 or the HPO
threshold when classifying the test set, so that every model is thresholded the same way and never on test data.

``chemperium-train`` and fusion training write these files themselves. ``chemperium-oof`` recomputes them afterwards
for an existing ``chemperium-train`` ensemble directory (standard or transfer mode).
"""

import json
import logging
import os
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger("chemperium.training")

OOF_PREDICTIONS = "oof_predictions.csv"
OOF_THRESHOLD = "oof_threshold.json"


def oof_threshold(y_true: Sequence[float], y_prob: Sequence[float], metric: str = "mcc") -> tuple:
    """Return (threshold, metric value) that maximises ``metric`` on out-of-fold predictions.

    Args:
        y_true: Binary labels of the out-of-fold molecules.
        y_prob: Predicted probabilities of the out-of-fold molecules.
        metric: Metric to maximise, as in ``hpo.find_optimal_threshold`` ('mcc', 'f1', 'youden', ...).

    Returns:
        tuple: (threshold, best metric value).
    """
    from chemperium.training.hpo import find_optimal_threshold

    thr, score = find_optimal_threshold(np.asarray(y_true, dtype=float), np.asarray(y_prob, dtype=float),
                                        metric=metric)
    return float(thr), float(score)


def save_oof(save_dir: str, y_true: Sequence[float], y_prob: Sequence[float], fold: Sequence[int],
             smiles: Optional[Sequence[str]] = None, metric: str = "mcc") -> Dict[str, Any]:
    """Write ``oof_predictions.csv`` and ``oof_threshold.json`` to ``save_dir``.

    Args:
        save_dir: Ensemble directory.
        y_true: Binary labels.
        y_prob: Out-of-fold predicted probabilities.
        fold: Ensemble member (fold index) that produced each prediction.
        smiles: Optional SMILES per row.
        metric: Metric maximised to choose the threshold.

    Returns:
        dict: The threshold record written to ``oof_threshold.json``.
    """
    df = pd.DataFrame({"fold": np.asarray(fold, dtype=int), "y_true": np.asarray(y_true, dtype=float),
                       "y_prob": np.asarray(y_prob, dtype=float)})
    if smiles is not None and len(smiles) == len(df):
        df.insert(0, "smiles", list(smiles))
    df.to_csv(os.path.join(save_dir, OOF_PREDICTIONS), index=False)
    thr, score = oof_threshold(df["y_true"], df["y_prob"], metric=metric)
    record = {
        "optimal_threshold_oof": thr,
        "metric": metric,
        "metric_value_oof": score,
        "n_oof": int(len(df)),
        "rule": "argmax of the metric over numpy.linspace(0.01, 0.99, 100) on out-of-fold predictions",
    }
    with open(os.path.join(save_dir, OOF_THRESHOLD), "w") as f:
        json.dump(record, f, indent=2)
    logger.info(f"Out-of-fold threshold ({metric}): {thr:.3f} ({metric} {score:.3f}, n={len(df)})")
    return record


def ensemble_oof(models: list, dl: Any, model_indices: np.ndarray, inp: Any) -> pd.DataFrame:
    """Out-of-fold predictions of an ensemble trained by ``run.ensemble`` (KFold without shuffling).

    Call this only after all members are trained: evaluation builds DataLoaders, which draw from the global
    random generator and would otherwise change how later members are trained.

    Args:
        models: Trained members, in fold order.
        dl: The data loader the ensemble was trained on.
        model_indices: Train + validation indices passed to ``run.ensemble``.
        inp: Input arguments (``outer_folds``, ``property``).

    Returns:
        pd.DataFrame: Columns smiles, fold, y_true, y_prob.
    """
    from sklearn.model_selection import KFold

    from chemperium.training.evaluate import evaluate_model

    kf = KFold(n_splits=inp.outer_folds, random_state=None, shuffle=False)
    prop = inp.property[0]
    frames = []
    for idx, (_, val_ids) in enumerate(kf.split(model_indices)):
        df = evaluate_model(models[idx], dl, model_indices[val_ids], inp)
        frames.append(pd.DataFrame({"smiles": df["smiles"].values, "fold": idx,
                                    "y_true": df[f"{prop}_true"].values,
                                    "y_prob": df[f"{prop}_prediction"].values}))
    return pd.concat(frames, ignore_index=True)


def oof_from_model_dir(save_dir: str, metric: str = "mcc", check: bool = True,
                       out_dir: Optional[str] = None) -> Dict[str, Any]:
    """Recompute out-of-fold predictions and threshold for an existing ``chemperium-train`` ensemble.

    Rebuilds the data loader and the fold assignment from ``model_config.json`` exactly as training did, loads every
    member and predicts it on its own validation fold. With ``check``, the ensemble's saved ``validation_preds.csv``
    is first reproduced from the rebuilt data; a mismatch raises, so a wrong reconstruction can't go unnoticed.

    Args:
        save_dir: Ensemble directory (``model_{i}.safetensors``, ``model_config.json``, ``validation_preds.csv``).
        metric: Metric maximised to choose the threshold.
        check: Verify the reconstruction against ``validation_preds.csv``.
        out_dir: Where to write the OOF files (default ``save_dir``), e.g. to leave an archived ensemble untouched.

    Returns:
        dict: The threshold record, plus ``check_max_abs_diff`` when ``check`` is set.
    """
    out_dir = out_dir or save_dir
    os.makedirs(out_dir, exist_ok=True)
    from chemperium.data.load_data import DataLoader, split_dataset
    from chemperium.data.load_test_data import load_pytorch_model
    from chemperium.inp import InputArguments
    from chemperium.training.evaluate import evaluate_ensemble

    with open(os.path.join(save_dir, "model_config.json")) as f:
        config = json.load(f)
    args = dict(config["input_args"])
    if args.get("transfer"):
        # The saved config is from the fine-tuning stage: train file and property of the transfer data
        args["input_file"] = args.get("transfer_file") or args["input_file"]
        args["property"] = args.get("transfer_property") or args["property"]
    args["transfer"] = False
    args["test"] = False
    args["save_dir"] = save_dir
    inp = InputArguments.from_dict(args)
    if not inp.ensemble:
        raise ValueError(f"{save_dir} is not an ensemble")

    dl = DataLoader(inp)
    _, validation_indices, _, model_indices = split_dataset(len(dl.y), seed=inp.seed, split_ratio=inp.ratio)
    models = [load_pytorch_model(os.path.join(save_dir, f"model_{i}.safetensors"), inp, config)
              for i in range(inp.outer_folds)]

    record: Dict[str, Any] = {}
    if check:
        saved = pd.read_csv(os.path.join(save_dir, "validation_preds.csv"))
        recomputed = evaluate_ensemble(models, dl, validation_indices, inp)
        col = f"{inp.property[0]}_prediction"
        diff = float(np.max(np.abs(saved[col].values - recomputed[col].values)))
        if diff > 1e-4:
            raise RuntimeError(f"Reconstruction of {save_dir} does not reproduce validation_preds.csv "
                               f"(max abs diff {diff:.2e})")
        record["check_max_abs_diff"] = diff

    df = ensemble_oof(models, dl, model_indices, inp)
    record.update(save_oof(out_dir, df["y_true"], df["y_prob"], df["fold"], df["smiles"], metric=metric))
    with open(os.path.join(out_dir, OOF_THRESHOLD)) as f:
        saved_record = json.load(f)
    saved_record["computed_by"] = f"chemperium-oof (post hoc) from {os.path.abspath(save_dir)}"
    if check:
        saved_record["check_max_abs_diff"] = record["check_max_abs_diff"]
    with open(os.path.join(out_dir, OOF_THRESHOLD), "w") as f:
        json.dump(saved_record, f, indent=2)
    return record

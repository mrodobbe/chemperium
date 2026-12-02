"""
Hyperparameter Optimization for Chemperium Models

Supports:
- Binary classification, multiclass classification, multilabel classification, and regression
- MPNN models (2D and 3D)
- Fingerprint-based FFN models (Morgan, MACCS, RDF, GauL-HDAD)
- Embedding-based transfer learning (pretrained MPNN as feature extractor)

For binary classification, isotonic regression calibration is automatically performed
on pooled cross-validation predictions. The calibrator thresholds are saved to
calibrator.json for use during inference.

Uses Bayesian optimization via Optuna with cross-validation.
"""

import os
import sys
import json
import logging
from datetime import datetime
from typing import Dict, Any, Optional, Tuple, List, Union
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
)
from sklearn.isotonic import IsotonicRegression

# Try importing root_mean_squared_error (sklearn >= 1.4), fall back to manual calculation
try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:
    def root_mean_squared_error(y_true, y_pred):
        """Compute root-mean-squared error.

        Fallback implementation used when ``sklearn.metrics`` is older than
        1.4 and does not expose ``root_mean_squared_error`` natively.

        Args:
            y_true: Ground-truth values, array-like.
            y_pred: Predicted values, array-like with the same shape as
                ``y_true``.

        Returns:
            Root-mean-squared error as a ``float``.
        """
        return np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2))

# Chemperium imports
from chemperium.data.load_data import DataLoader
from chemperium.model.mpnn import MPNN
from chemperium.model.ffn import NeuralNetwork
from chemperium.molecule.batch import create_data_loader
from chemperium.training.run import (
    EarlyStopping,
    MaskedBCELoss,
    MaskedMSELoss,
    compute_multilabel_pos_weight,
    train_epoch,
)
from chemperium.utils.wandb_logger import make_optuna_wandb_callback

warnings.filterwarnings('ignore')


def setup_logging(save_dir: str, study_name: str) -> logging.Logger:
    """Set up logging configuration for hyperparameter optimization."""
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(save_dir, f"hpo_{study_name}_{timestamp}.log")

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

    return logging.getLogger('chemperium.hpo')


def get_default_optimize_metric(task_type: str) -> str:
    """Get the default optimization metric for a given task type."""
    defaults = {
        'binary': 'auc_roc',
        'multiclass': 'accuracy',
        'multilabel': 'f1_macro',
        'regression': 'rmse'
    }
    return defaults.get(task_type, 'auc_roc')


class ClassWeightedBCELoss(nn.Module):
    """Binary cross-entropy loss with class weighting for imbalanced data.

    Applies higher weight to positive samples to compensate for class imbalance.
    Works with sigmoid-activated outputs (unlike BCEWithLogitsLoss).
    """

    def __init__(self, pos_weight: float):
        """Initialize the class-weighted BCE loss.

        Args:
            pos_weight: Multiplier applied to positive samples (samples
                with ``y_true == 1``) to compensate for class imbalance.
        """
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """Compute the weighted binary cross-entropy.

        Args:
            y_pred: Predicted probabilities (sigmoid output), shape
                ``(batch, ...)``.
            y_true: Ground-truth binary labels with the same shape as
                ``y_pred``.

        Returns:
            Scalar loss tensor.
        """
        weights = torch.where(y_true == 1, self.pos_weight, 1.0)
        return F.binary_cross_entropy(y_pred, y_true, weight=weights)


def get_loss_function(task_type: str,
                      pos_weight: Union[float, torch.Tensor, None] = None,
                      masked: bool = False) -> nn.Module:
    """Get the appropriate loss function for the task type.

    Args:
        task_type: One of 'binary', 'multiclass', 'multilabel', 'regression'.
        pos_weight: Class weight for positive samples. Scalar for binary,
            tensor of shape (n_labels,) for multilabel.
        masked: Whether to use masked loss for handling NaN values.
    """
    if task_type == 'binary':
        if masked:
            return MaskedBCELoss()
        if pos_weight is not None:
            return ClassWeightedBCELoss(pos_weight)
        return nn.BCELoss()
    elif task_type == 'multiclass':
        return nn.CrossEntropyLoss()
    elif task_type == 'multilabel':
        if isinstance(pos_weight, torch.Tensor):
            return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        return nn.BCEWithLogitsLoss()
    elif task_type == 'regression':
        return MaskedMSELoss() if masked else nn.MSELoss()
    else:
        raise ValueError(f"Unknown task type: {task_type}")


def get_output_activation(task_type: str) -> str:
    """Get the appropriate output activation for the task type."""
    if task_type == 'binary':
        return 'sigmoid'
    elif task_type == 'multiclass':
        return 'linear'  # Softmax applied in loss function
    elif task_type == 'multilabel':
        return 'linear'  # Sigmoid applied in loss function
    elif task_type == 'regression':
        return 'linear'
    else:
        raise ValueError(f"Unknown task type: {task_type}")


def find_optimal_threshold(
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        metric: str = 'f1',
        n_thresholds: int = 100
) -> Tuple[float, float]:
    """
    Find the optimal classification threshold for a given metric.

    Args:
        y_true: Ground truth binary labels
        y_pred_proba: Predicted probabilities
        metric: Metric to optimize ('f1', 'mcc', 'youden', 'accuracy')
        n_thresholds: Number of thresholds to evaluate

    Returns:
        Tuple of (optimal_threshold, best_metric_value)
    """
    y_true = np.array(y_true).flatten()
    y_pred_proba = np.array(y_pred_proba).flatten()

    thresholds = np.linspace(0.01, 0.99, n_thresholds)
    best_threshold = 0.5
    best_score = -np.inf

    for thresh in thresholds:
        y_pred_binary = (y_pred_proba >= thresh).astype(int)

        if len(np.unique(y_pred_binary)) < 2:
            continue

        if metric == 'f1':
            score = f1_score(y_true, y_pred_binary, zero_division=0)
        elif metric == 'mcc':
            score = matthews_corrcoef(y_true, y_pred_binary)
        elif metric == 'youden':
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary, labels=[0, 1]).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            score = sensitivity + specificity - 1
        elif metric == 'accuracy':
            score = accuracy_score(y_true, y_pred_binary)
        elif metric == 'precision':
            score = precision_score(y_true, y_pred_binary, zero_division=0)
        else:
            score = f1_score(y_true, y_pred_binary, zero_division=0)

        if score > best_score:
            best_score = score
            best_threshold = thresh

    return best_threshold, best_score


def find_optimal_thresholds_multilabel(
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        metric: str = 'f1',
        n_thresholds: int = 100,
        min_positives: int = 3,
) -> np.ndarray:
    """Find per-label optimal thresholds for multilabel classification.

    Args:
        y_true: Ground truth binary labels (n_samples, n_labels).
        y_pred_proba: Predicted probabilities (n_samples, n_labels).
        metric: Metric to optimize per label.
        n_thresholds: Number of thresholds to try per label.
        min_positives: Minimum positives required to optimize;
            labels with fewer default to 0.5.

    Returns:
        Array of shape (n_labels,) with optimal threshold per label.
    """
    n_labels = y_true.shape[1]
    thresholds = np.full(n_labels, 0.5)

    for i in range(n_labels):
        col_true = y_true[:, i]
        valid = ~np.isnan(col_true)
        if valid.sum() > 0 and col_true[valid].sum() >= min_positives:
            thresh, _ = find_optimal_threshold(
                col_true[valid], y_pred_proba[valid, i],
                metric=metric, n_thresholds=n_thresholds,
            )
            thresholds[i] = thresh

    return thresholds


def compute_binary_metrics(
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        threshold: float = 0.5,
        optimize_threshold: bool = True,
        threshold_metric: str = 'f1'
) -> Dict[str, float]:
    """Compute metrics for binary classification."""
    y_true = np.array(y_true).flatten()
    y_pred_proba = np.array(y_pred_proba).flatten()

    metrics = {}

    # AUC-ROC
    try:
        metrics['auc_roc'] = float(roc_auc_score(y_true, y_pred_proba))
    except ValueError:
        metrics['auc_roc'] = 0.5

    # Metrics at fixed threshold
    y_pred_fixed = (y_pred_proba >= threshold).astype(int)
    metrics['accuracy'] = float(accuracy_score(y_true, y_pred_fixed))
    metrics['f1'] = float(f1_score(y_true, y_pred_fixed, zero_division=0))
    metrics['mcc'] = float(matthews_corrcoef(y_true, y_pred_fixed))
    metrics['precision'] = float(precision_score(y_true, y_pred_fixed, zero_division=0))
    metrics['recall'] = float(recall_score(y_true, y_pred_fixed, zero_division=0))

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_fixed, labels=[0, 1]).ravel()
    metrics['true_positives'] = int(tp)
    metrics['true_negatives'] = int(tn)
    metrics['false_positives'] = int(fp)
    metrics['false_negatives'] = int(fn)
    metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    metrics['threshold_fixed'] = threshold

    # Metrics at optimal threshold
    if optimize_threshold:
        opt_threshold, _ = find_optimal_threshold(y_true, y_pred_proba, metric=threshold_metric)
        y_pred_opt = (y_pred_proba >= opt_threshold).astype(int)

        metrics['threshold_optimal'] = float(opt_threshold)
        metrics['accuracy_opt'] = float(accuracy_score(y_true, y_pred_opt))
        metrics['f1_opt'] = float(f1_score(y_true, y_pred_opt, zero_division=0))
        metrics['mcc_opt'] = float(matthews_corrcoef(y_true, y_pred_opt))
        metrics['precision_opt'] = float(precision_score(y_true, y_pred_opt, zero_division=0))
        metrics['recall_opt'] = float(recall_score(y_true, y_pred_opt, zero_division=0))

        tn_opt, fp_opt, fn_opt, tp_opt = confusion_matrix(y_true, y_pred_opt, labels=[0, 1]).ravel()
        metrics['sensitivity_opt'] = tp_opt / (tp_opt + fn_opt) if (tp_opt + fn_opt) > 0 else 0.0
        metrics['specificity_opt'] = tn_opt / (tn_opt + fp_opt) if (tn_opt + fp_opt) > 0 else 0.0

    return metrics


def compute_multiclass_metrics(
        y_true: np.ndarray,
        y_pred_logits: np.ndarray,
        num_classes: int
) -> Dict[str, float]:
    """Compute metrics for multiclass classification."""
    y_true = np.array(y_true).flatten().astype(int)
    
    # Apply softmax to get probabilities
    y_pred_proba = np.exp(y_pred_logits) / np.exp(y_pred_logits).sum(axis=1, keepdims=True)
    y_pred = np.argmax(y_pred_proba, axis=1)

    metrics = {}

    metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
    metrics['f1_macro'] = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    metrics['f1_weighted'] = float(f1_score(y_true, y_pred, average='weighted', zero_division=0))
    metrics['precision_macro'] = float(precision_score(y_true, y_pred, average='macro', zero_division=0))
    metrics['recall_macro'] = float(recall_score(y_true, y_pred, average='macro', zero_division=0))

    # AUC-ROC (one-vs-rest)
    try:
        if num_classes == 2:
            metrics['auc_roc'] = float(roc_auc_score(y_true, y_pred_proba[:, 1]))
        else:
            metrics['auc_roc'] = float(roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average='macro'))
    except ValueError:
        metrics['auc_roc'] = 0.5

    return metrics


def compute_multilabel_metrics(
        y_true: np.ndarray,
        y_pred_logits: np.ndarray,
        threshold: Union[float, np.ndarray] = 0.5
) -> Dict[str, float]:
    """Compute metrics for multilabel classification.

    Args:
        y_true: Ground truth binary labels (n_samples, n_labels).
        y_pred_logits: Raw model outputs / logits (n_samples, n_labels).
        threshold: Single threshold or per-label array of shape (n_labels,).
    """
    y_true = np.array(y_true)

    # Apply sigmoid to get probabilities
    y_pred_proba = 1 / (1 + np.exp(-y_pred_logits))
    if isinstance(threshold, np.ndarray):
        y_pred = (y_pred_proba >= threshold.reshape(1, -1)).astype(int)
    else:
        y_pred = (y_pred_proba >= threshold).astype(int)

    metrics = {}

    metrics['f1_micro'] = float(f1_score(y_true, y_pred, average='micro', zero_division=0))
    metrics['f1_macro'] = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    metrics['f1_weighted'] = float(f1_score(y_true, y_pred, average='weighted', zero_division=0))
    metrics['precision_micro'] = float(precision_score(y_true, y_pred, average='micro', zero_division=0))
    metrics['precision_macro'] = float(precision_score(y_true, y_pred, average='macro', zero_division=0))
    metrics['recall_micro'] = float(recall_score(y_true, y_pred, average='micro', zero_division=0))
    metrics['recall_macro'] = float(recall_score(y_true, y_pred, average='macro', zero_division=0))

    # Exact match ratio (subset accuracy)
    metrics['exact_match'] = float(accuracy_score(y_true, y_pred))

    # AUC-ROC per label (averaged)
    try:
        metrics['auc_roc_macro'] = float(roc_auc_score(y_true, y_pred_proba, average='macro'))
    except ValueError:
        metrics['auc_roc_macro'] = 0.5

    return metrics


def compute_regression_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute metrics for regression."""
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    # Filter out NaN entries (from masked multi-task targets)
    valid = ~np.isnan(y_true) & ~np.isnan(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]

    # Defend against divergent trials: if filtering left nothing (e.g. all
    # predictions NaN from a diverged model), return worst-case sentinels so
    # the Optuna trial is recorded as bad rather than crashing the study.
    if y_true.size == 0:
        return {'mae': float('inf'), 'rmse': float('inf'), 'r2': float('-inf')}

    metrics = {}

    # Ensure all metrics are Python floats (not numpy scalars)
    metrics['mae'] = float(mean_absolute_error(y_true, y_pred))
    metrics['rmse'] = float(root_mean_squared_error(y_true, y_pred))
    metrics['r2'] = float(r2_score(y_true, y_pred))

    return metrics


def compute_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        task_type: str,
        num_classes: Optional[int] = None
) -> Dict[str, float]:
    """Compute metrics based on task type."""
    if task_type == 'binary':
        return compute_binary_metrics(y_true, y_pred)
    elif task_type == 'multiclass':
        return compute_multiclass_metrics(y_true, y_pred, num_classes)
    elif task_type == 'multilabel':
        return compute_multilabel_metrics(y_true, y_pred)
    elif task_type == 'regression':
        return compute_regression_metrics(y_true, y_pred)
    else:
        raise ValueError(f"Unknown task type: {task_type}")


def _worst_case_metrics(task_type: str, optimize_metric: str) -> Dict[str, float]:
    """Return sentinel metrics for a diverged trial (used when NaN loss aborts a fold)."""
    higher_is_better = optimize_metric not in {'mae', 'rmse', 'mse', 'loss'}
    sentinel = float('-inf') if higher_is_better else float('inf')
    if task_type == 'regression':
        metrics = {'mae': float('inf'), 'rmse': float('inf'), 'r2': float('-inf')}
    elif task_type == 'binary':
        metrics = {'accuracy': 0.0, 'auc_roc': 0.5, 'f1': 0.0,
                   'precision': 0.0, 'recall': 0.0}
    elif task_type == 'multiclass':
        metrics = {'accuracy': 0.0, 'f1_macro': 0.0, 'f1_weighted': 0.0}
    elif task_type == 'multilabel':
        metrics = {'f1_macro': 0.0, 'f1_weighted': 0.0, 'auc_roc_macro': 0.5}
    else:
        metrics = {}
    metrics[optimize_metric] = sentinel
    metrics['loss'] = float('inf')
    return metrics


def validate_epoch_with_predictions_mpnn(
        model: nn.Module,
        data_loader,
        criterion: nn.Module,
        device: torch.device,
        task_type: str
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Run validation for MPNN models and return loss with predictions."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    n_samples = 0

    with torch.no_grad():
        for batch in data_loader:
            atom_features, bond_features, bond_pairs, xyz, bond_neighbors, \
                atom_neighbors, atom_bond_neighbors, mol_features, y = batch

            # Move tensors to device with fallback to CPU
            tensors = [atom_features, bond_features, bond_pairs, xyz,
                      bond_neighbors, atom_neighbors, atom_bond_neighbors, mol_features, y]
            moved = []
            for t in tensors:
                try:
                    moved.append(t.to(device))
                except RuntimeError:
                    moved.append(t.to('cpu'))

            atom_features, bond_features, bond_pairs, xyz, bond_neighbors, \
                atom_neighbors, atom_bond_neighbors, mol_features, y = moved

            # Forward pass
            outputs = model(atom_features, bond_features, bond_pairs, xyz,
                           bond_neighbors, atom_neighbors, atom_bond_neighbors, mol_features)

            # Compute loss
            if task_type == 'multiclass':
                y_long = y.long().squeeze()
                loss = criterion(outputs, y_long)
            else:
                loss = criterion(outputs, y)
            
            total_loss += loss.item() * len(y)
            n_samples += len(y)

            all_preds.append(outputs.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    avg_loss = total_loss / n_samples if n_samples > 0 else 0.0
    predictions = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    
    # Sanity check: predictions should not be identical to targets
    if np.allclose(predictions, targets, rtol=1e-10):
        logger = logging.getLogger('chemperium.hpo')
        logger.error("BUG DETECTED: predictions are identical to targets!")
        logger.error(f"  predictions shape: {predictions.shape}, targets shape: {targets.shape}")
        logger.error(f"  predictions[:5]: {predictions.flatten()[:5]}")
        logger.error(f"  targets[:5]: {targets.flatten()[:5]}")

    return avg_loss, predictions, targets


def validate_epoch_with_predictions_ffn(
        model: nn.Module,
        data_loader,
        criterion: nn.Module,
        device: torch.device,
        task_type: str
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Run validation for FFN (fingerprint) models and return loss with predictions."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    n_samples = 0

    with torch.no_grad():
        for batch in data_loader:
            x, y = batch
            
            try:
                x = x.to(device)
                y = y.to(device)
            except RuntimeError:
                x = x.to('cpu')
                y = y.to('cpu')

            # Forward pass
            outputs = model(x)

            # Compute loss
            if task_type == 'multiclass':
                y_long = y.long().squeeze()
                loss = criterion(outputs, y_long)
            else:
                loss = criterion(outputs, y)
            
            total_loss += loss.item() * len(y)
            n_samples += len(y)

            all_preds.append(outputs.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    avg_loss = total_loss / n_samples if n_samples > 0 else 0.0
    predictions = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    
    # Sanity check: predictions should not be identical to targets
    if np.allclose(predictions, targets, rtol=1e-10):
        logger = logging.getLogger('chemperium.hpo')
        logger.error("BUG DETECTED: predictions are identical to targets!")
        logger.error(f"  predictions shape: {predictions.shape}, targets shape: {targets.shape}")
        logger.error(f"  predictions[:5]: {predictions.flatten()[:5]}")
        logger.error(f"  targets[:5]: {targets.flatten()[:5]}")

    return avg_loss, predictions, targets


def create_ffn_data_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool = True):
    """Create a DataLoader for FFN (fingerprint) models."""
    from torch.utils.data import TensorDataset, DataLoader as TorchDataLoader
    
    x_tensor = torch.tensor(x, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)
    
    dataset = TensorDataset(x_tensor, y_tensor)
    return TorchDataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_single_fold_mpnn(
        dl: DataLoader,
        train_indices: np.ndarray,
        val_indices: np.ndarray,
        hyperparams: Dict[str, Any],
        d_atoms: int,
        d_bonds: int,
        d_out: int,
        inp: Any,
        max_epochs: int,
        patience: int,
        device: torch.device,
        task_type: str,
        optimize_metric: str,
        num_classes: Optional[int] = None
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Train and evaluate a single fold for MPNN models."""
    logger = logging.getLogger('chemperium.hpo')
    
    # Determine if higher is better for the optimization metric
    higher_is_better = optimize_metric not in ['loss', 'mae', 'rmse']
    
    # Prepare data
    train_graphs = [dl.graphs[i] for i in train_indices]
    val_graphs = [dl.graphs[i] for i in val_indices]
    train_y = dl.y[train_indices]
    val_y = dl.y[val_indices]

    # Debug logging for regression
    if task_type == 'regression':
        logger.debug(f"  Fold data - train_y: n={len(train_y)}, range=[{train_y.min():.6f}, {train_y.max():.6f}], "
                    f"std={train_y.std():.6f}")
        logger.debug(f"  Fold data - val_y: n={len(val_y)}, range=[{val_y.min():.6f}, {val_y.max():.6f}], "
                    f"std={val_y.std():.6f}")

    # Create model
    mpnn_kwargs = dict(
        d_atoms=d_atoms,
        d_bonds=d_bonds,
        d_out=d_out,
        hidden_message=hyperparams['hidden_message'],
        representation_size=hyperparams['representation_size'],
        depth=hyperparams['depth'],
        hidden_size=hyperparams['hidden_size'],
        layers=hyperparams['num_layers'],
        include_3d=inp.include_3d,
        mean_readout=inp.mean_readout,
        mfd=inp.mfd,
        activation=hyperparams['activation'],
        hidden_activation=hyperparams['hidden_activation'],
        message_activation=hyperparams['message_activation'],
        dropout=hyperparams['dropout'],
        batch_normalization=False,
        l2_value=hyperparams['l2'],
    )
    model = MPNN(**mpnn_kwargs)

    try:
        model = model.to(device)
    except RuntimeError:
        model = model.to('cpu')

    # Create data loaders
    batch_size = hyperparams['batch_size']
    train_loader = create_data_loader(train_graphs, train_y, batch_size=batch_size,
                                      shuffle=True)
    val_loader = create_data_loader(val_graphs, val_y, batch_size=batch_size,
                                    shuffle=False)

    # Setup optimizer and scheduler
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=hyperparams['init_lr'],
        weight_decay=0
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer,
        gamma=hyperparams['decay']
    )

    # Loss function (with class weighting for imbalanced data)
    loss_pos_weight: Union[float, torch.Tensor, None] = None
    if task_type == 'binary':
        n_pos = float(train_y.sum())
        n_neg = float(len(train_y) - n_pos)
        loss_pos_weight = n_neg / max(n_pos, 1.0)
    elif task_type == 'multilabel' and not getattr(inp, 'no_class_weight', False):
        loss_pos_weight = compute_multilabel_pos_weight(train_y).to(device)
    masked = getattr(inp, 'masked', False)
    criterion = get_loss_function(task_type, pos_weight=loss_pos_weight, masked=masked)

    # Early stopping
    early_stopping = EarlyStopping(patience=patience, min_delta=1e-5)

    best_metric = -np.inf if higher_is_better else np.inf
    best_metrics = None
    best_state = None
    epochs_trained = 0

    diverged = False
    for epoch in range(max_epochs):
        epochs_trained = epoch + 1

        # Training
        model.train()
        train_loss, _ = train_epoch(
            model, train_loader, optimizer, criterion, device, is_mpnn=True,
            mono=getattr(inp, 'monotonic', False),
            mono_weight=hyperparams.get('monotonic_weight', getattr(inp, 'monotonic_weight', 1.0)),
            masked=getattr(inp, 'masked', False),
        )

        # Bail out if training diverged (NaN/Inf loss). Continuing would
        # propagate NaN weights into validation and the pruner never gets
        # a chance to mark the trial as bad.
        if not np.isfinite(train_loss):
            logger.warning(
                f"  Epoch {epoch + 1}: non-finite train loss ({train_loss}); "
                f"aborting fold as diverged."
            )
            diverged = True
            break

        # Validation
        val_loss, val_preds, val_targets = validate_epoch_with_predictions_mpnn(
            model, val_loader, criterion, device, task_type
        )

        if not np.isfinite(val_loss):
            logger.warning(
                f"  Epoch {epoch + 1}: non-finite val loss ({val_loss}); "
                f"aborting fold as diverged."
            )
            diverged = True
            break

        # Compute metrics
        metrics = compute_metrics(val_targets, val_preds, task_type, num_classes)
        metrics['loss'] = val_loss

        # Check if this is the best model
        current_metric = metrics.get(optimize_metric, val_loss)
        is_better = (current_metric > best_metric) if higher_is_better else (current_metric < best_metric)

        if is_better:
            best_metric = current_metric
            best_metrics = metrics.copy()
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        scheduler.step()

        if early_stopping(val_loss, model):
            break

    # Divergence without a single successful epoch: skip final evaluation on
    # a NaN model and return worst-case sentinels so Optuna records a bad trial.
    if diverged and best_state is None:
        sentinel = _worst_case_metrics(task_type, optimize_metric)
        empty_preds = np.full((0, d_out), np.nan, dtype=np.float32)
        empty_targets = np.full((0, d_out), np.nan, dtype=np.float32)
        del model, optimizer, scheduler, train_loader, val_loader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return sentinel, empty_preds, empty_targets

    # Load best model state
    if best_state is not None:
        model.load_state_dict(best_state)

    # Final evaluation
    _, final_preds, final_targets = validate_epoch_with_predictions_mpnn(
        model, val_loader, criterion, device, task_type
    )
    final_metrics = compute_metrics(final_targets, final_preds, task_type, num_classes)

    # Cleanup
    del model, optimizer, scheduler, train_loader, val_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return final_metrics, final_preds, final_targets


def train_single_fold_ffn(
        dl: DataLoader,
        train_indices: np.ndarray,
        val_indices: np.ndarray,
        hyperparams: Dict[str, Any],
        input_size: int,
        d_out: int,
        max_epochs: int,
        patience: int,
        device: torch.device,
        task_type: str,
        optimize_metric: str,
        num_classes: Optional[int] = None,
        no_class_weight: bool = False,
        masked: bool = False,
        monotonic: bool = False,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Train and evaluate a single fold for FFN (fingerprint) models."""
    logger = logging.getLogger('chemperium.hpo')
    
    # Determine if higher is better for the optimization metric
    higher_is_better = optimize_metric not in ['loss', 'mae', 'rmse']
    
    # Prepare data (fingerprints)
    train_x = dl.x[train_indices]
    val_x = dl.x[val_indices]
    train_y = dl.y[train_indices]
    val_y = dl.y[val_indices]
    
    # Debug logging for regression
    if task_type == 'regression':
        logger.debug(f"  Fold data - train_y: n={len(train_y)}, range=[{train_y.min():.6f}, {train_y.max():.6f}], "
                    f"std={train_y.std():.6f}")
        logger.debug(f"  Fold data - val_y: n={len(val_y)}, range=[{val_y.min():.6f}, {val_y.max():.6f}], "
                    f"std={val_y.std():.6f}")
    
    # Create model
    model = NeuralNetwork(
        input_size=input_size,
        output_size=d_out,
        hidden_size=hyperparams['hidden_size'],
        num_layers=hyperparams['num_layers'],
        hidden_activation=hyperparams['hidden_activation'],
        activation=hyperparams['activation'],
        dropout=hyperparams['dropout'],
        # batch_normalization=hyperparams['batch_normalization'],
        batch_normalization=False,
        l2=hyperparams['l2']
    )
    
    try:
        model = model.to(device)
    except RuntimeError:
        model = model.to('cpu')

    # Create data loaders
    batch_size = hyperparams['batch_size']
    train_loader = create_ffn_data_loader(train_x, train_y, batch_size=batch_size, shuffle=True)
    val_loader = create_ffn_data_loader(val_x, val_y, batch_size=batch_size, shuffle=False)

    # Setup optimizer and scheduler
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=hyperparams['init_lr'],
        weight_decay=0
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer,
        gamma=hyperparams['decay']
    )

    # Loss function (with class weighting for imbalanced data)
    loss_pos_weight: Union[float, torch.Tensor, None] = None
    if task_type == 'binary':
        n_pos = float(train_y.sum())
        n_neg = float(len(train_y) - n_pos)
        loss_pos_weight = n_neg / max(n_pos, 1.0)
    elif task_type == 'multilabel' and not no_class_weight:
        loss_pos_weight = compute_multilabel_pos_weight(train_y).to(device)
    criterion = get_loss_function(task_type, pos_weight=loss_pos_weight, masked=masked)

    # Early stopping
    early_stopping = EarlyStopping(patience=patience, min_delta=1e-8)

    best_metric = -np.inf if higher_is_better else np.inf
    best_metrics = None
    best_state = None

    for epoch in range(max_epochs):
        # Training
        model.train()
        train_loss, _ = train_epoch(
            model, train_loader, optimizer, criterion, device, is_mpnn=False,
            task_type=task_type,
            mono=monotonic,
            mono_weight=hyperparams.get('monotonic_weight', 1.0),
            masked=masked,
        )

        # Validation
        val_loss, val_preds, val_targets = validate_epoch_with_predictions_ffn(
            model, val_loader, criterion, device, task_type
        )

        # Compute metrics
        metrics = compute_metrics(val_targets, val_preds, task_type, num_classes)
        metrics['loss'] = val_loss

        # Check if this is the best model
        current_metric = metrics.get(optimize_metric, val_loss)
        is_better = (current_metric > best_metric) if higher_is_better else (current_metric < best_metric)

        if is_better:
            best_metric = current_metric
            best_metrics = metrics.copy()
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        scheduler.step()

        if early_stopping(val_loss, model):
            break

    # Load best model state
    if best_state is not None:
        model.load_state_dict(best_state)

    # Final evaluation
    _, final_preds, final_targets = validate_epoch_with_predictions_ffn(
        model, val_loader, criterion, device, task_type
    )
    final_metrics = compute_metrics(final_targets, final_preds, task_type, num_classes)

    # Cleanup
    del model, optimizer, scheduler, train_loader, val_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return final_metrics, final_preds, final_targets


def create_objective(
        dl: DataLoader,
        inp: Any,
        task_type: str,
        n_folds: int,
        max_epochs: int,
        patience: int,
        device: torch.device,
        seed: int,
        optimize_metric: str,
        num_classes: Optional[int] = None
):
    """Create the objective function for Optuna optimization."""
    # Determine if higher is better for the optimization metric
    higher_is_better = optimize_metric not in ['loss', 'mae', 'rmse']
    
    # Determine model type - embedding mode uses FFN like fingerprints
    is_fingerprint = inp.fingerprint is not None
    is_embedding = getattr(inp, 'embedding', False) and getattr(inp, 'embedding_dir', None) is not None
    use_ffn = is_fingerprint or is_embedding
    
    if use_ffn:
        # FFN model with fingerprints or embeddings
        input_size = dl.x.shape[1]
    else:
        # MPNN model
        sample_graph = dl.graphs[0]
        d_atoms = sample_graph.atom_features.shape[1]
        d_bonds = sample_graph.bond_representations.shape[1]

    # Determine output dimension
    if task_type == 'binary':
        d_out = 1
    elif task_type == 'multiclass':
        d_out = num_classes
    elif task_type == 'multilabel':
        d_out = dl.y.shape[1] if len(dl.y.shape) > 1 else 1
    else:  # regression
        d_out = dl.y.shape[1] if len(dl.y.shape) > 1 else 1

    # Get output activation
    output_activation = get_output_activation(task_type)

    def objective(trial: optuna.Trial) -> float:
        """Optuna objective for standard MPNN / FFN HPO.

        Samples hyperparameters, trains one model per CV fold, and returns
        the mean validation metric (RMSE for regression, AUC-ROC for
        binary, etc.) to be minimised or maximised by Optuna depending on
        the configured study direction.

        Args:
            trial: Active Optuna trial used to sample hyperparameters.

        Returns:
            Mean fold validation metric for this trial.
        """
        # Sample hyperparameters - common to both MPNN and FFN
        # Note: FFN supports ReLU, LeakyReLU, ELU, SELU, swish; MPNN also supports GELU
        if use_ffn:
            hidden_activation = trial.suggest_categorical('hidden_activation', ['LeakyReLU', 'ReLU', 'ELU', 'SELU', 'swish'])
        else:
            hidden_activation = trial.suggest_categorical('hidden_activation', ['LeakyReLU', 'ReLU', 'ELU', 'GELU', 'swish'])
        
        hyperparams = {
            'num_layers': trial.suggest_int('num_layers', 2, 7),
            'hidden_size': trial.suggest_categorical('hidden_size', [16, 32, 64, 128, 256, 512, 768, 1024]),
            'dropout': trial.suggest_float('dropout', 0.0, 0.4, step=0.05),
            'l2': trial.suggest_float('l2', 1e-8, 1e-3, log=True),
            'init_lr': trial.suggest_float('init_lr', 1e-5, 5e-3, log=True),
            'decay': trial.suggest_float('decay', 0.90, 0.99, step=0.01),
            'batch_size': trial.suggest_categorical('batch_size', [2, 4, 8, 16, 32, 64, 128, 256]),
            'activation': output_activation,
            'hidden_activation': hidden_activation,
            'batch_normalization': trial.suggest_categorical('batch_normalization', [False, False]),
        }
        
        # MPNN-specific hyperparameters
        if not use_ffn:
            hyperparams['depth'] = trial.suggest_int('depth', 3, 8)
            hyperparams['hidden_message'] = trial.suggest_categorical('hidden_message', [16, 32, 64, 128, 256, 512, 768, 1024])
            hyperparams['representation_size'] = trial.suggest_categorical('representation_size', [16, 32, 64, 128, 256, 384, 512])
            hyperparams['message_activation'] = trial.suggest_categorical('message_activation', ['ReLU', 'LeakyReLU', 'ELU'])

        # Monotonic penalty weight
        if getattr(inp, 'monotonic', False):
            hyperparams['monotonic_weight'] = trial.suggest_float('monotonic_weight', 0.01, 10.0, log=True)

        # Set up cross-validation
        indices = np.arange(len(dl.y))
        
        if task_type in ['binary', 'multiclass']:
            y_for_split = dl.y.flatten().astype(int)
            kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            splits = list(kfold.split(indices, y_for_split))
        else:
            kfold = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
            splits = list(kfold.split(indices))

        fold_metrics: List[Dict[str, float]] = []
        all_y_true = []
        all_y_pred = []

        for fold_idx, (train_indices, val_indices) in enumerate(splits):
            if use_ffn:
                metrics, fold_preds, fold_targets = train_single_fold_ffn(
                    dl=dl,
                    train_indices=train_indices,
                    val_indices=val_indices,
                    hyperparams=hyperparams,
                    input_size=input_size,
                    d_out=d_out,
                    max_epochs=max_epochs,
                    patience=patience,
                    device=device,
                    task_type=task_type,
                    optimize_metric=optimize_metric,
                    num_classes=num_classes,
                    no_class_weight=getattr(inp, 'no_class_weight', False),
                    masked=getattr(inp, 'masked', False),
                    monotonic=getattr(inp, 'monotonic', False),
                )
            else:
                metrics, fold_preds, fold_targets = train_single_fold_mpnn(
                    dl=dl,
                    train_indices=train_indices,
                    val_indices=val_indices,
                    hyperparams=hyperparams,
                    d_atoms=d_atoms,
                    d_bonds=d_bonds,
                    d_out=d_out,
                    inp=inp,
                    max_epochs=max_epochs,
                    patience=patience,
                    device=device,
                    task_type=task_type,
                    optimize_metric=optimize_metric,
                    num_classes=num_classes
                )

            # Diagnostic for first fold of first trial
            if trial.number == 0 and fold_idx == 0:
                print(f"\n[DIAGNOSTIC] Trial 0, Fold 0:")
                print(f"  Predictions: n={len(fold_preds)}, mean={fold_preds.mean():.6f}, std={fold_preds.std():.6f}, "
                      f"range=[{fold_preds.min():.6f}, {fold_preds.max():.6f}]")
                print(f"  Targets:     n={len(fold_targets)}, mean={fold_targets.mean():.6f}, std={fold_targets.std():.6f}, "
                      f"range=[{fold_targets.min():.6f}, {fold_targets.max():.6f}]")
                print(f"  Metrics: {metrics}")

            fold_metrics.append(metrics)
            all_y_true.append(fold_targets)
            all_y_pred.append(fold_preds)

            # Report intermediate result
            mean_metric_so_far = np.mean([m.get(optimize_metric, 0) for m in fold_metrics])
            if higher_is_better:
                trial.report(-mean_metric_so_far, fold_idx)
            else:
                trial.report(mean_metric_so_far, fold_idx)

            if trial.should_prune():
                raise optuna.TrialPruned()

        # Combine predictions and compute CV metrics
        combined_y_true = np.concatenate(all_y_true)
        combined_y_pred = np.concatenate(all_y_pred)

        # For binary classification, fit isotonic regression calibrator
        if task_type == 'binary':
            try:
                calibrator = IsotonicRegression(out_of_bounds='clip')
                calibrator.fit(combined_y_pred.flatten(), combined_y_true.flatten())
                
                # Store calibrator thresholds for later use
                trial.set_user_attr('calibrator_X', calibrator.X_thresholds_.tolist())
                trial.set_user_attr('calibrator_y', calibrator.y_thresholds_.tolist())
                
                # Compute calibrated predictions and find optimal threshold
                calibrated_preds = calibrator.predict(combined_y_pred.flatten())
                optimal_threshold, _ = find_optimal_threshold(
                    combined_y_true.flatten(), 
                    calibrated_preds, 
                    metric='youden'
                )
                trial.set_user_attr('optimal_threshold', float(optimal_threshold))
                trial.set_user_attr('calibrated', True)
            except Exception as e:
                # If calibration fails, store uncalibrated threshold
                optimal_threshold, _ = find_optimal_threshold(
                    combined_y_true.flatten(),
                    combined_y_pred.flatten(),
                    metric='youden'
                )
                trial.set_user_attr('optimal_threshold', float(optimal_threshold))
                trial.set_user_attr('calibrated', False)
                trial.set_user_attr('calibration_error', str(e))

        # For multilabel, optimize per-label thresholds on combined CV predictions
        if task_type == 'multilabel':
            combined_proba = 1 / (1 + np.exp(-combined_y_pred))
            optimal_thresholds = find_optimal_thresholds_multilabel(
                combined_y_true, combined_proba, metric='f1',
            )
            trial.set_user_attr('optimal_thresholds', optimal_thresholds.tolist())
            # Recompute metrics using optimized thresholds
            cv_metrics = compute_multilabel_metrics(
                combined_y_true, combined_y_pred, threshold=optimal_thresholds,
            )
        else:
            cv_metrics = compute_metrics(combined_y_true, combined_y_pred, task_type, num_classes)

        # Calculate mean and std metrics across folds
        mean_metrics = {}
        std_metrics = {}
        for key in fold_metrics[0].keys():
            val = fold_metrics[0][key]
            # Check for numeric types including numpy scalars
            if isinstance(val, (int, float, np.integer, np.floating)):
                values = [float(m[key]) for m in fold_metrics]
                mean_metrics[key] = float(np.mean(values))
                std_metrics[key] = float(np.std(values))

        # Store metrics as user attributes
        for key, value in cv_metrics.items():
            trial.set_user_attr(f'cv_{key}', float(value) if isinstance(value, (int, float, np.integer, np.floating)) else value)
        for key, value in mean_metrics.items():
            trial.set_user_attr(f'mean_{key}', float(value))
        for key, value in std_metrics.items():
            trial.set_user_attr(f'std_{key}', float(value))
        trial.set_user_attr('fold_metrics', fold_metrics)

        # Return value for optimization (Optuna minimizes by default)
        result = mean_metrics.get(optimize_metric, 0)
        if higher_is_better:
            return -result
        else:
            return result

    return objective


def train_single_fold_fusion(
        mpnn_emb: np.ndarray,
        text_emb: np.ndarray,
        targets: np.ndarray,
        train_indices: np.ndarray,
        val_indices: np.ndarray,
        hyperparams: Dict[str, Any],
        mpnn_dim: int,
        text_dim: int,
        d_out: int,
        fusion_type: str,
        max_epochs: int,
        patience: int,
        device: torch.device,
        task_type: str,
        optimize_metric: str,
        num_classes: Optional[int] = None,
        no_class_weight: bool = False,
        masked: bool = False,
        mono: bool = False,
        mono_weight: float = 1.0,
        scale_targets: bool = False,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Train and evaluate a single fold for fusion models."""
    from chemperium.model.fusion import ConcatFusionModel, CrossAttentionFusionModel
    from chemperium.training.run import monotonic_penalty, nan_safe_optimizer_step

    logger = logging.getLogger('chemperium.hpo')
    higher_is_better = optimize_metric not in ['loss', 'mae', 'rmse']

    train_mpnn = mpnn_emb[train_indices]
    val_mpnn = mpnn_emb[val_indices]
    train_text = text_emb[train_indices]
    val_text = text_emb[val_indices]
    train_y = targets[train_indices]
    val_y = targets[val_indices]

    # Fit target scaler on train fold only so metrics are reported on the raw
    # target scale (matches how DataLoader.get_outputs handles standard MPNN).
    target_scaler = None
    if scale_targets and task_type == 'regression':
        from sklearn.preprocessing import MinMaxScaler
        y_train_fit = train_y if train_y.ndim == 2 else train_y.reshape(-1, 1)
        y_val_fit = val_y if val_y.ndim == 2 else val_y.reshape(-1, 1)
        target_scaler = MinMaxScaler(copy=True)
        target_scaler.fit(y_train_fit)
        train_y = target_scaler.transform(y_train_fit).astype(np.float32)
        val_y = target_scaler.transform(y_val_fit).astype(np.float32)

    projection_dim = hyperparams.get('projection_dim', 128)
    num_heads = hyperparams.get('num_heads', 4)

    # For binary fusion: use BCEWithLogitsLoss with pos_weight for class
    # imbalance handling, and output raw logits (activation='linear').
    # Sigmoid is applied after forward pass for metrics/predictions.
    if task_type == 'binary':
        activation = 'linear'
    else:
        activation = get_output_activation(task_type)

    ModelClass = CrossAttentionFusionModel if fusion_type == 'cross_attention' else ConcatFusionModel

    model = ModelClass(
        mpnn_dim=mpnn_dim,
        text_dim=text_dim,
        projection_dim=projection_dim,
        hidden_size=hyperparams['hidden_size'],
        num_layers=hyperparams['num_layers'],
        output_size=d_out,
        hidden_activation=hyperparams['hidden_activation'],
        activation=activation,
        dropout=hyperparams['dropout'],
        l2=hyperparams['l2'],
        num_heads=num_heads,
    )

    try:
        model = model.to(device)
    except RuntimeError:
        model = model.to('cpu')

    batch_size = hyperparams['batch_size']

    # Build 3-tensor data loaders
    train_loader = _create_fusion_data_loader(train_mpnn, train_text, train_y, batch_size, shuffle=True)
    val_loader = _create_fusion_data_loader(val_mpnn, val_text, val_y, batch_size, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=hyperparams['init_lr'], weight_decay=0)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=hyperparams['decay'])

    if task_type == 'binary':
        n_pos = float(train_y.sum())
        n_neg = float(len(train_y) - n_pos)
        pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    elif task_type == 'multilabel':
        if not no_class_weight:
            ml_pos_weight = compute_multilabel_pos_weight(train_y).to(device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=ml_pos_weight)
        else:
            criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = get_loss_function(task_type, masked=masked)

    early_stopping = EarlyStopping(patience=patience, min_delta=1e-8)

    best_metric = -np.inf if higher_is_better else np.inf
    best_metrics = None
    best_state = None

    for epoch in range(max_epochs):
        # Training
        model.train()
        total_loss = 0.0
        n_samples = 0
        for x_mpnn, x_text, y_batch in train_loader:
            try:
                x_mpnn = x_mpnn.to(device)
                x_text = x_text.to(device)
                y_batch = y_batch.to(device)
            except RuntimeError:
                x_mpnn = x_mpnn.to('cpu')
                x_text = x_text.to('cpu')
                y_batch = y_batch.to('cpu')

            optimizer.zero_grad()
            outputs = model(x_mpnn, x_text)

            if task_type == 'multiclass':
                loss = criterion(outputs, y_batch.long().squeeze())
            else:
                loss = criterion(outputs, y_batch)

            if mono and outputs.dim() == 2 and outputs.shape[1] > 1:
                loss = loss + mono_weight * monotonic_penalty(outputs, y_batch, masked)

            if hasattr(model, 'get_l2_loss'):
                loss = loss + model.get_l2_loss()

            loss.backward()
            if not nan_safe_optimizer_step(loss, optimizer, model, clip_value=0.1):
                logger.warning(
                    f"Skipping non-finite loss in fusion HPO fold at epoch {epoch}")
                continue
            total_loss += loss.item() * len(y_batch)
            n_samples += len(y_batch)

        # Validation
        val_loss, val_preds, val_targets = _validate_epoch_fusion(
            model, val_loader, criterion, device, task_type
        )

        # Metrics are computed on the scaled space to match the MPNN HPO
        # path (which reports R²/RMSE on MinMaxScaler-transformed targets).
        metrics = compute_metrics(val_targets, val_preds, task_type, num_classes)
        metrics['loss'] = val_loss

        current_metric = metrics.get(optimize_metric, val_loss)
        is_better = (current_metric > best_metric) if higher_is_better else (current_metric < best_metric)

        if is_better:
            best_metric = current_metric
            best_metrics = metrics.copy()
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        scheduler.step()

        if early_stopping(val_loss, model):
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    _, final_preds, final_targets = _validate_epoch_fusion(
        model, val_loader, criterion, device, task_type
    )
    final_metrics = compute_metrics(final_targets, final_preds, task_type, num_classes)

    del model, optimizer, scheduler, train_loader, val_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return final_metrics, final_preds, final_targets


def _create_fusion_data_loader(
        mpnn_x: np.ndarray, text_x: np.ndarray, y: np.ndarray,
        batch_size: int, shuffle: bool = True):
    """Create a DataLoader for fusion models (3-tensor dataset)."""
    from torch.utils.data import TensorDataset, DataLoader as TorchDataLoader

    mpnn_tensor = torch.tensor(mpnn_x, dtype=torch.float32)
    text_tensor = torch.tensor(text_x, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)

    dataset = TensorDataset(mpnn_tensor, text_tensor, y_tensor)
    return TorchDataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _validate_epoch_fusion(
        model: nn.Module,
        data_loader,
        criterion: nn.Module,
        device: torch.device,
        task_type: str
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Run validation for fusion models and return loss with predictions."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    n_samples = 0

    with torch.no_grad():
        for x_mpnn, x_text, y in data_loader:
            try:
                x_mpnn = x_mpnn.to(device)
                x_text = x_text.to(device)
                y = y.to(device)
            except RuntimeError:
                x_mpnn = x_mpnn.to('cpu')
                x_text = x_text.to('cpu')
                y = y.to('cpu')

            outputs = model(x_mpnn, x_text)

            if task_type == 'multiclass':
                loss = criterion(outputs, y.long().squeeze())
            else:
                loss = criterion(outputs, y)

            total_loss += loss.item() * len(y)
            n_samples += len(y)
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    avg_loss = total_loss / n_samples if n_samples > 0 else 0.0
    predictions = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    # Apply sigmoid to convert logits to probabilities for binary fusion
    if task_type == 'binary' and predictions.max() > 1.0 or predictions.min() < 0.0:
        from scipy.special import expit
        predictions = expit(predictions)

    return avg_loss, predictions, targets


def create_fusion_objective(
        mpnn_embeddings: np.ndarray,
        text_embeddings: np.ndarray,
        targets: np.ndarray,
        inp: Any,
        task_type: str,
        n_folds: int,
        max_epochs: int,
        patience: int,
        device: torch.device,
        seed: int,
        optimize_metric: str,
        num_classes: Optional[int] = None
):
    """Create the objective function for fusion HPO."""
    higher_is_better = optimize_metric not in ['loss', 'mae', 'rmse']
    mpnn_dim = mpnn_embeddings.shape[1]
    text_dim = text_embeddings.shape[1]
    fusion_type = getattr(inp, 'fusion_type', 'concat')

    # Determine output dimension
    if task_type == 'binary':
        d_out = 1
    elif task_type == 'multiclass':
        d_out = num_classes if num_classes else len(np.unique(targets))
    elif task_type == 'multilabel':
        d_out = targets.shape[1] if len(targets.shape) > 1 else 1
    else:  # regression — support multi-target
        d_out = targets.shape[1] if len(targets.shape) > 1 else 1

    def objective(trial: optuna.Trial) -> float:
        """Optuna objective for fusion (MPNN + text) HPO.

        Samples FFN/fusion hyperparameters, trains one fusion model per CV
        fold on pre-computed MPNN and text embeddings, and returns the mean
        validation metric across folds.

        Args:
            trial: Active Optuna trial used to sample hyperparameters.

        Returns:
            Mean fold validation metric for this trial.
        """
        # Sample FFN hyperparameters
        hyperparams = {
            'num_layers': trial.suggest_int('num_layers', 1, 5),
            'hidden_size': trial.suggest_categorical('hidden_size', [64, 128, 256, 512]),
            'dropout': trial.suggest_float('dropout', 0.0, 0.5, step=0.05),
            'l2': trial.suggest_float('l2', 1e-8, 1e-2, log=True),
            'init_lr': trial.suggest_float('init_lr', 1e-5, 1e-2, log=True),
            'decay': trial.suggest_float('decay', 0.9, 0.999),
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128, 256]),
            'hidden_activation': trial.suggest_categorical('hidden_activation', ['ReLU', 'LeakyReLU', 'swish', 'ELU']),
            'activation': get_output_activation(task_type),
        }

        # Fusion-specific hyperparameters
        hyperparams['projection_dim'] = trial.suggest_categorical('projection_dim', [32, 64, 128, 256])

        if fusion_type == 'cross_attention':
            # Ensure projection_dim is divisible by num_heads
            proj_dim = hyperparams['projection_dim']
            valid_heads = [h for h in [1, 2, 4, 8] if proj_dim % h == 0]
            hyperparams['num_heads'] = trial.suggest_categorical('num_heads', valid_heads)

        # Monotonic penalty weight (shared with the MPNN objective)
        if getattr(inp, 'monotonic', False):
            hyperparams['monotonic_weight'] = trial.suggest_float(
                'monotonic_weight', 0.01, 10.0, log=True)

        # Cross-validation
        indices = np.arange(len(targets))

        if task_type in ['binary', 'multiclass']:
            y_for_split = targets.flatten().astype(int)
            kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            splits = list(kfold.split(indices, y_for_split))
        else:
            kfold = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
            splits = list(kfold.split(indices))

        fold_metrics: List[Dict[str, float]] = []
        all_y_true = []
        all_y_pred = []

        for fold_idx, (train_indices, val_indices) in enumerate(splits):
            metrics, fold_preds, fold_targets = train_single_fold_fusion(
                mpnn_emb=mpnn_embeddings,
                text_emb=text_embeddings,
                targets=targets,
                train_indices=train_indices,
                val_indices=val_indices,
                hyperparams=hyperparams,
                mpnn_dim=mpnn_dim,
                text_dim=text_dim,
                d_out=d_out,
                fusion_type=fusion_type,
                max_epochs=max_epochs,
                patience=patience,
                device=device,
                task_type=task_type,
                optimize_metric=optimize_metric,
                num_classes=num_classes,
                no_class_weight=getattr(inp, 'no_class_weight', False),
                masked=getattr(inp, 'masked', False),
                mono=getattr(inp, 'monotonic', False),
                mono_weight=float(hyperparams.get('monotonic_weight', 1.0)),
                scale_targets=bool(getattr(inp, 'scaler', True)),
            )

            if trial.number == 0 and fold_idx == 0:
                print(f"\n[DIAGNOSTIC] Trial 0, Fold 0:")
                print(f"  Predictions: n={len(fold_preds)}, mean={fold_preds.mean():.6f}, std={fold_preds.std():.6f}, "
                      f"range=[{fold_preds.min():.6f}, {fold_preds.max():.6f}]")
                print(f"  Targets:     n={len(fold_targets)}, mean={fold_targets.mean():.6f}, std={fold_targets.std():.6f}, "
                      f"range=[{fold_targets.min():.6f}, {fold_targets.max():.6f}]")
                print(f"  Metrics: {metrics}")

            fold_metrics.append(metrics)
            all_y_true.append(fold_targets)
            all_y_pred.append(fold_preds)

            mean_metric_so_far = np.mean([m.get(optimize_metric, 0) for m in fold_metrics])
            if higher_is_better:
                trial.report(-mean_metric_so_far, fold_idx)
            else:
                trial.report(mean_metric_so_far, fold_idx)

            if trial.should_prune():
                raise optuna.TrialPruned()

        combined_y_true = np.concatenate(all_y_true)
        combined_y_pred = np.concatenate(all_y_pred)

        # Isotonic calibration for binary classification
        if task_type == 'binary':
            try:
                calibrator = IsotonicRegression(out_of_bounds='clip')
                calibrator.fit(combined_y_pred.flatten(), combined_y_true.flatten())

                trial.set_user_attr('calibrator_X', calibrator.X_thresholds_.tolist())
                trial.set_user_attr('calibrator_y', calibrator.y_thresholds_.tolist())

                calibrated_preds = calibrator.predict(combined_y_pred.flatten())
                optimal_threshold, _ = find_optimal_threshold(
                    combined_y_true.flatten(),
                    calibrated_preds,
                    metric='youden'
                )
                trial.set_user_attr('optimal_threshold', float(optimal_threshold))
                trial.set_user_attr('calibrated', True)
            except Exception as e:
                optimal_threshold, _ = find_optimal_threshold(
                    combined_y_true.flatten(),
                    combined_y_pred.flatten(),
                    metric='youden'
                )
                trial.set_user_attr('optimal_threshold', float(optimal_threshold))
                trial.set_user_attr('calibrated', False)
                trial.set_user_attr('calibration_error', str(e))

        cv_metrics = compute_metrics(combined_y_true, combined_y_pred, task_type, num_classes)

        mean_metrics = {}
        std_metrics = {}
        for key in fold_metrics[0].keys():
            val = fold_metrics[0][key]
            if isinstance(val, (int, float, np.integer, np.floating)):
                values = [float(m[key]) for m in fold_metrics]
                mean_metrics[key] = float(np.mean(values))
                std_metrics[key] = float(np.std(values))

        for key, value in cv_metrics.items():
            trial.set_user_attr(f'cv_{key}', float(value) if isinstance(value, (int, float, np.integer, np.floating)) else value)
        for key, value in mean_metrics.items():
            trial.set_user_attr(f'mean_{key}', float(value))
        for key, value in std_metrics.items():
            trial.set_user_attr(f'std_{key}', float(value))
        trial.set_user_attr('fold_metrics', fold_metrics)

        result = mean_metrics.get(optimize_metric, 0)
        if higher_is_better:
            return -result
        else:
            return result

    return objective


def run_optimization(inp: Any) -> optuna.Study:
    """
    Run Bayesian hyperparameter optimization.
    
    Args:
        inp: Input arguments object containing all configuration
    
    Returns:
        Completed Optuna study
    """
    # Extract parameters from inp
    data_file = inp.input_file
    property_name = inp.property
    save_dir = inp.save_dir
    task_type = inp.task_type
    n_trials = inp.n_trials
    n_folds = inp.n_folds
    study_name = inp.study_name
    seed = inp.seed
    max_epochs = inp.max_epochs
    patience = inp.patience
    n_startup_trials = inp.n_startup_trials
    n_jobs = inp.n_jobs
    resume = inp.resume_study
    optimize_metric = inp.optimize_metric or get_default_optimize_metric(task_type)
    num_classes = inp.num_classes

    # Setup
    os.makedirs(save_dir, exist_ok=True)
    logger = setup_logging(save_dir, study_name)

    # Determine model type
    is_fusion = getattr(inp, 'fusion', False)
    is_fingerprint = inp.fingerprint is not None
    is_embedding = getattr(inp, 'embedding', False) and getattr(inp, 'embedding_dir', None) is not None

    if is_fusion:
        fusion_type = getattr(inp, 'fusion_type', 'concat')
        model_type = f"Fusion ({fusion_type})"
    elif is_embedding:
        embedding_layer = getattr(inp, 'embedding_layer', 'readout')
        model_type = f"FFN (embedding:{embedding_layer})"
    elif is_fingerprint:
        model_type = f"FFN ({inp.fingerprint})"
    else:
        model_type = "3D MPNN" if inp.include_3d else "2D MPNN"

    logger.info(f"Starting {task_type.upper()} hyperparameter optimization")
    logger.info(f"Model type: {model_type}")
    logger.info(f"Optimization metric: {optimize_metric.upper()}")
    logger.info(f"Data file: {data_file}")
    logger.info(f"Property: {property_name}")
    logger.info(f"Number of trials: {n_trials}")
    logger.info(f"Cross-validation folds: {n_folds}")
    
    if not is_fingerprint:
        logger.info(f"Mean readout: {inp.mean_readout}")
        if inp.include_3d:
            logger.info(f"3D features - RDF: {inp.rdf}, MFD: {inp.mfd}")

    # Set seeds
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Check GPU
    if torch.cuda.is_available():
        device = torch.device('cuda')
        logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        logger.info("Using CPU")

    # Load data
    logger.info("Loading data...")

    # Fusion mode: load pre-computed embeddings directly (no DataLoader needed)
    fusion_mpnn_embeddings = None
    fusion_text_embeddings = None
    fusion_targets = None

    if is_fusion:
        import pandas as pd
        from chemperium.training.represent import Representation

        logger.info("Fusion mode: loading pre-computed embeddings")
        fusion_type = getattr(inp, 'fusion_type', 'concat')

        # Load training data for targets and SMILES
        df_train = pd.read_csv(data_file)
        smiles_col = None
        for col in ['isosmiles', 'smiles', 'SMILES', 'canonical_smiles']:
            if col in df_train.columns:
                smiles_col = col
                break
        if smiles_col is None:
            raise ValueError("No SMILES column found in data file")

        train_smiles = df_train[smiles_col].tolist()
        # For multi-target regression / multilabel, read ALL property columns.
        # Binary / multiclass use a single label column.
        if task_type in ('binary', 'multiclass'):
            fusion_targets = df_train[property_name[0]].values.astype(np.float32)
        else:
            fusion_targets = df_train[list(property_name)].values.astype(np.float32)

        # Extract MPNN embeddings
        embedding_layer = getattr(inp, 'embedding_layer', 'readout')
        rep = Representation(data_location=inp.embedding_dir, layer=embedding_layer)
        correct_smiles, mpnn_emb = rep.predict(train_smiles)

        # Align MPNN embeddings
        smi_to_idx = {s: i for i, s in enumerate(correct_smiles)}
        mpnn_indices = []
        keep_mask = []
        for i, smi in enumerate(train_smiles):
            if smi in smi_to_idx:
                mpnn_indices.append(smi_to_idx[smi])
                keep_mask.append(i)
        mpnn_emb = mpnn_emb[mpnn_indices]
        aligned_smiles = [train_smiles[i] for i in keep_mask]
        fusion_targets = fusion_targets[keep_mask]

        # Load or compute text embeddings
        text_file = getattr(inp, 'text_embedding_file', None)

        if text_file is not None and os.path.exists(text_file):
            # Load pre-computed text embeddings
            logger.info(f"Loading text embeddings from {text_file}")
            text_data = np.load(text_file, allow_pickle=True)

            if text_file.endswith('.npz'):
                text_emb = text_data['X'].astype(np.float32)
                text_smiles = text_data['smiles'].tolist()
            else:
                text_emb = text_data.astype(np.float32)
                text_smiles = None

            # Align text embeddings with MPNN embeddings
            if text_smiles is not None:
                text_smi_to_idx = {s: i for i, s in enumerate(text_smiles)}
                text_indices = []
                final_keep = []
                for i, smi in enumerate(aligned_smiles):
                    if smi in text_smi_to_idx:
                        text_indices.append(text_smi_to_idx[smi])
                        final_keep.append(i)
                text_emb = text_emb[text_indices]
                mpnn_emb = mpnn_emb[final_keep]
                fusion_targets = fusion_targets[final_keep]
            else:
                assert len(text_emb) == len(mpnn_emb), (
                    f"Text ({len(text_emb)}) and MPNN ({len(mpnn_emb)}) embeddings must match"
                )
        else:
            # Encode text descriptions on-the-fly from CSV
            description_col = getattr(inp, 'description_column', 'llm_description')
            text_encoder_model = getattr(inp, 'text_encoder_model', 'all-MiniLM-L6-v2')

            if description_col not in df_train.columns:
                raise ValueError(
                    f"Column '{description_col}' not found in {data_file}. "
                    f"Provide --text_embedding_file or ensure the CSV has a "
                    f"'{description_col}' column."
                )

            logger.info(f"Encoding text descriptions on-the-fly with {text_encoder_model}")
            from sentence_transformers import SentenceTransformer
            st_model = SentenceTransformer(text_encoder_model)

            # Get descriptions aligned with MPNN-filtered molecules
            aligned_descriptions = [df_train.iloc[i][description_col] for i in keep_mask]

            # Drop rows with missing descriptions
            valid = [j for j, d in enumerate(aligned_descriptions)
                     if isinstance(d, str) and len(d.strip()) > 0]
            if len(valid) < len(aligned_descriptions):
                n_dropped = len(aligned_descriptions) - len(valid)
                logger.warning(f"Dropping {n_dropped} rows with missing descriptions")
                aligned_descriptions = [aligned_descriptions[j] for j in valid]
                mpnn_emb = mpnn_emb[valid]
                fusion_targets = fusion_targets[valid]
                aligned_smiles = [aligned_smiles[j] for j in valid]

            text_emb = st_model.encode(
                aligned_descriptions,
                batch_size=256,
                show_progress_bar=True,
                convert_to_numpy=True,
            ).astype(np.float32)
            logger.info(f"Encoded {len(text_emb)} descriptions -> dim {text_emb.shape[1]}")

            # Save for reuse
            text_emb_file = os.path.join(save_dir, 'train_text_embeddings.npz')
            np.savez(text_emb_file, X=text_emb, smiles=np.array(aligned_smiles))
            logger.info(f"Text embeddings saved to {text_emb_file}")

        # Ablation: shuffle text embeddings
        if getattr(inp, 'shuffle_text', False):
            logger.info("ABLATION: Shuffling text embeddings randomly")
            rng = np.random.RandomState(seed)
            perm = rng.permutation(len(text_emb))
            text_emb = text_emb[perm]

        fusion_mpnn_embeddings = mpnn_emb
        fusion_text_embeddings = text_emb

        # Ensure targets shape
        if len(fusion_targets.shape) == 1:
            fusion_targets = fusion_targets.reshape(-1, 1) if task_type != 'multiclass' else fusion_targets

        logger.info(f"Fusion data: {len(fusion_targets)} samples, "
                    f"MPNN dim={fusion_mpnn_embeddings.shape[1]}, "
                    f"Text dim={fusion_text_embeddings.shape[1]}")

        # Save for reuse
        np.savez(os.path.join(save_dir, 'fusion_embeddings.npz'),
                 mpnn=fusion_mpnn_embeddings, text=fusion_text_embeddings,
                 y=fusion_targets)

    logger.info(f"Scaler enabled: {getattr(inp, 'scaler', 'Not set')}")

    if is_fusion:
        dl = None  # Not needed for fusion
    else:
        dl = DataLoader(inp)

    if is_fusion:
        pass  # Already logged above
    elif is_fingerprint:
        logger.info(f"Loaded {len(dl.x)} molecules with {dl.x.shape[1]}-dimensional {inp.fingerprint} fingerprints")
    elif is_embedding:
        logger.info(f"Loaded {len(dl.graphs)} molecules, extracting embeddings...")
        # Extract embeddings using Representation class
        from chemperium.training.represent import Representation

        embedding_layer = getattr(inp, 'embedding_layer', 'readout')
        rep = Representation(data_location=inp.embedding_dir, layer=embedding_layer)

        # Get SMILES from DataLoader (convert to list if numpy array)
        smiles_list = dl.smiles
        if isinstance(smiles_list, np.ndarray):
            smiles_list = smiles_list.tolist()

        # Extract embeddings — Representation can drop SMILES the embedder cannot
        # featurize (different no_hydrogens/feature settings than the current run),
        # so realign dl.y/dl.smiles to the surviving rows before assignment.
        correct_smiles, embeddings = rep.predict(smiles_list)
        if len(correct_smiles) != len(smiles_list):
            logger.warning(
                f"Embedder filtered {len(smiles_list) - len(correct_smiles)} of "
                f"{len(smiles_list)} molecules; realigning targets."
            )
            keep_idx = [i for i, s in enumerate(smiles_list) if s in set(correct_smiles)]
            dl.y = dl.y[keep_idx]
            dl.smiles = np.array(smiles_list)[keep_idx]
            if hasattr(dl, 'graphs') and dl.graphs is not None:
                dl.graphs = [dl.graphs[i] for i in keep_idx]

        # Store embeddings in dl.x (like fingerprints)
        dl.x = embeddings.astype(np.float32)

        # Save embeddings for potential reuse
        embeddings_file = os.path.join(save_dir, 'train_embeddings.npz')
        np.savez(embeddings_file, X=dl.x, y=dl.y, smiles=np.array(smiles_list))
        
        logger.info(f"Extracted {dl.x.shape[0]} embeddings with dimension {dl.x.shape[1]} (layer: {embedding_layer})")
        logger.info(f"Embeddings saved to {embeddings_file}")
    else:
        logger.info(f"Loaded {len(dl.graphs)} molecules")

    # Log data distribution
    if task_type == 'binary':
        y_values = fusion_targets.flatten() if is_fusion else dl.y.flatten()
        n_positive = np.sum(y_values == 1)
        n_negative = np.sum(y_values == 0)
        logger.info(f"Class distribution: {n_negative} negative (0), {n_positive} positive (1)")
        logger.info(f"Class balance: {n_positive / len(y_values):.2%} positive")
    elif task_type == 'multiclass':
        y_mc = fusion_targets if is_fusion else dl.y
        if num_classes is None:
            num_classes = len(np.unique(y_mc))
            inp.num_classes = num_classes
        logger.info(f"Number of classes: {num_classes}")
        for c in range(num_classes):
            count = np.sum(y_mc.flatten() == c)
            logger.info(f"  Class {c}: {count} samples")
    elif task_type == 'multilabel':
        y_ml = fusion_targets if is_fusion else dl.y
        n_labels = y_ml.shape[1] if len(y_ml.shape) > 1 else 1
        logger.info(f"Number of labels: {n_labels}")
    else:  # regression
        y_reg = fusion_targets if is_fusion else dl.y
        logger.info(f"Target range: [{np.nanmin(y_reg):.6f}, {np.nanmax(y_reg):.6f}]")
        logger.info(f"Target mean: {np.nanmean(y_reg):.6f}, std: {np.nanstd(y_reg):.6f}")
        if np.nanstd(y_reg) < 1e-6:
            logger.warning("WARNING: Target values have near-zero variance! All values may be identical.")
        n_nan = int(np.isnan(y_reg).sum())
        if n_nan > 0:
            n_total = int(y_reg.size)
            logger.warning(
                f"Regression targets contain {n_nan}/{n_total} NaN cells "
                f"({100.0 * n_nan / n_total:.1f}%)."
            )
            if not getattr(inp, 'masked', False):
                logger.warning(
                    "Auto-enabling --masked for HPO so MSE skips NaN cells "
                    "instead of producing NaN losses every batch."
                )
                inp.masked = True
            logger.warning(f"  Unique values: {np.unique(y_reg)[:10]}...")  # Show first 10 unique values

    # Create Optuna study
    sampler = TPESampler(
        seed=seed,
        n_startup_trials=n_startup_trials,
        multivariate=True
    )

    pruner = MedianPruner(
        n_startup_trials=5,
        n_warmup_steps=1,
        interval_steps=1
    )

    # Determine optimization direction
    higher_is_better = optimize_metric not in ['loss', 'mae', 'rmse']
    direction = 'minimize'  # We negate higher-is-better metrics

    storage = None
    if resume:
        storage_path = os.path.join(save_dir, f"{study_name}.db")
        storage = f"sqlite:///{storage_path}"
        if os.path.exists(storage_path):
            logger.info(f"Resuming study from {storage_path}")
            study = optuna.load_study(
                study_name=study_name,
                storage=storage,
                sampler=sampler,
                pruner=pruner
            )
        else:
            study = optuna.create_study(
                study_name=study_name,
                direction=direction,
                sampler=sampler,
                pruner=pruner,
                storage=storage,
                load_if_exists=False
            )
    else:
        logger.info("Using in-memory study (use --resume_study for persistent storage)")
        study = optuna.create_study(
            study_name=study_name,
            direction=direction,
            sampler=sampler,
            pruner=pruner
        )

    # Create objective function
    if is_fusion:
        objective = create_fusion_objective(
            mpnn_embeddings=fusion_mpnn_embeddings,
            text_embeddings=fusion_text_embeddings,
            targets=fusion_targets,
            inp=inp,
            task_type=task_type,
            n_folds=n_folds,
            max_epochs=max_epochs,
            patience=patience,
            device=device,
            seed=seed,
            optimize_metric=optimize_metric,
            num_classes=num_classes
        )
    else:
        objective = create_objective(
            dl=dl,
            inp=inp,
            task_type=task_type,
            n_folds=n_folds,
            max_epochs=max_epochs,
            patience=patience,
            device=device,
            seed=seed,
            optimize_metric=optimize_metric,
            num_classes=num_classes
        )

    # Logging callback
    def logging_callback(study, trial):
        """Log trial progress to file/console after each Optuna trial.

        Reports the per-trial metric, its CV standard deviation, and the
        running best value; for regression also reports R\\ :sup:`2`.

        Args:
            study: The active Optuna study.
            trial: The trial that just finished (any state).
        """
        if trial.state == optuna.trial.TrialState.COMPLETE:
            best_value = study.best_value
            if higher_is_better:
                best_value = -best_value
            
            current_metric = trial.user_attrs.get(f'mean_{optimize_metric}', None)
            current_std = trial.user_attrs.get(f'std_{optimize_metric}', 0.0)
            
            if current_metric is None:
                logger.warning(f"Trial {trial.number} - mean_{optimize_metric} NOT FOUND!")
                current_metric = 0.0
            
            # Build log message
            msg = f"Trial {trial.number} - {optimize_metric.upper()}: {current_metric:.4f}+/-{current_std:.4f}"
            
            # For regression, also show R2
            if task_type == 'regression':
                mean_r2 = trial.user_attrs.get('mean_r2', None)
                std_r2 = trial.user_attrs.get('std_r2', 0.0)
                if mean_r2 is not None:
                    msg += f", R2: {mean_r2:.4f}+/-{std_r2:.4f}"
            
            msg += f" [Best: {best_value:.4f}]"
            logger.info(msg)
            print(msg)  # Also print to stdout for visibility
            
        elif trial.state == optuna.trial.TrialState.PRUNED:
            logger.info(f"Trial {trial.number} was pruned")

    # Run optimization
    logger.info("Starting optimization...")
    callbacks = [logging_callback]
    wandb_cb = make_optuna_wandb_callback(inp, metric_name=optimize_metric)
    if wandb_cb is not None:
        callbacks.append(wandb_cb)
    study.optimize(
        objective,
        n_trials=n_trials,
        n_jobs=n_jobs,
        callbacks=callbacks,
        show_progress_bar=True
    )

    # Report results
    logger.info("\n" + "=" * 70)
    logger.info("OPTIMIZATION COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Best trial: {study.best_trial.number}")
    
    # Also print to stdout
    print("\n" + "=" * 70)
    print("OPTIMIZATION COMPLETE")
    print("=" * 70)
    print(f"Best trial: {study.best_trial.number}")

    best_trial = study.best_trial
    logger.info(f"\nBest Metrics (mean +/- std across {n_folds} folds):")
    print(f"\nBest Metrics (mean +/- std across {n_folds} folds):")
    
    # Log relevant metrics based on task type
    if task_type == 'binary':
        for metric in ['auc_roc', 'accuracy', 'f1', 'mcc', 'precision', 'recall', 'sensitivity', 'specificity']:
            mean_val = best_trial.user_attrs.get(f'mean_{metric}', 0)
            std_val = best_trial.user_attrs.get(f'std_{metric}', 0)
            msg = f"  {metric}: {mean_val:.4f} +/- {std_val:.4f}"
            logger.info(msg)
            print(msg)
    elif task_type == 'multiclass':
        for metric in ['accuracy', 'auc_roc', 'f1_macro', 'f1_weighted', 'precision_macro', 'recall_macro']:
            mean_val = best_trial.user_attrs.get(f'mean_{metric}', 0)
            std_val = best_trial.user_attrs.get(f'std_{metric}', 0)
            msg = f"  {metric}: {mean_val:.4f} +/- {std_val:.4f}"
            logger.info(msg)
            print(msg)
    elif task_type == 'multilabel':
        for metric in ['f1_micro', 'f1_macro', 'auc_roc_macro', 'exact_match']:
            mean_val = best_trial.user_attrs.get(f'mean_{metric}', 0)
            std_val = best_trial.user_attrs.get(f'std_{metric}', 0)
            msg = f"  {metric}: {mean_val:.4f} +/- {std_val:.4f}"
            logger.info(msg)
            print(msg)
    else:  # regression
        for metric in ['mae', 'rmse', 'r2']:
            mean_val = best_trial.user_attrs.get(f'mean_{metric}', 0)
            std_val = best_trial.user_attrs.get(f'std_{metric}', 0)
            msg = f"  {metric}: {mean_val:.4f} +/- {std_val:.4f}"
            logger.info(msg)
            print(msg)

    logger.info("\nBest hyperparameters:")
    print("\nBest hyperparameters:")
    for key, value in study.best_params.items():
        msg = f"  {key}: {value}"
        logger.info(msg)
        print(msg)

    # Save results
    save_results(study, save_dir, study_name, task_type, optimize_metric, n_folds, inp)

    return study


def save_results(
        study: optuna.Study,
        save_dir: str,
        study_name: str,
        task_type: str,
        optimize_metric: str,
        n_folds: int,
        inp: Any
):
    """Save optimization results to files."""
    best_trial = study.best_trial

    # Determine if higher is better
    higher_is_better = optimize_metric not in ['loss', 'mae', 'rmse']

    # Determine model type
    is_fusion = getattr(inp, 'fusion', False)
    is_fingerprint = inp.fingerprint is not None
    is_embedding = getattr(inp, 'embedding', False) and getattr(inp, 'embedding_dir', None) is not None

    if is_fusion:
        fusion_type = getattr(inp, 'fusion_type', 'concat')
        model_type = f"fusion_{fusion_type}"
    elif is_embedding:
        embedding_layer = getattr(inp, 'embedding_layer', 'readout')
        model_type = f"ffn_embedding_{embedding_layer}"
    elif is_fingerprint:
        model_type = f"ffn_{inp.fingerprint}"
    else:
        model_type = "mpnn_3d" if inp.include_3d else "mpnn_2d"

    # Build results dictionary
    results = {
        'task_type': task_type,
        'model_type': model_type,
        'fingerprint': inp.fingerprint,
        'fusion': is_fusion,
        'fusion_type': getattr(inp, 'fusion_type', None) if is_fusion else None,
        'embedding': is_embedding or is_fusion,
        'embedding_dir': inp.embedding_dir if (is_embedding or is_fusion) else None,
        'embedding_layer': getattr(inp, 'embedding_layer', 'readout') if (is_embedding or is_fusion) else None,
        'text_embedding_file': getattr(inp, 'text_embedding_file', None) if is_fusion else None,
        'include_3d': inp.include_3d if not (is_fingerprint or is_embedding or is_fusion) else None,
        'mean_readout': inp.mean_readout if not (is_fingerprint or is_embedding or is_fusion) else None,
        'best_params': study.best_params,
        'optimize_metric': optimize_metric,
        'best_trial': study.best_trial.number,
        'n_trials': len(study.trials),
        'n_folds': n_folds,
        'best_value': -study.best_value if higher_is_better else study.best_value,
        'metrics': {}
    }

    # Add all mean and std metrics
    for key, value in best_trial.user_attrs.items():
        if key.startswith('mean_') or key.startswith('std_') or key.startswith('cv_'):
            if isinstance(value, (int, float)):
                results['metrics'][key] = value
    
    # Add optimal threshold(s) at top level for classification
    if task_type == 'binary':
        # Try to get from CV metrics first, then from mean
        optimal_threshold = best_trial.user_attrs.get('cv_threshold_optimal',
                            best_trial.user_attrs.get('mean_threshold_optimal', 0.5))
        results['optimal_threshold'] = float(optimal_threshold)
    elif task_type == 'multilabel':
        optimal_thresholds = best_trial.user_attrs.get('optimal_thresholds', None)
        if optimal_thresholds is not None:
            results['optimal_thresholds'] = optimal_thresholds

    # Save JSON
    best_params_file = os.path.join(save_dir, f"{study_name}_best_params.json")
    with open(best_params_file, 'w') as f:
        json.dump(results, f, indent=2)

    # Save calibrator for binary classification
    if task_type == 'binary':
        calibrator_X = best_trial.user_attrs.get('calibrator_X', None)
        calibrator_y = best_trial.user_attrs.get('calibrator_y', None)
        optimal_threshold = best_trial.user_attrs.get('optimal_threshold', 0.5)
        
        if calibrator_X is not None and calibrator_y is not None:
            calibrator_data = {
                'X_thresholds': calibrator_X,
                'y_thresholds': calibrator_y,
                'optimal_threshold': optimal_threshold
            }
            calibrator_file = os.path.join(save_dir, 'calibrator.json')
            with open(calibrator_file, 'w') as f:
                json.dump(calibrator_data, f, indent=2)
            print(f"Calibrator saved to {calibrator_file}")

    # Save all trials as CSV
    trials_df = study.trials_dataframe()
    trials_file = os.path.join(save_dir, f"{study_name}_all_trials.csv")
    trials_df.to_csv(trials_file, index=False)

    # Save parameter importance
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if len(completed_trials) >= 10:
        try:
            importance = optuna.importance.get_param_importances(study)
            importance_file = os.path.join(save_dir, f"{study_name}_param_importance.json")
            with open(importance_file, 'w') as f:
                json.dump(importance, f, indent=2)
        except Exception as e:
            print(f"Could not compute parameter importance: {e}")

    print(f"\nResults saved to {save_dir}")


def generate_training_command(
        best_params: Dict[str, Any],
        inp: Any
) -> str:
    """Generate the ``chemperium-train`` command for the optimized hyperparameters.

    The command trains the model that was optimized (same features and model type) and saves its weights.
    """
    is_fusion = getattr(inp, 'fusion', False)
    is_fingerprint = inp.fingerprint is not None
    is_embedding = getattr(inp, 'embedding', False) and getattr(inp, 'embedding_dir', None) is not None
    use_ffn = is_fingerprint or is_embedding

    cmd = [
        "chemperium-train",
        f"--data {inp.input_file}",
        f"--property {','.join(inp.property)}",
        f"--save_dir {inp.save_dir}/final_model",
        f"--num_layers {best_params['num_layers']}",
        f"--hidden_size {best_params['hidden_size']}",
        f"--dropout {best_params['dropout']}",
        f"--l2 {best_params['l2']}",
        f"--init_lr {best_params['init_lr']}",
        f"--decay {best_params['decay']}",
        f"--batch {best_params['batch_size']}",
        f"--hidden_activation {best_params['hidden_activation']}",
        f"--task_type {inp.task_type}",
    ]

    # Model-specific parameters
    if is_fusion:
        fusion_type = getattr(inp, 'fusion_type', 'concat')
        cmd.append("--2d")
        cmd.append("--fusion")
        cmd.append(f"--fusion_type {fusion_type}")
        cmd.append(f"--embedding_dir {inp.embedding_dir}")
        embedding_layer = getattr(inp, 'embedding_layer', 'readout')
        cmd.append(f"--embedding_layer {embedding_layer}")
        text_encoder = getattr(inp, 'text_encoder_model', 'all-MiniLM-L6-v2')
        cmd.append(f"--text_encoder_model {text_encoder}")
        desc_col = getattr(inp, 'description_column', 'llm_description')
        cmd.append(f"--description_column {desc_col}")
        if 'projection_dim' in best_params:
            cmd.append(f"--projection_dim {best_params['projection_dim']}")
        if 'num_heads' in best_params:
            cmd.append(f"--num_heads {best_params['num_heads']}")
        if getattr(inp, 'shuffle_text', False):
            cmd.append("--shuffle_text")
    elif is_embedding:
        # Embedding mode
        cmd.append("--embedding")
        cmd.append(f"--embedding_dir {inp.embedding_dir}")
        embedding_layer = getattr(inp, 'embedding_layer', 'readout')
        cmd.append(f"--embedding_layer {embedding_layer}")
    elif is_fingerprint:
        # Fingerprint mode
        cmd.append(f"--fingerprint {inp.fingerprint}")
        if inp.fingerprint == "llm":
            text_encoder = getattr(inp, 'text_encoder_model', 'all-MiniLM-L6-v2')
            desc_col = getattr(inp, 'description_column', 'llm_description')
            cmd.append(f"--text_encoder_model {text_encoder}")
            cmd.append(f"--description_column {desc_col}")
        elif inp.fingerprint == "precomputed":
            cmd.append(f"--fingerprint_file {inp.fingerprint_file}")
        if not inp.include_3d:
            cmd.append("--topology")  # no geometry: without it chemperium-train asks for coordinates
    else:
        # MPNN mode
        cmd.extend([
            f"--depth {best_params['depth']}",
            f"--hidden_message {best_params['hidden_message']}",
            f"--representation_size {best_params['representation_size']}",
            f"--message_activation {best_params['message_activation']}",
        ])
        if inp.mean_readout:
            cmd.append("--mean_readout")
        if getattr(inp, 'simple_features', False):
            cmd.append("--simple")
        if not inp.include_3d:
            cmd.append("--topology")  # --topology disables 3D (2D only mode)
        else:
            # 3D mode - add feature flags
            if inp.rdf:
                cmd.append("--rdf")
            if inp.mfd:
                cmd.append("--mfd")

    # Add activation based on task type
    activation = get_output_activation(inp.task_type)
    cmd.append(f"--activation {activation}")

    if best_params.get('batch_normalization', False):
        cmd.append("--batch_normalization")

    if inp.task_type == 'multiclass' and inp.num_classes:
        cmd.append(f"--num_classes {inp.num_classes}")

    if getattr(inp, 'masked', False):
        cmd.append("--masked")

    if getattr(inp, 'monotonic', False):
        cmd.append("--monotonic")
        if 'monotonic_weight' in best_params:
            cmd.append(f"--monotonic_weight {best_params['monotonic_weight']}")

    cmd.append("--store_models")  # without it the weights are not saved

    return " \\\n    ".join(cmd)


def run_hpo(
        input_file: str,
        prop: Union[str, List[str]],
        save_dir: str,
        task_type: str = "binary",
        input_args: Optional[Dict[str, Any]] = None
) -> optuna.Study:
    """
    Run hyperparameter optimization for Chemperium models.

    Main entry point for HPO on molecular property prediction tasks.

    Args:
        input_file (str): Path to CSV file with training data. Must contain
            'smiles' column and property columns.
        prop (Union[str, List[str]]): Target property name(s) to predict.
            Can be comma-separated string or list.
        save_dir (str): Directory to save HPO results.
        task_type (str): Type of prediction task. Options are 'binary'
            (binary classification, default), 'multiclass' (multi-class
            classification), 'multilabel' (multi-label classification),
            or 'regression'.
        input_args (Optional[Dict[str, Any]]): Configuration overrides.
            HPO settings: n_trials (int, default 100), n_folds (int, default 5),
            optimize_metric (str), max_epochs (int, default 700), patience
            (int, default 75), num_classes (int), seed (int, default 210995).
            Model settings: fingerprint (str, one of 'morgan', 'maccs', 'rdf',
            'hdad'), embedding (bool), embedding_dir (str), embedding_layer
            (str, one of 'readout', 'penultimate', 'all'), include_3d (bool,
            default False), mean_readout (bool, default True).
            3D settings: rdf (bool), mfd (bool).

    Returns:
        optuna.Study: Completed Optuna study with optimization results.

    Example:
        >>> # Binary classification with 2D MPNN
        >>> study = run_hpo("data.csv", "active", "./hpo_results/", "binary")
        >>>
        >>> # 3D MPNN with mean readout
        >>> config = {
        ...     "include_3d": True,
        ...     "mean_readout": True,
        ...     "rdf": True,
        ...     "mfd": True
        ... }
        >>> study = run_hpo("data.csv", "logP", "./hpo_results/", "regression", config)
        >>>
        >>> # Morgan fingerprint FFN
        >>> config = {"fingerprint": "morgan", "n_trials": 50}
        >>> study = run_hpo("data.csv", "active", "./hpo_results/", "binary", config)
        >>>
        >>> # Embedding-based FFN for regression
        >>> config = {
        ...     "embedding": True,
        ...     "embedding_dir": "./pretrained_mpnn/",
        ...     "embedding_layer": "readout",
        ...     "n_trials": 100
        ... }
        >>> study = run_hpo("data.csv", "logP", "./hpo_results/", "regression", config)
        >>>
        >>> # GauL-HDAD fingerprint
        >>> config = {"fingerprint": "hdad"}
        >>> study = run_hpo("data.csv", "active", "./hpo_results/", "binary", config)
    """
    from chemperium.data.load_test_data import TestInputArguments
    from chemperium.data.load_data import input_checker

    # Initialize with TestInputArguments (doesn't require CLI parsing)
    inp = TestInputArguments()
    inp.training_type = "train"
    inp.test = False
    inp.input_file = input_file
    inp.save_dir = save_dir

    # Set properties
    if isinstance(prop, str):
        prop = prop.split(",")
    inp.property = prop

    # Set task type
    inp.task_type = task_type

    # Set HPO defaults
    inp.hpo = True
    inp.n_trials = 100
    inp.n_folds = 5
    inp.study_name = "chemperium_hpo"
    inp.optimize_metric = None  # Will use default for task type
    inp.n_startup_trials = 10
    inp.n_jobs = 1
    inp.resume_study = False
    inp.num_classes = None
    
    # Model defaults (2D MPNN)
    inp.fingerprint = None
    inp.embedding = False
    inp.embedding_dir = None
    inp.embedding_layer = "readout"
    inp.include_3d = False
    inp.mean_readout = True
    inp.rdf = False
    inp.mfd = False
    inp.simple_features = True

    # Apply custom input args
    if input_args is not None:
        for key, value in input_args.items():
            setattr(inp, key, value)
    
    # If 3D is enabled, update feature settings
    if inp.include_3d:
        inp.simple_features = False
        if not hasattr(inp, 'rdf') or inp.rdf is None:
            inp.rdf = True
        if not hasattr(inp, 'mfd') or inp.mfd is None:
            inp.mfd = True

    # Create save directory
    input_checker(inp.save_dir)

    # Run optimization
    study = run_optimization(inp)

    # Print training command
    print("\n" + "=" * 70)
    print("RECOMMENDED TRAINING COMMAND")
    print("=" * 70)
    print(generate_training_command(study.best_params, inp))

    return study

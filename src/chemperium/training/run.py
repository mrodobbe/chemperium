"""Core training and inference orchestration for Chemperium.

Provides the main training functions including run_training, run_transfer,
ensemble training, early stopping, and model evaluation utilities.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader, Subset
import numpy as np
from typing import Union, List, Tuple, Optional, Dict, Any
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler
import os
import pandas as pd

from chemperium.model.mpnn import MPNN
from chemperium.model.ffn import NeuralNetwork
from chemperium.molecule.batch import create_data_loader
from chemperium.training.evaluate import evaluate_model, evaluate_ensemble
from chemperium.data.load_data import DataLoader as ChemperiumDataLoader
from chemperium.inp import InputArguments
from chemperium.data.load_test_data import TestInputArguments
from chemperium.utils.safe_io import save_model_safe, save_config_json
from chemperium.utils.wandb_logger import init_wandb, log_metrics, finish_wandb

import logging
import json
import math

logger = logging.getLogger('chemperium.training')


def load_hpo_params(hpo_dir: str, inp: Union[InputArguments, TestInputArguments]) -> None:
    """
    Load hyperparameters from HPO results and apply them to inp.

    This function reads the best_params.json from an HPO run and updates
    the input configuration with the optimized hyperparameters.

    Args:
        hpo_dir (str): Directory containing HPO results (best_params.json).
        inp: Configuration to update with optimized hyperparameters.

    Raises:
        FileNotFoundError: If best_params.json is not found in hpo_dir.
        KeyError: If required hyperparameters are missing.

    Example:
        >>> inp = InputArguments()
        >>> inp.hpo_dir = "./hpo_results/"
        >>> load_hpo_params(inp.hpo_dir, inp)
        >>> # inp now has optimized hyperparameters
    """
    # Find the best_params.json file (may have study name prefix)
    hpo_file = None
    for filename in os.listdir(hpo_dir):
        if filename.endswith('_best_params.json') or filename == 'best_params.json':
            hpo_file = os.path.join(hpo_dir, filename)
            break
    
    if hpo_file is None:
        raise FileNotFoundError(f"No best_params.json found in {hpo_dir}")
    
    with open(hpo_file, 'r') as f:
        hpo_results = json.load(f)
    
    params = hpo_results['best_params']
    
    logger.info(f"Loading hyperparameters from {hpo_file}")
    logger.info(f"HPO optimized metric: {hpo_results.get('optimize_metric', 'unknown')}")
    logger.info(f"HPO best value: {hpo_results.get('best_value', 'unknown')}")
    
    print(f"\n{'=' * 70}")
    print("LOADING HYPERPARAMETERS FROM HPO")
    print(f"{'=' * 70}")
    print(f"Source: {hpo_file}")
    print(f"Optimized metric: {hpo_results.get('optimize_metric', 'unknown')}")
    print(f"Best value: {hpo_results.get('best_value', 'unknown'):.5f}" if isinstance(hpo_results.get('best_value'), (int, float)) else f"Best value: {hpo_results.get('best_value', 'unknown')}")
    print("")
    
    # Apply common hyperparameters (for both MPNN and FFN)
    if 'num_layers' in params:
        inp.num_layers = params['num_layers']
        logger.info(f"  num_layers: {inp.num_layers}")
        print(f"  num_layers: {inp.num_layers}")
    
    if 'hidden_size' in params:
        inp.hidden_size = params['hidden_size']
        logger.info(f"  hidden_size: {inp.hidden_size}")
        print(f"  hidden_size: {inp.hidden_size}")
    
    if 'dropout' in params:
        inp.dropout = params['dropout']
        logger.info(f"  dropout: {inp.dropout}")
        print(f"  dropout: {inp.dropout}")
    
    if 'l2' in params:
        inp.l2 = params['l2']
        logger.info(f"  l2: {inp.l2}")
        print(f"  l2: {inp.l2:.2e}")
    
    if 'init_lr' in params:
        inp.init_lr = params['init_lr']
        logger.info(f"  init_lr: {inp.init_lr}")
        print(f"  init_lr: {inp.init_lr:.2e}")
    
    if 'decay' in params:
        inp.decay_rate = params['decay']
        logger.info(f"  decay_rate: {inp.decay_rate}")
        print(f"  decay_rate: {inp.decay_rate}")
    
    if 'batch_size' in params:
        inp.batch_size = params['batch_size']
        logger.info(f"  batch_size: {inp.batch_size}")
        print(f"  batch_size: {inp.batch_size}")
    
    if 'hidden_activation' in params:
        inp.hidden_activation = params['hidden_activation']
        logger.info(f"  hidden_activation: {inp.hidden_activation}")
        print(f"  hidden_activation: {inp.hidden_activation}")
    
    if 'batch_normalization' in params:
        inp.batch_normalization = params['batch_normalization']
        logger.info(f"  batch_normalization: {inp.batch_normalization}")
        print(f"  batch_normalization: {inp.batch_normalization}")
    
    # Apply MPNN-specific hyperparameters (only for non-fingerprint models)
    if inp.fingerprint is None:
        if 'depth' in params:
            inp.depth = params['depth']
            logger.info(f"  depth: {inp.depth}")
            print(f"  depth: {inp.depth}")
        
        if 'hidden_message' in params:
            inp.hidden_message = params['hidden_message']
            logger.info(f"  hidden_message: {inp.hidden_message}")
            print(f"  hidden_message: {inp.hidden_message}")
        
        if 'representation_size' in params:
            inp.representation_size = params['representation_size']
            logger.info(f"  representation_size: {inp.representation_size}")
            print(f"  representation_size: {inp.representation_size}")
        
        if 'message_activation' in params:
            inp.message_activation = params['message_activation']
            logger.info(f"  message_activation: {inp.message_activation}")
            print(f"  message_activation: {inp.message_activation}")
    
    # Monotonic penalty weight
    if 'monotonic_weight' in params:
        inp.monotonic_weight = params['monotonic_weight']
        logger.info(f"  monotonic_weight: {inp.monotonic_weight:.4f}")
        print(f"  monotonic_weight: {inp.monotonic_weight:.4f}")

    # Load optimal thresholds for classification
    optimal_threshold = hpo_results.get('optimal_threshold', None)
    if optimal_threshold is not None:
        inp.optimal_threshold = optimal_threshold
        logger.info(f"  optimal_threshold: {optimal_threshold:.3f}")
        print(f"  optimal_threshold: {optimal_threshold:.3f}")

    optimal_thresholds = hpo_results.get('optimal_thresholds', None)
    if optimal_thresholds is not None:
        inp.optimal_thresholds = optimal_thresholds
        logger.info(f"  optimal_thresholds: {len(optimal_thresholds)} per-label thresholds loaded")
        print(f"  optimal_thresholds: {len(optimal_thresholds)} per-label thresholds loaded")

    # Also store metadata for later reference
    if hasattr(inp, 'hpo_metadata'):
        inp.hpo_metadata = {
            'optimize_metric': hpo_results.get('optimize_metric'),
            'best_value': hpo_results.get('best_value'),
            'n_trials': hpo_results.get('n_trials'),
            'model_type': hpo_results.get('model_type'),
        }
    
    print(f"{'=' * 70}\n")
    logger.info("HPO hyperparameters loaded successfully")


class EarlyStopping:
    """
    Early stopping callback to prevent overfitting.

    Monitors validation loss and stops training when no improvement
    is seen for a specified number of epochs (patience).

    Args:
        patience (int, optional): Epochs to wait before stopping. Defaults to 50.
        min_delta (float, optional): Minimum change to qualify as improvement.
            Defaults to 1e-5.
        mode (str, optional): 'min' for loss, 'max' for metrics. Defaults to 'min'.

    Example:
        >>> early_stop = EarlyStopping(patience=20)
        >>> for epoch in range(max_epochs):
        ...     val_loss = validate()
        ...     if early_stop(val_loss, model):
        ...         break
    """

    def __init__(self, patience: int = 50, min_delta: float = 1e-6, mode: str = 'min'):
        """Initialize the early-stopping monitor.

        Args:
            patience: Epochs to wait without improvement before stopping.
                Defaults to 50.
            min_delta: Minimum change in the monitored value that qualifies
                as an improvement. Defaults to ``1e-6``.
            mode: ``"min"`` to monitor a quantity that should decrease
                (e.g. loss) or ``"max"`` for one that should increase
                (e.g. AUC). Defaults to ``"min"``.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_model_state = None
        
    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        """
        Check if training should stop.

        Args:
            val_loss (float): Current validation loss.
            model (nn.Module): Model to save if best.

        Returns:
            bool: True if training should stop.
        """

        if self.mode == 'min':
            score = -val_loss
        else:
            score = val_loss
            
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model)
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(model)
            self.counter = 0
            
        return self.early_stop
    
    def save_checkpoint(self, model: nn.Module):
        """Save model state if best so far."""

        # Clone the tensors: state_dict() shares storage with the live parameters, so a
        # shallow dict copy would keep changing during training and make load_best_model a no-op.
        self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        
    def load_best_model(self, model: nn.Module):
        """Restore best model state."""

        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)


def get_loss_function(inp: Union[InputArguments, TestInputArguments]) -> nn.Module:
    """
    Get appropriate loss function based on output activation.

    Args:
        inp: Configuration specifying activation and masking.

    Returns:
        nn.Module: PyTorch loss function.
    """

    if inp.activation == "linear":
        if inp.masked:
            return MaskedMSELoss()
        else:
            return nn.MSELoss()
    elif inp.activation == "softmax":
        return nn.CrossEntropyLoss()
    elif inp.activation == "sigmoid":
        if inp.masked:
            return MaskedBCELoss()
        else:
            return nn.BCELoss()
    else:
        return nn.MSELoss()


class ClassWeightedBCELoss(nn.Module):
    """Binary cross-entropy loss with class weighting for imbalanced data.

    Applies higher weight to positive samples to compensate for class imbalance.
    Works with sigmoid-activated outputs (unlike BCEWithLogitsLoss). Missing labels
    (NaN) are left out of the loss.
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
            y_pred: Predicted probabilities (sigmoid output).
            y_true: Ground-truth binary labels (same shape as ``y_pred``).

        Returns:
            Scalar loss tensor.
        """
        mask = ~torch.isnan(y_true)
        if not mask.any():
            return torch.zeros((), device=y_pred.device, dtype=y_pred.dtype, requires_grad=True)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        weights = torch.where(y_true == 1, self.pos_weight, 1.0)
        return F.binary_cross_entropy(y_pred, y_true, weight=weights)


class MaskedBCEWithLogitsLoss(nn.Module):
    """Multilabel binary cross-entropy on logits that leaves missing labels (NaN) out.

    Equal to ``nn.BCEWithLogitsLoss`` (mean over all labels) when no label is missing.
    """

    def __init__(self, pos_weight: Optional[torch.Tensor] = None):
        """Initialize the loss.

        Args:
            pos_weight: Optional weight of the positive class per label, shape ``(n_labels,)``.
        """
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """Compute the mean loss over the labels that are not NaN.

        Args:
            y_pred: Logits, shape ``(batch, n_labels)``.
            y_true: Labels (0, 1 or NaN) with the same shape.

        Returns:
            Scalar loss tensor (zero if every label in the batch is missing).
        """
        mask = ~torch.isnan(y_true)
        if not mask.any():
            return torch.zeros((), device=y_pred.device, dtype=y_pred.dtype, requires_grad=True)
        target = torch.where(mask, y_true, torch.zeros_like(y_true))
        loss = F.binary_cross_entropy_with_logits(y_pred, target, pos_weight=self.pos_weight, reduction="none")
        return loss[mask].mean()


def compute_multilabel_pos_weight(
    targets: np.ndarray,
    max_weight: float = 50.0,
) -> torch.Tensor:
    """Compute per-label pos_weight for multilabel BCE loss.

    Args:
        targets: Binary label matrix of shape (n_samples, n_labels).
            NaN values are excluded from counting.
        max_weight: Maximum allowed weight to prevent extreme gradients.

    Returns:
        Tensor of shape (n_labels,) with pos_weight per label.
    """
    valid = ~np.isnan(targets)
    n_valid = valid.sum(axis=0).astype(float)
    pos_counts = np.nansum(targets, axis=0).astype(float)
    neg_counts = n_valid - pos_counts

    pos_weight = np.where(
        pos_counts > 0,
        neg_counts / pos_counts,
        max_weight,
    )
    pos_weight = np.clip(pos_weight, 1.0, max_weight)
    return torch.tensor(pos_weight, dtype=torch.float32)


def get_loss_function_by_task(task_type: str, masked: bool = False,
                              pos_weight: Union[float, torch.Tensor, None] = None) -> nn.Module:
    """
    Get loss function based on task type.

    Args:
        task_type: One of 'binary', 'multiclass', 'multilabel', 'regression'.
        masked: Whether to use masked loss for handling NaN values.
        pos_weight: Class weight for positive samples. Scalar for binary,
            tensor of shape (n_labels,) for multilabel.

    Returns:
        nn.Module: Appropriate PyTorch loss function.
    """
    if task_type == 'binary':
        if pos_weight is not None:
            return ClassWeightedBCELoss(pos_weight)
        return MaskedBCELoss() if masked else nn.BCELoss()
    elif task_type == 'multiclass':
        return nn.CrossEntropyLoss()
    elif task_type == 'multilabel':
        return MaskedBCEWithLogitsLoss(pos_weight if isinstance(pos_weight, torch.Tensor) else None)
    elif task_type == 'regression':
        return MaskedMSELoss() if masked else nn.MSELoss()
    else:
        raise ValueError(f"Unknown task type: {task_type}")


def binary_pos_weight(y: np.ndarray) -> float:
    """Weight of the positive class for a binary task: negatives / positives, ignoring NaN labels."""
    y = np.asarray(y, dtype=float)
    n_pos = float(np.nansum(y))
    n_neg = float(np.sum(~np.isnan(y))) - n_pos
    return n_neg / max(n_pos, 1.0)


def get_output_activation_by_task(task_type: str) -> str:
    """
    Get output activation based on task type.

    Args:
        task_type: One of 'binary', 'multiclass', 'multilabel', 'regression'.

    Returns:
        str: Activation function name for output layer.
    """
    if task_type == 'binary':
        return 'sigmoid'
    elif task_type in ['multiclass', 'multilabel', 'regression']:
        return 'linear'  # Activation handled in loss function
    else:
        raise ValueError(f"Unknown task type: {task_type}")


def get_output_dimension(task_type: str, y: np.ndarray, num_classes: Optional[int] = None) -> int:
    """
    Determine output dimension based on task type.

    Args:
        task_type: One of 'binary', 'multiclass', 'multilabel', 'regression'.
        y: Target array to infer dimensions from.
        num_classes: Optional explicit number of classes for multiclass.

    Returns:
        int: Output dimension for the neural network.
    """
    if task_type == 'binary':
        return 1
    elif task_type == 'multiclass':
        return num_classes if num_classes else len(np.unique(y))
    elif task_type == 'multilabel':
        return y.shape[1] if len(y.shape) > 1 else 1
    else:  # regression
        return y.shape[1] if len(y.shape) > 1 else 1


class MaskedMSELoss(nn.Module):
    """MSE loss that ignores NaN values in multi-task learning."""

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """Compute MSE over the non-NaN entries of ``y_true``.

        Args:
            y_pred: Predicted values.
            y_true: Ground-truth values; ``NaN`` entries are excluded.

        Returns:
            Scalar loss tensor (zero with ``requires_grad=True`` if the
            entire batch is masked).
        """
        mask = ~torch.isnan(y_true)
        # An all-masked batch would make F.mse_loss return NaN (mean of empty),
        # which then poisons gradients and permanently breaks the model weights.
        if not mask.any():
            return torch.zeros((), device=y_pred.device, dtype=y_pred.dtype, requires_grad=True)
        masked_y_true = y_true[mask]
        masked_y_pred = y_pred[mask]
        return F.mse_loss(masked_y_pred, masked_y_true)


class MaskedBCELoss(nn.Module):
    """Binary cross-entropy loss that ignores NaN values."""

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """Compute BCE over the non-NaN entries of ``y_true``.

        Args:
            y_pred: Predicted probabilities (sigmoid output).
            y_true: Ground-truth binary labels; ``NaN`` entries are
                excluded.

        Returns:
            Scalar loss tensor (zero with ``requires_grad=True`` if the
            entire batch is masked).
        """
        mask = ~torch.isnan(y_true)
        if not mask.any():
            return torch.zeros((), device=y_pred.device, dtype=y_pred.dtype, requires_grad=True)
        masked_y_true = y_true[mask]
        masked_y_pred = y_pred[mask]
        return F.binary_cross_entropy(masked_y_pred, masked_y_true)


def monotonic_penalty(y_pred: torch.Tensor, y_true: torch.Tensor,
                      masked: bool = False) -> torch.Tensor:
    """Penalise non-monotonic predictions across adjacent output columns.

    Only considers adjacent pairs where both targets are observed
    (non-NaN) when ``masked`` is True.

    Args:
        y_pred: Predictions of shape (batch, n_properties).
        y_true: Targets of shape (batch, n_properties).
        masked: Whether labels may contain NaN.

    Returns:
        Scalar penalty (mean of ReLU violations).
    """
    if y_pred.shape[1] < 2:
        return torch.tensor(0.0, device=y_pred.device)

    diff = y_pred[:, :-1] - y_pred[:, 1:]  # positive = violation
    violations = F.relu(diff)

    if masked:
        mask_left = ~torch.isnan(y_true[:, :-1])
        mask_right = ~torch.isnan(y_true[:, 1:])
        pair_mask = mask_left & mask_right
        if pair_mask.sum() == 0:
            return torch.tensor(0.0, device=y_pred.device)
        return violations[pair_mask].mean()

    return violations.mean()


def nan_safe_optimizer_step(loss: torch.Tensor, optimizer: optim.Optimizer,
                            model: nn.Module, clip_value: float = 0.1) -> bool:
    """Run grad clipping + optimizer step, but skip when the loss is non-finite.

    A single NaN/inf loss produces NaN gradients; ``clip_grad_value_`` does not
    remove NaN (``clamp`` propagates it), so calling ``optimizer.step()`` would
    permanently poison the model weights. Returning ``False`` lets the caller
    skip bookkeeping for the diverged batch.
    """
    if not torch.isfinite(loss):
        return False
    torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=clip_value)
    optimizer.step()
    return True


def train_epoch(model: nn.Module, train_loader: DataLoader, optimizer: optim.Optimizer,
                criterion: nn.Module, device: torch.device, is_mpnn: bool = True,
                task_type: str = 'regression',
                mono: bool = False, mono_weight: float = 1.0,
                masked: bool = False, clip_value: float = 0.1) -> Tuple[float, int]:
    """
    Train model for one epoch.

    Args:
        model: Neural network model.
        train_loader: Training data loader.
        optimizer: PyTorch optimizer.
        criterion: Loss function.
        device: Torch device (CPU/GPU).
        is_mpnn (bool): Whether model is MPNN (True) or FFN (False).
        task_type (str): Task type ('regression', 'binary', 'multiclass', 'multilabel').
        clip_value (float): Gradients are clipped to [-clip_value, clip_value].

    Returns:
        Tuple[float, int]: Average loss and batch count.
    """

    model.train()
    total_loss = 0.0
    batch_count = 0
    n_samples = 0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for batch_idx, batch in enumerate(train_loader):
        if is_mpnn and len(batch) > 2:
            # MPNN batch
            atom_features, bond_features, bond_pairs, xyz, bond_neighbors, \
            atom_neighbors, atom_bond_neighbors, mol_features, y = batch

            # Move to device
            try:
                atom_features = atom_features.to(device)
            except RuntimeError:
                device = torch.device('cpu')
                atom_features = atom_features.to(device)

            bond_features = bond_features.to(device)
            bond_pairs = bond_pairs.to(device)
            xyz = xyz.to(device)
            bond_neighbors = bond_neighbors.to(device)
            atom_neighbors = atom_neighbors.to(device)
            atom_bond_neighbors = atom_bond_neighbors.to(device)
            mol_features = mol_features.to(device)
            y = y.to(device)

            # Forward pass
            y_pred = model(atom_features, bond_features, bond_pairs, xyz,
                          bond_neighbors, atom_neighbors, atom_bond_neighbors, mol_features)
        else:
            # FFN batch (fingerprints)
            x, y = batch
            x = x.to(device)
            y = y.to(device)
            y_pred = model(x)

        # Calculate loss - handle multiclass targets specially
        if task_type == 'multiclass':
            y_long = y.long().squeeze()
            loss = criterion(y_pred, y_long)
        else:
            loss = criterion(y_pred, y)

        # Monotonic penalty
        if mono and y_pred.dim() == 2 and y_pred.shape[1] > 1:
            loss = loss + mono_weight * monotonic_penalty(y_pred, y, masked)

        # Add L2 regularization if applicable
        if hasattr(model, 'get_l2_loss'):
            loss = loss + model.get_l2_loss()

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Skip update if loss is non-finite — NaN grads survive clip_grad_value_
        # and would otherwise poison the weights permanently.
        if not nan_safe_optimizer_step(loss, optimizer, model, clip_value=clip_value):
            logger.warning(f"Skipping non-finite loss at batch {batch_idx}")
            continue

        total_loss += loss.item() * len(y)
        n_samples += len(y)
        batch_count += 1

        # Log progress every 10 batches
        if batch_idx % 10 == 0:
            logger.debug(f"Training batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.5f}")

    # Average over samples we actually trained on, not the full dataset.
    # Otherwise a diverged model whose batches are all skipped would report
    # near-zero loss (zero numerator / full denominator) and look healthy.
    if n_samples == 0:
        avg_loss = float('nan')
    else:
        avg_loss = total_loss / n_samples
    return avg_loss, batch_count


def validate_epoch(model: nn.Module, val_loader: DataLoader, criterion: nn.Module,
                   device: torch.device, is_mpnn: bool = True,
                   task_type: str = 'regression',
                   mono: bool = False, mono_weight: float = 1.0,
                   masked: bool = False) -> float:
    """
    Validate model for one epoch.

    Args:
        model: Neural network model.
        val_loader: Validation data loader.
        criterion: Loss function.
        device: Torch device.
        is_mpnn (bool): Whether model is MPNN.
        task_type (str): Task type ('regression', 'binary', 'multiclass', 'multilabel').

    Returns:
        float: Average validation loss.
    """

    model.eval()
    total_loss = 0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with torch.no_grad():
        for batch in val_loader:
            if is_mpnn and len(batch) > 2:
                # MPNN batch
                atom_features, bond_features, bond_pairs, xyz, bond_neighbors, \
                atom_neighbors, atom_bond_neighbors, mol_features, y = batch

                # Move to device
                try:
                    atom_features = atom_features.to(device)
                except RuntimeError:
                    device = torch.device('cpu')
                    atom_features = atom_features.to(device)
                bond_features = bond_features.to(device)
                bond_pairs = bond_pairs.to(device)
                xyz = xyz.to(device)
                bond_neighbors = bond_neighbors.to(device)
                atom_neighbors = atom_neighbors.to(device)
                atom_bond_neighbors = atom_bond_neighbors.to(device)
                mol_features = mol_features.to(device)
                y = y.to(device)

                # Forward pass
                y_pred = model(atom_features, bond_features, bond_pairs, xyz,
                              bond_neighbors, atom_neighbors, atom_bond_neighbors, mol_features)
            else:
                # FFN batch
                x, y = batch
                x = x.to(device)
                y = y.to(device)
                y_pred = model(x)

            # Calculate loss - handle multiclass targets specially
            if task_type == 'multiclass':
                y_long = y.long().squeeze()
                loss = criterion(y_pred, y_long)
            else:
                loss = criterion(y_pred, y)

            if mono and y_pred.dim() == 2 and y_pred.shape[1] > 1:
                loss = loss + mono_weight * monotonic_penalty(y_pred, y, masked)

            total_loss += loss.item() * len(y)

    return total_loss / len(val_loader.dataset)


def run_model(dl: ChemperiumDataLoader, train_indices: np.ndarray, validation_indices: np.ndarray,
              inp: Union[InputArguments, TestInputArguments], 
              model: Optional[nn.Module] = None) -> nn.Module:
    """
    Train a single model with early stopping.

    Args:
        dl: Chemperium data loader with features and targets.
        train_indices: Training set indices.
        validation_indices: Validation set indices.
        inp: Configuration parameters.
        model (Optional[nn.Module]): Pre-trained model for transfer learning.

    Returns:
        nn.Module: Trained model.
    """

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Prepare data

    if inp.fingerprint is None:
        # MPNN data
        if hasattr(dl, 'graphs') and dl.graphs:
            # Use mol graphs if available
            train_graphs = [dl.graphs[i] for i in train_indices]
            val_graphs = [dl.graphs[i] for i in validation_indices]
            train_y = dl.y[train_indices]
            val_y = dl.y[validation_indices]

            train_loader = create_data_loader(train_graphs, train_y, batch_size=inp.batch_size,
                                              shuffle=True)
            val_loader = create_data_loader(val_graphs, val_y, batch_size=inp.batch_size,
                                            shuffle=False)
        else:
            # Use ragged tensor format (compatibility mode)
            # Note: This assumes TensorFlow is still available for data processing
            try:
                import tensorflow as tf
                train_x = tuple(tf.gather(tup, train_indices) for tup in dl.x)
                val_x = tuple(tf.gather(tup, validation_indices) for tup in dl.x)
            except ImportError:
                # If TensorFlow not available, use numpy indexing
                train_x = tuple(tup[train_indices] if hasattr(tup, '__getitem__') else 
                              [tup[i] for i in train_indices] for tup in dl.x)
                val_x = tuple(tup[validation_indices] if hasattr(tup, '__getitem__') else 
                            [tup[i] for i in validation_indices] for tup in dl.x)
            train_y = dl.y[train_indices]
            val_y = dl.y[validation_indices]
            
            train_loader = create_data_loader(mol_graphs=None, y=train_y, 
                                            batch_size=inp.batch_size, shuffle=True,
                                            ragged_tensors=train_x)
            val_loader = create_data_loader(mol_graphs=None, y=val_y,
                                          batch_size=inp.batch_size, shuffle=False,
                                          ragged_tensors=val_x)
        
        is_mpnn = True
    else:
        # Fingerprint data
        train_x = dl.x[train_indices]
        val_x = dl.x[validation_indices]
        train_y = dl.y[train_indices]
        val_y = dl.y[validation_indices]
        
        train_loader = create_data_loader(fingerprints=train_x, y=train_y, 
                                        batch_size=inp.batch_size, shuffle=True)
        val_loader = create_data_loader(fingerprints=val_x, y=val_y,
                                      batch_size=inp.batch_size, shuffle=False)
        
        is_mpnn = False
    
    print(f"\nThere are {len(train_indices)} training data points.")
    print(f"There are {len(validation_indices)} validation data points.\n")

    # Determine task type and output shape
    task_type = getattr(inp, 'task_type', 'regression')
    num_classes = getattr(inp, 'num_classes', None)
    output_shape = get_output_dimension(task_type, train_y, num_classes)
    output_activation = get_output_activation_by_task(task_type)

    early_stopping = EarlyStopping(patience=inp.patience if model is None else inp.transfer_patience,
                                  min_delta=1e-5, mode='min')

    # Create model if not provided
    if model is None:
        if inp.fingerprint is None:
            # Create MPNN model
            # Get dimensions from first sample
            if hasattr(dl, 'graphs') and dl.graphs:
                sample_graph = dl.graphs[0]
                d_atoms = sample_graph.atom_features.shape[1]
                d_bonds = sample_graph.bond_representations.shape[1]
            else:
                # Get from ragged tensor format
                d_atoms = dl.x[0][0].shape[-1] if hasattr(dl.x[0], 'shape') else dl.x[0][0].shape[0]
                d_bonds = dl.x[1][0].shape[-1] if hasattr(dl.x[1], 'shape') else dl.x[1][0].shape[0]

            mpnn_kwargs = dict(
                d_atoms=d_atoms,
                d_bonds=d_bonds,
                d_out=output_shape,
                hidden_message=inp.hidden_message,
                representation_size=inp.representation_size,
                depth=inp.depth,
                hidden_size=inp.hidden_size,
                layers=inp.num_layers,
                include_3d=inp.include_3d,
                mean_readout=inp.mean_readout,
                mfd=inp.mfd,
                activation=output_activation,
                hidden_activation=inp.hidden_activation,
                message_activation=inp.message_activation,
                dropout=inp.dropout,
                batch_normalization=inp.batch_normalization,
                l2_value=inp.l2,
            )

            model = MPNN(**mpnn_kwargs)
        else:
            # Create FFN model
            model = NeuralNetwork(
                input_size=dl.x.shape[1],
                output_size=output_shape,
                hidden_size=inp.hidden_size,
                num_layers=inp.num_layers,
                hidden_activation=inp.hidden_activation,
                activation=output_activation,
                dropout=inp.dropout,
                batch_normalization=inp.batch_normalization,
                l2=inp.l2,
                bias=inp.bias
            )

    try:    
        model = model.to(device)
    except RuntimeError:
        model = model.to('cpu')    

    # Setup optimizer and scheduler
    optimizer = optim.Adam(model.parameters(), lr=inp.init_lr)
    scheduler = ExponentialLR(optimizer, gamma=inp.decay_rate)

    # Setup loss function based on task type (with class weighting for imbalanced data)
    loss_pos_weight: Union[float, torch.Tensor, None] = None
    if task_type == 'binary':
        loss_pos_weight = binary_pos_weight(train_y)
    elif task_type == 'multilabel' and not getattr(inp, 'no_class_weight', False):
        loss_pos_weight = compute_multilabel_pos_weight(train_y).to(device)
    criterion = get_loss_function_by_task(task_type, inp.masked, pos_weight=loss_pos_weight)
    
    # Training loop
    logger.info(
        f"Starting training with {len(train_indices)} training samples and {len(validation_indices)} validation samples"
    )
    logger.info(f"Model type: {'MPNN' if is_mpnn else 'FFN'}")
    logger.info(f"Batch size: {inp.batch_size}, Max epochs: {inp.max_epochs}, Patience: {early_stopping.patience}")

    step_count = 0
    best_val_loss = float('inf')
    mono = getattr(inp, 'monotonic', False)
    mono_weight = getattr(inp, 'monotonic_weight', 1.0)
    masked = getattr(inp, 'masked', False)

    n_train_batches = len(train_loader)
    for epoch in range(inp.max_epochs):
        train_loss, batch_count = train_epoch(model, train_loader, optimizer, criterion, device, is_mpnn, task_type,
                                              mono=mono, mono_weight=mono_weight, masked=masked,
                                              clip_value=getattr(inp, 'clipvalue', 0.1))
        val_loss = validate_epoch(model, val_loader, criterion, device, is_mpnn, task_type,
                                  mono=mono, mono_weight=mono_weight, masked=masked)

        # Update step count and scheduler
        step_count += batch_count
        if step_count >= inp.decay_steps:
            scheduler.step()
            step_count = 0
            logger.debug(f"Learning rate updated to: {scheduler.get_last_lr()[0]:.6f}")

        # Log epoch results
        logger.info(f"Epoch {epoch + 1}/{inp.max_epochs} - Train Loss: {train_loss:.5f}, Val Loss: {val_loss:.5f}")

        # Divergence guards. (a) val_loss NaN/Inf or (b) more than half the
        # training batches were skipped this epoch both indicate the model has
        # collapsed and further updates will only worsen it. Restore the best
        # weights and stop early.
        skipped = n_train_batches - batch_count
        if not math.isfinite(val_loss) or not math.isfinite(train_loss) or skipped > n_train_batches // 2:
            logger.error(
                f"Divergence detected at epoch {epoch + 1}: "
                f"train_loss={train_loss}, val_loss={val_loss}, "
                f"skipped {skipped}/{n_train_batches} batches. "
                f"Restoring best checkpoint and stopping training."
            )
            break

        # Track improvement
        if val_loss < best_val_loss:
            improvement = best_val_loss - val_loss
            best_val_loss = val_loss
            logger.info(f"Validation loss improved by {improvement:.5f}")

        log_metrics({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "lr": scheduler.get_last_lr()[0],
        })

        # Early stopping
        if early_stopping(val_loss, model):
            logger.info(f"Early stopping triggered at epoch {epoch + 1}")
            print(f"Early stopping at epoch {epoch + 1}")
            break

        if epoch % 10 == 0:
            print(f"Epoch {epoch + 1}/{inp.max_epochs} - Train Loss: {train_loss:.5f}, Val Loss: {val_loss:.5f}")
    
    # Load best model
    early_stopping.load_best_model(model)
    
    return model


def ensemble(dl: ChemperiumDataLoader, model_indices: np.ndarray,
             inp: Union[InputArguments, TestInputArguments],
             pretrained_models: Optional[List[nn.Module]] = None) -> List[nn.Module]:
    """
    Train ensemble of models using k-fold cross-validation.

    Args:
        dl: Data loader.
        model_indices: Indices for model training (train + validation).
        inp: Configuration with outer_folds parameter.
        pretrained_models: Pre-trained models for transfer learning.

    Returns:
        List[nn.Module]: List of trained models.
    """

    kf = KFold(n_splits=inp.outer_folds, random_state=None, shuffle=False)
    models = []

    for idx, (train_ids, val_ids) in enumerate(kf.split(model_indices)):
        train_indices = model_indices[train_ids]
        validation_indices = model_indices[val_ids]

        init_wandb(
            inp,
            suffix=f"fold_{idx}",
            job_type="ensemble_fold",
            extra_config={"fold_idx": idx, "n_folds": inp.outer_folds},
        )
        try:
            if pretrained_models is not None:
                model = run_model(dl, train_indices, validation_indices, inp, pretrained_models[idx])
            else:
                model = run_model(dl, train_indices, validation_indices, inp)
        finally:
            finish_wandb(inp)

        if inp.store_models:
            save_model_safe(model, f"{inp.save_dir}/model_{idx}")
        if idx == 0:
            save_config_json(inp, inp.save_dir, model)

        models.append(model)

    if getattr(inp, 'task_type', 'regression') == 'binary' and len(inp.property) == 1:
        # Out-of-fold predictions and threshold. Done after all members are trained: evaluating builds
        # DataLoaders, which draw from the global RNG and would otherwise change how later members train.
        from chemperium.training.oof import ensemble_oof, save_oof
        df_oof = ensemble_oof(models, dl, model_indices, inp)
        save_oof(inp.save_dir, df_oof["y_true"], df_oof["y_prob"], df_oof["fold"], df_oof["smiles"])

    return models


def run_training(
        dl: ChemperiumDataLoader, inp: Union[InputArguments, TestInputArguments],
        return_models: bool = False,
        pretrained_models: Optional[Union[List[nn.Module], nn.Module]] = None
) -> Optional[Union[List[nn.Module], nn.Module]]:

    """
    Main training orchestration function.

    Handles data splitting, model training (single or ensemble), evaluation,
    and saving results.

    Args:
        dl: Data loader with molecular data.
        inp: Complete configuration.
        return_models (bool): Whether to return trained models.
        pretrained_models: Models for transfer learning.

    Returns:
        Trained model(s) if return_models=True, else None.
    """

    # Set random seed
    torch.manual_seed(inp.seed)
    np.random.seed(inp.seed)
    
    # Load hyperparameters from HPO if hpo_dir is specified
    if hasattr(inp, 'hpo_dir') and inp.hpo_dir is not None:
        load_hpo_params(inp.hpo_dir, inp)
    
    # Split dataset
    from chemperium.data.load_data import split_dataset
    train_indices, validation_indices, test_indices, model_indices = split_dataset(
        len(dl.y), seed=inp.seed, split_ratio=inp.ratio
    )
    
    if inp.ensemble:
        models = ensemble(dl, model_indices, inp, pretrained_models=pretrained_models)
        
        # Evaluate on test and validation sets
        if inp.ratio[2] != 0.0:
            df_pred = evaluate_ensemble(models, dl, test_indices, inp)
            df_pred.to_csv(inp.save_dir + "/test_preds.csv")
            
        df_val = evaluate_ensemble(models, dl, validation_indices, inp)
        df_val.to_csv(inp.save_dir + "/validation_preds.csv")
        
        # Handle external test dataset if specified
        if inp.test:
            print(f"Running external test evaluation on {inp.test_file}")
            test_external_dataset(models, dl.scaler, inp)
        
        if return_models:
            return models
    else:
        if isinstance(pretrained_models, list):
            pretrained_model = pretrained_models[0] if pretrained_models else None
        else:
            pretrained_model = pretrained_models

        init_wandb(inp, job_type="train")
        try:
            model = run_model(dl, train_indices, validation_indices, inp, pretrained_model)
        finally:
            finish_wandb(inp)

        if inp.store_models:
            save_model_safe(model, f"{inp.save_dir}/model")
        save_config_json(inp, inp.save_dir, model)

        # Evaluate
        if inp.ratio[2] != 0.0:
            df_pred = evaluate_model(model, dl, test_indices, inp)
            df_pred.to_csv(inp.save_dir + "/test_preds.csv")
            
        df_val = evaluate_model(model, dl, validation_indices, inp)
        df_val.to_csv(inp.save_dir + "/validation_preds.csv")
        
        # Handle external test dataset if specified
        if inp.test:
            test_external_dataset(model, dl.scaler, inp)
        
        if return_models:
            return model
            
    return None


def run_pretraining(dl: ChemperiumDataLoader,
                    inp: Union[InputArguments, TestInputArguments]) -> Union[List[nn.Module], nn.Module]:
    """
    Pre-train models on large dataset for transfer learning.

    Args:
        dl: Data loader with pre-training data.
        inp: Configuration.

    Returns:
        Pre-trained model(s).
    """

    models = run_training(dl, inp, return_models=True, pretrained_models=None)
    return models


def load_init_models(init_dir: str, dl: ChemperiumDataLoader,
                     inp: Union[InputArguments, TestInputArguments]) -> List[nn.Module]:
    """Build the MPNN(s) of a training run from the weights of a pretrained model directory (``--init_dir``).

    Supports distilled students (``distill_config.json``, from ``chemperium-distill``) and chemperium MPNN models
    (``model_config.json`` with an ``architecture``). The pretrained architecture is used and written onto ``inp``,
    so the saved config rebuilds the same network at test time. Every weight except the output layer is copied; the
    output layer and activation are rebuilt for the current task. Ensemble member i starts from
    ``model_{i mod n}.safetensors``. With ``--init_freeze mpnn`` message passing and readout stay frozen. Training
    then runs as fine-tuning of provided models, so early stopping uses ``--transfer_patience``.

    Args:
        init_dir: Directory with the pretrained weights and their config.
        dl: Data loader of the training data; its graphs set the input feature sizes.
        inp: Configuration; its MPNN architecture fields are overwritten with the pretrained ones.

    Returns:
        One initialised model per ensemble member (a single model if not an ensemble).
    """
    import glob
    import re
    from safetensors.torch import load_file

    if inp.fingerprint is not None:
        raise ValueError("--init_dir initialises an MPNN; it cannot be combined with --fingerprint")
    distill_cfg = os.path.join(init_dir, "distill_config.json")
    model_cfg = os.path.join(init_dir, "model_config.json")
    if os.path.exists(distill_cfg):
        with open(distill_cfg) as f:
            a = json.load(f)["architecture"]
        arch = dict(hidden_message=a["hidden_message"], representation_size=a["representation_size"],
                    depth=a["depth"], hidden_size=a["hidden_size"], num_layers=a["num_layers"],
                    hidden_activation=a["hidden_activation"], message_activation=a.get("message_activation", "ReLU"),
                    mean_readout=True, include_3d=False, mfd=False,
                    batch_normalization=a.get("batch_normalization", False))
    elif os.path.exists(model_cfg):
        with open(model_cfg) as f:
            a = json.load(f)["architecture"]
        arch = dict(hidden_message=a["hidden_message"], representation_size=a["representation_size"],
                    depth=a["depth"], hidden_size=a["hidden_size"], num_layers=a["layers"],
                    hidden_activation=a["hidden_activation"], message_activation=a["message_activation"],
                    mean_readout=a["mean_readout"], include_3d=a["include_3d"], mfd=a["mfd"],
                    batch_normalization=a["batch_normalization"])
    else:
        raise FileNotFoundError(f"No distill_config.json or model_config.json in {init_dir}")
    weights = sorted(glob.glob(os.path.join(init_dir, "model_*.safetensors")),
                     key=lambda p: int(re.search(r"model_(\d+)\.safetensors$", p).group(1)))
    if not weights:
        weights = [os.path.join(init_dir, "model.safetensors")]
    for key, value in arch.items():
        setattr(inp, key, value)

    task_type = getattr(inp, 'task_type', 'regression')
    sample_graph = dl.graphs[0]
    freeze = getattr(inp, "init_freeze", "none") == "mpnn"
    models = []
    for i in range(inp.outer_folds if inp.ensemble else 1):
        model = MPNN(
            d_atoms=sample_graph.atom_features.shape[1],
            d_bonds=sample_graph.bond_representations.shape[1],
            d_out=get_output_dimension(task_type, dl.y, getattr(inp, 'num_classes', None)),
            hidden_message=inp.hidden_message,
            representation_size=inp.representation_size,
            depth=inp.depth,
            hidden_size=inp.hidden_size,
            layers=inp.num_layers,
            include_3d=inp.include_3d,
            mean_readout=inp.mean_readout,
            mfd=inp.mfd,
            activation=get_output_activation_by_task(task_type),
            hidden_activation=inp.hidden_activation,
            message_activation=inp.message_activation,
            dropout=inp.dropout,
            batch_normalization=inp.batch_normalization,
            l2_value=inp.l2,
        )
        pretrained = load_file(weights[i % len(weights)])
        own = model.state_dict()
        copied = {k: v for k, v in pretrained.items()
                  if k in own and own[k].shape == v.shape and not k.startswith("output_layer")}
        not_copied = [k for k in own if k not in copied and not k.startswith("output_layer")]
        if not_copied:
            raise ValueError(f"Pretrained weights in {init_dir} do not match the network: {not_copied[:5]}")
        model.load_state_dict(copied, strict=False)
        if freeze:
            for param in list(model.message_passing.parameters()) + list(model.readout.parameters()):
                param.requires_grad = False
        models.append(model)
    logger.info(f"Initialised {len(models)} model(s) from {init_dir} ({len(weights)} weight file(s); "
                f"{'message passing and readout frozen' if freeze else 'all weights trainable'})")
    return models


def run_transfer(dl_large: ChemperiumDataLoader,
                 inp: Union[InputArguments, TestInputArguments]) -> None:
    """
    Perform transfer learning workflow.

    Pre-trains on large dataset, freezes layers, then fine-tunes on
    transfer dataset.

    Args:
        dl_large: Data loader with pre-training data.
        inp: Configuration with transfer settings.
    """

    # Pre-train on large dataset
    models = run_pretraining(dl_large, inp)
    
    # Clean up memory
    del dl_large
    import gc
    gc.collect()
    
    # Freeze layers for transfer learning
    if inp.locked_transfer and inp.fingerprint is None:
        if inp.ensemble:
            for model in models:
                # Freeze message passing layers (first 9 layers in original)
                # In PyTorch MPNN: message_passing and readout layers
                for param in model.message_passing.parameters():
                    param.requires_grad = False
                for param in model.readout.parameters():
                    param.requires_grad = False
        elif isinstance(models, nn.Module):
            # Single model
            for param in models.message_passing.parameters():
                param.requires_grad = False
            for param in models.readout.parameters():
                param.requires_grad = False
        else:
            raise TypeError("Incorrect model type.")
    
    elif inp.fingerprint is not None:
        # For fingerprint models, freeze all but last 2 layers
        if inp.ensemble:
            for model in models:
                # Freeze all layers except output layer
                for name, param in model.named_parameters():
                    if 'output_layer' not in name:
                        param.requires_grad = False
        elif isinstance(models, nn.Module):
            for name, param in models.named_parameters():
                if 'output_layer' not in name:
                    param.requires_grad = False
        else:
            raise TypeError("Incorrect model type.")
    
    # Load transfer dataset
    print("Start loading the transfer file...")
    inp.input_file = inp.transfer_file
    inp.property = inp.transfer_property
    inp.gmm_file = inp.save_dir + "/gmm_dictionary.json"
    
    dl_small = ChemperiumDataLoader(input_pars=inp, transfer=True)
    
    # Fine-tune on small dataset
    if inp.test:
        fine_tuned_models = run_training(dl_small, inp, return_models=True, pretrained_models=models)
        test_external_dataset(fine_tuned_models, dl_small.scaler, inp)
    else:
        run_training(dl_small, inp, return_models=False, pretrained_models=models)


def _get_smiles_column(df: pd.DataFrame) -> str:
    """Get SMILES column name with priority: isosmiles > smiles > SMILES."""
    for col in ['isosmiles', 'smiles', 'SMILES']:
        if col in df.columns:
            return col
    raise ValueError("No SMILES column found. Expected 'isosmiles', 'smiles', or 'SMILES'.")


def _train_embedding_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: dict,
    inp: Union[InputArguments, TestInputArguments],
    device: torch.device,
    task_type: str = 'binary',
    num_classes: Optional[int] = None
) -> nn.Module:
    """Train a single embedding-based FFNN model.

    Args:
        X_train: Training embeddings
        y_train: Training targets
        X_val: Validation embeddings
        y_val: Validation targets
        params: Hyperparameters from HPO
        inp: Input configuration
        device: torch device
        task_type: 'binary', 'multiclass', 'multilabel', or 'regression'
        num_classes: Number of classes for multiclass classification

    Returns:
        Trained model
    """
    from torch.utils.data import TensorDataset
    from torch.utils.data import DataLoader as TorchDataLoader

    # Set activation, loss, and output size based on task type
    activation = get_output_activation_by_task(task_type)
    loss_pos_weight: Union[float, torch.Tensor, None] = None
    if task_type == 'binary':
        n_pos = float(y_train.sum())
        n_neg = float(len(y_train) - n_pos)
        loss_pos_weight = n_neg / max(n_pos, 1.0)
    elif task_type == 'multilabel' and not getattr(inp, 'no_class_weight', False):
        loss_pos_weight = compute_multilabel_pos_weight(y_train).to(device)
    masked = bool(getattr(inp, 'masked', False))
    if task_type == 'regression' and not masked and np.isnan(y_train).any():
        logger.warning(
            "Regression targets contain NaN but --masked is off; auto-enabling "
            "masked MSE so training does not skip every batch with a NaN cell."
        )
        masked = True
    criterion = get_loss_function_by_task(task_type, masked=masked, pos_weight=loss_pos_weight)
    output_size = get_output_dimension(task_type, y_train, num_classes)
    mono = bool(getattr(inp, 'monotonic', False))
    mono_weight = float(getattr(inp, 'monotonic_weight', 1.0))

    model = NeuralNetwork(
        input_size=X_train.shape[1],
        output_size=output_size,
        hidden_size=params['hidden_size'],
        num_layers=params['num_layers'],
        hidden_activation=params['hidden_activation'],
        activation=activation,
        dropout=params['dropout'],
        batch_normalization=params['batch_normalization'],
        l2=params['l2']
    ).to(device)

    batch_size = params.get('batch_size', inp.batch_size)

    # Handle target tensor creation based on task type
    if task_type == 'multiclass':
        y_train_tensor = torch.LongTensor(y_train.flatten().astype(int))
        y_val_tensor = torch.LongTensor(y_val.flatten().astype(int))
    elif task_type == 'multilabel':
        y_train_tensor = torch.FloatTensor(y_train)
        y_val_tensor = torch.FloatTensor(y_val)
    else:  # binary, regression
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1) if len(y_train.shape) == 1 else torch.FloatTensor(y_train)
        y_val_tensor = torch.FloatTensor(y_val).unsqueeze(1) if len(y_val.shape) == 1 else torch.FloatTensor(y_val)

    train_loader = TorchDataLoader(
        TensorDataset(torch.FloatTensor(X_train), y_train_tensor),
        batch_size=batch_size, shuffle=True
    )
    val_loader = TorchDataLoader(
        TensorDataset(torch.FloatTensor(X_val), y_val_tensor),
        batch_size=batch_size, shuffle=False
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=params['init_lr'])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=params['decay'])
    early_stopping = EarlyStopping(patience=inp.patience)

    best_val_loss = float('inf')
    best_state = None

    for epoch in range(inp.max_epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            if mono and y_pred.dim() == 2 and y_pred.shape[1] > 1:
                loss = loss + mono_weight * monotonic_penalty(y_pred, y_batch, masked)
            if model.l2_weight > 0:
                loss = loss + model.get_l2_loss()
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), inp.clipvalue)
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                val_loss += criterion(model(X_batch), y_batch).item() * len(y_batch)
        val_loss /= len(y_val)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        scheduler.step()

        if early_stopping(val_loss, model):
            break

    if best_state:
        model.load_state_dict(best_state)

    return model


def run_embedding_training(inp: Union[InputArguments, TestInputArguments]) -> None:
    """
    Train FFNN using pre-computed MPNN embeddings.
    
    Supports both single model and ensemble training via --ensemble --fold N.
    
    Args:
        inp: Configuration with embedding_dir, hpo_dir, and standard settings.
    """
    import json
    from sklearn.model_selection import KFold
    from torch.utils.data import TensorDataset
    from torch.utils.data import DataLoader as TorchDataLoader
    from chemperium.training.represent import Representation
    from chemperium.utils.safe_io import save_model_safe
    
    logger.info("Starting embedding-based training")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(inp.seed)
    np.random.seed(inp.seed)
    
    # Load hyperparameters and optimal threshold from HPO
    # Find the best_params.json file (may have study name prefix)
    hpo_file = None
    for filename in os.listdir(inp.hpo_dir):
        if filename.endswith('_best_params.json') or filename == 'best_params.json':
            hpo_file = os.path.join(inp.hpo_dir, filename)
            break
    
    if hpo_file is None:
        raise FileNotFoundError(f"No best_params.json found in {inp.hpo_dir}")
    
    with open(hpo_file, 'r') as f:
        hpo_results = json.load(f)
    params = hpo_results['best_params']
    params['batch_normalization'] = False
    optimal_threshold = hpo_results.get('optimal_threshold', 0.5)
    optimal_thresholds = hpo_results.get('optimal_thresholds', None)
    task_type = hpo_results.get('task_type', getattr(inp, 'task_type', 'binary'))
    num_classes = hpo_results.get('num_classes', getattr(inp, 'num_classes', None))
    logger.info(f"Loaded hyperparameters from {hpo_file}")
    logger.info(f"Task type: {task_type}")
    if task_type == 'binary':
        logger.info(f"Optimal threshold from HPO: {optimal_threshold:.3f}")
    if task_type == 'multilabel' and optimal_thresholds is not None:
        inp.optimal_thresholds = optimal_thresholds
        logger.info(f"Loaded {len(optimal_thresholds)} per-label thresholds from HPO")
    if task_type == 'multiclass' and num_classes:
        logger.info(f"Number of classes: {num_classes}")

    # Initialize representation extractor
    embedding_layer = getattr(inp, 'embedding_layer', 'readout')
    rep = Representation(data_location=inp.embedding_dir, layer=embedding_layer)
    logger.info(f"Using embeddings from layer '{embedding_layer}'")

    # Load and embed training data
    logger.info(f"Loading training data from {inp.input_file}")
    df_train = pd.read_csv(inp.input_file)
    smiles_col = _get_smiles_column(df_train)
    logger.info(f"Using SMILES column: {smiles_col}")
    train_smiles = df_train[smiles_col].tolist()
    if task_type in ('binary', 'multiclass'):
        y_full = df_train[inp.property[0]].values.astype(np.float32)
    else:
        y_full = df_train[list(inp.property)].values.astype(np.float32)

    logger.info("Extracting training embeddings...")
    correct_smiles, X_full = rep.predict(train_smiles)
    
    # Create dataframe with embeddings and their indices for proper alignment
    df_embeddings = pd.DataFrame({
        smiles_col: list(correct_smiles),
        '_embed_idx': range(len(correct_smiles))
    })
    
    # Merge to filter and align data - keep only molecules with successful embeddings
    df_train = df_train.merge(df_embeddings, on=smiles_col, how='inner')
    
    # Filter X_full to match merged data using the embedding indices
    embed_indices = df_train['_embed_idx'].values
    X_full = X_full[embed_indices]
    df_train = df_train.drop('_embed_idx', axis=1)
    
    # Now extract aligned data
    train_smiles = df_train[smiles_col].tolist()
    if task_type in ('binary', 'multiclass'):
        y_full = df_train[inp.property[0]].values.astype(np.float32)
    else:
        y_full = df_train[list(inp.property)].values.astype(np.float32)

    logger.info(f"Training set: {len(y_full)} samples, embedding dim: {X_full.shape[1]}")
    assert len(X_full) == len(y_full), f"Mismatch: {len(X_full)} embeddings vs {len(y_full)} labels"
    
    # Train model(s)
    models = []
    
    if inp.ensemble:
        # Ensemble training with k-fold bootstrapping
        n_folds = inp.outer_folds
        logger.info(f"Training {n_folds}-fold ensemble")
        
        # Shuffle: input CSVs are often sorted (e.g. by size), and contiguous
        # folds would leave each member blind to one region of chemical space.
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=inp.seed)

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_full)):
            logger.info(f"\nTraining fold {fold_idx + 1}/{n_folds}")
            logger.info(f"  Train: {len(train_idx)}, Val: {len(val_idx)}")
            
            X_train, X_val = X_full[train_idx], X_full[val_idx]
            y_train, y_val = y_full[train_idx], y_full[val_idx]
            
            model = _train_embedding_model(X_train, y_train, X_val, y_val, params, inp, device, task_type, num_classes)
            models.append(model)

            if inp.store_models:
                save_model_safe(model, f"{inp.save_dir}/model_{fold_idx}")
                if fold_idx == 0:
                    config = {
                        'model_type': 'EmbeddingFFN',
                        'task_type': task_type,
                        'num_classes': num_classes,
                        'hyperparameters': params,
                        'optimal_threshold': optimal_threshold if task_type == 'binary' else None,
                        'optimal_thresholds': optimal_thresholds,
                        'embedding_layer': embedding_layer,
                        'embedding_dir': inp.embedding_dir,
                        'input_size': X_full.shape[1],
                        'ensemble': True,
                        'n_folds': n_folds,
                        'kfold_shuffle_seed': inp.seed,
                        'input_args': {
                            'property': inp.property,
                        }
                    }
                    with open(f"{inp.save_dir}/model_config.json", 'w') as f:
                        json.dump(config, f, indent=2)
        
        logger.info(f"\nEnsemble training complete: {len(models)} models")
    
    else:
        # Single model training with train/val split
        from sklearn.model_selection import train_test_split
        
        val_ratio = inp.ratio[1] / (inp.ratio[0] + inp.ratio[1]) if inp.ratio[1] > 0 else 0.1
        
        # Stratify for classification tasks (binary and multiclass)
        if task_type in ['binary', 'multiclass']:
            X_train, X_val, y_train, y_val = train_test_split(
                X_full, y_full,
                test_size=val_ratio,
                random_state=inp.seed,
                stratify=y_full
            )
        else:
            X_train, X_val, y_train, y_val = train_test_split(
                X_full, y_full,
                test_size=val_ratio,
                random_state=inp.seed
            )
        logger.info(f"Train/Val split: {len(y_train)}/{len(y_val)}")

        model = _train_embedding_model(X_train, y_train, X_val, y_val, params, inp, device, task_type, num_classes)
        models.append(model)

        if inp.store_models:
            save_model_safe(model, f"{inp.save_dir}/model")
            config = {
                'model_type': 'EmbeddingFFN',
                'task_type': task_type,
                'num_classes': num_classes,
                'hyperparameters': params,
                'optimal_threshold': optimal_threshold if task_type == 'binary' else None,
                'optimal_thresholds': optimal_thresholds,
                'embedding_layer': embedding_layer,
                'embedding_dir': inp.embedding_dir,
                'input_size': X_full.shape[1],
                'ensemble': False,
                'input_args': {
                    'property': inp.property,
                }
            }
            with open(f"{inp.save_dir}/model_config.json", 'w') as f:
                json.dump(config, f, indent=2)
    
    # External test set predictions (no metrics - test file may not have labels)
    if inp.test and inp.test_file:
        logger.info(f"\nLoading external test data from {inp.test_file}")
        df_test = pd.read_csv(inp.test_file)
        smiles_col = _get_smiles_column(df_test)
        test_smiles_list = df_test[smiles_col].tolist()
        
        logger.info("Extracting test embeddings...")
        test_smiles, X_test = rep.predict(test_smiles_list)
        logger.info(f"Test set: {len(test_smiles)} samples")

        # Get predictions from all models
        all_preds = []
        for model in models:
            model.eval()
            test_loader = TorchDataLoader(
                TensorDataset(torch.FloatTensor(X_test), torch.zeros(len(X_test), 1)),
                batch_size=64, shuffle=False
            )
            
            preds = []
            with torch.no_grad():
                for X_batch, _ in test_loader:
                    preds.append(model(X_batch.to(device)).cpu().numpy())
            preds_concat = np.concatenate(preds)
            if task_type in ('multilabel', 'multiclass'):
                all_preds.append(preds_concat)  # keep 2D: (n_samples, n_labels)
            else:
                all_preds.append(preds_concat.flatten())

        # Average predictions across ensemble
        test_preds = np.mean(all_preds, axis=0)
        test_unc = np.std(all_preds, axis=0)

        # Save predictions - format depends on task type
        if task_type == 'multilabel':
            prop_names = inp.property
            thresholds = optimal_thresholds if optimal_thresholds else [0.5] * len(prop_names)
            df_pred = pd.DataFrame({'smiles': list(test_smiles)})
            for i, prop in enumerate(prop_names):
                df_pred[f'{prop}_pred_proba'] = test_preds[:, i]
                df_pred[f'{prop}_pred'] = (test_preds[:, i] >= thresholds[i]).astype(int)
                df_pred[f'{prop}_uncertainty'] = test_unc[:, i]
        elif task_type == 'multiclass':
            df_pred = pd.DataFrame({'smiles': list(test_smiles)})
            for i in range(test_preds.shape[1]):
                df_pred[f'class_{i}_proba'] = test_preds[:, i]
            df_pred['y_pred'] = np.argmax(test_preds, axis=1)
        elif task_type == 'regression':
            df_pred = pd.DataFrame({
                'smiles': list(test_smiles),
                'y_pred': test_preds,
                'y_uncertainty': test_unc,
            })
        else:  # binary
            df_pred = pd.DataFrame({
                'smiles': list(test_smiles),
                'y_pred_proba': test_preds,
                'y_pred': (test_preds >= optimal_threshold).astype(int),
                'y_uncertainty': test_unc,
            })
        
        output_file = f"{inp.save_dir}/external_test_{'ensemble_' if inp.ensemble else ''}predictions.csv"
        df_pred.to_csv(output_file, index=False)
        logger.info(f"Predictions saved to {output_file}")

def test_external_dataset(models: Union[nn.Module, List[nn.Module]],
                          scaler: Optional[Any],
                          inp: Union[InputArguments, TestInputArguments],
                          dl: Optional[ChemperiumDataLoader] = None,
                          return_results: bool = False) -> Optional[pd.DataFrame]:
    """
    Test models on external dataset.

    Args:
        models: Single model or ensemble.
        scaler: Output scaler for inverse transformation.
        inp: Configuration.
        dl: Pre-loaded test data loader.
        return_results: Whether to return DataFrame instead of saving.

    Returns:
        pd.DataFrame if return_results=True, else None.
    """

    logger.info(f"Starting external dataset testing")
    # Import at function level to avoid circular imports
    from chemperium.training.evaluate import external_model_test, external_ensemble_test
    
    # Load test data if not provided
    inp.gmm_file = inp.save_dir + "/gmm_dictionary.json"
    if dl is None:
        logger.info(f"Loading test file: {inp.test_file}")
        print("Start loading the test file...")
        inp.input_file = inp.test_file
        dl_test = ChemperiumDataLoader(input_pars=inp, transfer=False, test=True)
        dl_test.scaler = scaler
    else:
        dl_test = dl
        
    # Make predictions
    if inp.ensemble:
        if not isinstance(models, list):
            models = [models]
        df_pred = external_ensemble_test(models, dl_test, inp)
        logger.info(f"External testing completed - {len(df_pred)} predictions made")
        if not return_results:
            df_pred.to_csv(inp.save_dir + "/external_test_ensemble_preds.csv")
            return None
        else:
            return df_pred
    else:
        if isinstance(models, list):
            model = models[0]
        else:
            model = models
        df_pred = external_model_test(model, dl_test, inp)
        logger.info(f"External testing completed - {len(df_pred)} predictions made")
        if not return_results:
            df_pred.to_csv(inp.save_dir + "/external_test_preds.csv")
            return None
        else:
            return df_pred


def run_fusion_training(inp: Union[InputArguments, TestInputArguments]) -> None:
    """Train a fusion model using pre-computed MPNN and text embeddings.

    Loads MPNN embeddings via Representation and text embeddings from a .npy file,
    aligns them by SMILES, and trains a fusion classifier.

    Args:
        inp: Configuration with embedding_dir, text_embedding_file, hpo_dir,
            fusion_type, and standard settings.
    """
    from sklearn.model_selection import KFold, train_test_split
    from torch.utils.data import TensorDataset
    from torch.utils.data import DataLoader as TorchDataLoader
    from chemperium.training.represent import Representation
    from chemperium.utils.safe_io import save_model_safe
    from chemperium.model.fusion import ConcatFusionModel, CrossAttentionFusionModel

    logger.info("Starting fusion training")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(inp.seed)
    np.random.seed(inp.seed)

    # Load HPO results
    hpo_file = None
    for filename in os.listdir(inp.hpo_dir):
        if filename.endswith('_best_params.json') or filename == 'best_params.json':
            hpo_file = os.path.join(inp.hpo_dir, filename)
            break

    if hpo_file is None:
        raise FileNotFoundError(f"No best_params.json found in {inp.hpo_dir}")

    with open(hpo_file, 'r') as f:
        hpo_results = json.load(f)
    params = hpo_results['best_params']
    params['batch_normalization'] = False
    optimal_threshold = hpo_results.get('optimal_threshold', 0.5)
    optimal_thresholds = hpo_results.get('optimal_thresholds', None)
    task_type = hpo_results.get('task_type', getattr(inp, 'task_type', 'binary'))
    num_classes = hpo_results.get('num_classes', getattr(inp, 'num_classes', None))
    logger.info(f"Loaded hyperparameters from {hpo_file}")
    logger.info(f"Task type: {task_type}, Fusion type: {inp.fusion_type}")
    if task_type == 'binary':
        logger.info(f"Optimal threshold from HPO: {optimal_threshold:.3f}")
    if task_type == 'multilabel' and optimal_thresholds is not None:
        inp.optimal_thresholds = optimal_thresholds
        logger.info(f"Loaded {len(optimal_thresholds)} per-label thresholds from HPO")

    # Extract MPNN embeddings
    embedding_layer = getattr(inp, 'embedding_layer', 'readout')
    rep = Representation(data_location=inp.embedding_dir, layer=embedding_layer)
    logger.info(f"Using MPNN embeddings from layer '{embedding_layer}'")

    df_train = pd.read_csv(inp.input_file)
    smiles_col = _get_smiles_column(df_train)
    train_smiles = df_train[smiles_col].tolist()
    if task_type in ('binary', 'multiclass'):
        y_full = df_train[inp.property[0]].values.astype(np.float32)
    else:
        y_full = df_train[list(inp.property)].values.astype(np.float32)

    logger.info("Extracting MPNN embeddings...")
    correct_smiles, X_mpnn = rep.predict(train_smiles)

    # Align MPNN embeddings with training data
    df_embeddings = pd.DataFrame({
        smiles_col: list(correct_smiles),
        '_embed_idx': range(len(correct_smiles))
    })
    df_train = df_train.merge(df_embeddings, on=smiles_col, how='inner')
    embed_indices = df_train['_embed_idx'].values
    X_mpnn = X_mpnn[embed_indices]
    df_train = df_train.drop('_embed_idx', axis=1)
    train_smiles = df_train[smiles_col].tolist()
    if task_type in ('binary', 'multiclass'):
        y_full = df_train[inp.property[0]].values.astype(np.float32)
    else:
        y_full = df_train[list(inp.property)].values.astype(np.float32)

    # Load or compute text embeddings
    distill_model_dir = getattr(inp, 'distill_model_dir', None)
    text_file = getattr(inp, 'text_embedding_file', None)

    if distill_model_dir is not None:
        # Predict text embeddings from distilled MPNN (no LLM needed)
        from chemperium.training.distill_predict import DistilledPredictor
        logger.info(f"Predicting text embeddings from distilled model: {distill_model_dir}")
        distiller = DistilledPredictor(distill_model_dir)
        X_text = distiller.predict(train_smiles, batch_size=inp.batch_size)
        logger.info(f"Distilled text embeddings: {X_text.shape}")
    elif text_file is not None and os.path.exists(text_file):
        logger.info(f"Loading text embeddings from {text_file}")
        text_data = np.load(text_file, allow_pickle=True)

        if text_file.endswith('.npz'):
            X_text = text_data['X'].astype(np.float32)
            text_smiles = text_data['smiles'].tolist()
        else:
            X_text = text_data.astype(np.float32)
            text_smiles = None

        # Align text embeddings with MPNN embeddings by SMILES
        if text_smiles is not None:
            text_smi_to_idx = {s: i for i, s in enumerate(text_smiles)}
            aligned_indices = []
            keep_mask = []
            for i, smi in enumerate(train_smiles):
                if smi in text_smi_to_idx:
                    aligned_indices.append(text_smi_to_idx[smi])
                    keep_mask.append(i)

            X_text = X_text[aligned_indices]
            X_mpnn = X_mpnn[keep_mask]
            y_full = y_full[keep_mask]
            logger.info(f"Aligned {len(keep_mask)} molecules (intersection of MPNN and text)")
        else:
            assert len(X_text) == len(X_mpnn), (
                f"Text embeddings ({len(X_text)}) must match MPNN embeddings ({len(X_mpnn)}) "
                f"when no SMILES mapping is provided"
            )
    else:
        # Encode text descriptions on-the-fly from CSV
        description_col = getattr(inp, 'description_column', 'llm_description')
        text_encoder_model = getattr(inp, 'text_encoder_model', 'all-MiniLM-L6-v2')

        if description_col not in df_train.columns:
            raise ValueError(
                f"Column '{description_col}' not found in {inp.input_file}. "
                f"Provide --text_embedding_file or ensure the CSV has a "
                f"'{description_col}' column."
            )

        logger.info(f"Encoding text descriptions on-the-fly with {text_encoder_model}")
        from sentence_transformers import SentenceTransformer
        st_model = SentenceTransformer(text_encoder_model)

        descriptions = df_train[description_col].tolist()

        # Drop rows with missing descriptions
        valid = [j for j, d in enumerate(descriptions)
                 if isinstance(d, str) and len(d.strip()) > 0]
        if len(valid) < len(descriptions):
            n_dropped = len(descriptions) - len(valid)
            logger.warning(f"Dropping {n_dropped} rows with missing descriptions")
            descriptions = [descriptions[j] for j in valid]
            X_mpnn = X_mpnn[valid]
            y_full = y_full[valid]
            train_smiles = [train_smiles[j] for j in valid]

        X_text = st_model.encode(
            descriptions,
            batch_size=256,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        logger.info(f"Encoded {len(X_text)} descriptions -> dim {X_text.shape[1]}")

    # Ablation: shuffle text embeddings
    if inp.shuffle_text:
        logger.info("ABLATION: Shuffling text embeddings randomly")
        rng = np.random.RandomState(inp.seed)
        perm = rng.permutation(len(X_text))
        X_text = X_text[perm]

    logger.info(f"MPNN dim: {X_mpnn.shape[1]}, Text dim: {X_text.shape[1]}, Samples: {len(y_full)}")

    # Target scaling for regression (mirrors DataLoader.get_outputs in the
    # standard path). MinMaxScaler since sklearn>=0.23 ignores NaN
    # when fitting and leaves NaN values intact when transforming, so this is
    # safe for sparse multi-target data.
    target_scaler = None
    if task_type == 'regression' and getattr(inp, 'scaler', True):
        from sklearn.preprocessing import MinMaxScaler
        from chemperium.utils.safe_io import save_scaler_json
        y_fit = y_full if y_full.ndim == 2 else y_full.reshape(-1, 1)
        target_scaler = MinMaxScaler(copy=False)
        target_scaler.fit(y_fit)
        y_full = target_scaler.transform(y_fit.copy()).astype(np.float32)
        if y_full.shape[1] == 1 and np.ndim(y_full) == 2:
            pass  # keep 2D for consistency with multi-target
        logger.info(
            f"Fitted MinMaxScaler on regression targets "
            f"(shape={y_full.shape}, "
            f"min={np.nanmin(target_scaler.data_min_):.4g}, "
            f"max={np.nanmax(target_scaler.data_max_):.4g})"
        )
        if inp.store_models and inp.save_dir:
            os.makedirs(inp.save_dir, exist_ok=True)
            save_scaler_json(target_scaler, f"{inp.save_dir}/scaler.json")
            logger.info(f"Saved target scaler to {inp.save_dir}/scaler.json")

    # Train model(s)
    models = []

    if inp.ensemble:
        n_folds = inp.outer_folds
        logger.info(f"Training {n_folds}-fold ensemble")

        kf = KFold(n_splits=n_folds, shuffle=False, random_state=None)

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_mpnn)):
            logger.info(f"\nTraining fold {fold_idx + 1}/{n_folds}")
            logger.info(f"  Train: {len(train_idx)}, Val: {len(val_idx)}")

            init_wandb(
                inp,
                suffix=f"fold_{fold_idx}",
                job_type="fusion_fold",
                extra_config={"fold_idx": fold_idx, "n_folds": n_folds, "fusion_type": inp.fusion_type},
            )
            try:
                model = _train_fusion_model(
                    X_mpnn[train_idx], X_text[train_idx], y_full[train_idx],
                    X_mpnn[val_idx], X_text[val_idx], y_full[val_idx],
                    params, inp, device, task_type, num_classes
                )
            finally:
                finish_wandb(inp)
            models.append(model)

            if inp.store_models:
                save_model_safe(model, f"{inp.save_dir}/model_{fold_idx}")
                if fold_idx == 0:
                    config = {
                        'model_type': f'Fusion_{inp.fusion_type}',
                        'task_type': task_type,
                        'num_classes': num_classes,
                        'hyperparameters': params,
                        'optimal_threshold': optimal_threshold if task_type == 'binary' else None,
                        'optimal_thresholds': optimal_thresholds,
                        'embedding_layer': embedding_layer,
                        'embedding_dir': inp.embedding_dir,
                        'mpnn_dim': int(X_mpnn.shape[1]),
                        'text_dim': int(X_text.shape[1]),
                        'output_size': int(y_full.shape[1]) if y_full.ndim == 2 else 1,
                        'property_names': list(inp.property) if hasattr(inp.property, '__iter__')
                                           and not isinstance(inp.property, str) else [inp.property],
                        'fusion_type': inp.fusion_type,
                        'ensemble': True,
                        'n_folds': n_folds,
                        'use_logits': task_type == 'binary',
                        'scaled_targets': target_scaler is not None,
                    }
                    with open(f"{inp.save_dir}/model_config.json", 'w') as f:
                        json.dump(config, f, indent=2)

        if task_type == 'binary' and y_full.ndim == 1:
            # Out-of-fold predictions and threshold, after all members are trained (see run.ensemble).
            # Binary fusion members output logits.
            from chemperium.training.oof import save_oof
            oof_fold, oof_rows, oof_prob = [], [], []
            for fold_idx, (_, val_idx) in enumerate(kf.split(X_mpnn)):
                member = models[fold_idx]
                member.eval()
                with torch.no_grad():
                    logits = member(torch.tensor(X_mpnn[val_idx], dtype=torch.float32, device=device),
                                    torch.tensor(X_text[val_idx], dtype=torch.float32, device=device))
                oof_prob.append(torch.sigmoid(logits).cpu().numpy().reshape(-1))
                oof_rows.append(val_idx)
                oof_fold.append(np.full(len(val_idx), fold_idx))
            rows = np.concatenate(oof_rows)
            oof_smiles = [train_smiles[i] for i in rows] if len(train_smiles) == len(y_full) else None
            save_oof(inp.save_dir, y_full[rows], np.concatenate(oof_prob), np.concatenate(oof_fold), oof_smiles)

        logger.info(f"\nEnsemble training complete: {len(models)} models")

    else:
        val_ratio = inp.ratio[1] / (inp.ratio[0] + inp.ratio[1]) if inp.ratio[1] > 0 else 0.1

        if task_type in ['binary', 'multiclass']:
            indices = np.arange(len(y_full))
            train_idx, val_idx = train_test_split(
                indices, test_size=val_ratio, random_state=inp.seed, stratify=y_full
            )
        else:
            indices = np.arange(len(y_full))
            train_idx, val_idx = train_test_split(
                indices, test_size=val_ratio, random_state=inp.seed
            )

        logger.info(f"Train/Val split: {len(train_idx)}/{len(val_idx)}")

        init_wandb(
            inp,
            job_type="fusion",
            extra_config={"fusion_type": inp.fusion_type},
        )
        try:
            model = _train_fusion_model(
                X_mpnn[train_idx], X_text[train_idx], y_full[train_idx],
                X_mpnn[val_idx], X_text[val_idx], y_full[val_idx],
                params, inp, device, task_type, num_classes
            )
        finally:
            finish_wandb(inp)
        models.append(model)

        if inp.store_models:
            save_model_safe(model, f"{inp.save_dir}/model")
            config = {
                'model_type': f'Fusion_{inp.fusion_type}',
                'task_type': task_type,
                'num_classes': num_classes,
                'hyperparameters': params,
                'optimal_threshold': optimal_threshold if task_type == 'binary' else None,
                'optimal_thresholds': optimal_thresholds,
                'embedding_layer': embedding_layer,
                'embedding_dir': inp.embedding_dir,
                'mpnn_dim': int(X_mpnn.shape[1]),
                'text_dim': int(X_text.shape[1]),
                'output_size': int(y_full.shape[1]) if y_full.ndim == 2 else 1,
                'property_names': list(inp.property) if hasattr(inp.property, '__iter__')
                                   and not isinstance(inp.property, str) else [inp.property],
                'fusion_type': inp.fusion_type,
                'ensemble': False,
                'use_logits': task_type == 'binary',
                'scaled_targets': target_scaler is not None,
            }
            with open(f"{inp.save_dir}/model_config.json", 'w') as f:
                json.dump(config, f, indent=2)

    # External test set predictions
    if inp.test and inp.test_file:
        logger.info(f"\nLoading external test data from {inp.test_file}")
        df_test = pd.read_csv(inp.test_file)
        smiles_col = _get_smiles_column(df_test)
        test_smiles_list = df_test[smiles_col].tolist()

        logger.info("Extracting test MPNN embeddings...")
        test_smiles, X_test_mpnn = rep.predict(test_smiles_list)

        # Load and align test text embeddings
        # Assume text embedding file for test follows same format
        test_text_file = inp.text_embedding_file.replace('train', 'test')
        if os.path.exists(test_text_file):
            test_text_data = np.load(test_text_file, allow_pickle=True)
            if test_text_file.endswith('.npz'):
                X_test_text = test_text_data['X'].astype(np.float32)
            else:
                X_test_text = test_text_data.astype(np.float32)
        else:
            logger.warning(f"Test text embeddings not found at {test_text_file}, "
                           f"using zeros")
            X_test_text = np.zeros((len(test_smiles), X_text.shape[1]), dtype=np.float32)

        logger.info(f"Test set: {len(test_smiles)} samples")

        all_preds = []
        for model in models:
            model.eval()
            test_mpnn_t = torch.FloatTensor(X_test_mpnn).to(device)
            test_text_t = torch.FloatTensor(X_test_text).to(device)

            with torch.no_grad():
                raw = model(test_mpnn_t, test_text_t)
                # Binary fusion outputs logits; convert to probabilities
                if task_type == 'binary':
                    raw = torch.sigmoid(raw)
                preds_arr = raw.cpu().numpy()
            all_preds.append(preds_arr)

        # Inverse-transform regression predictions to raw target scale.
        if target_scaler is not None:
            all_preds = [target_scaler.inverse_transform(p) for p in all_preds]

        all_preds_flat = [p.flatten() if p.shape[-1] == 1 else p for p in all_preds]
        test_preds = np.mean(all_preds_flat, axis=0)
        test_unc = np.std(all_preds_flat, axis=0)
        if target_scaler is not None and hasattr(target_scaler, 'data_range_'):
            # std from scaled space was already rescaled above (full arrays),
            # so this branch is a no-op; kept for reference.
            pass

        if task_type == 'regression':
            df_pred = pd.DataFrame({
                'smiles': list(test_smiles),
                'y_pred': test_preds,
                'y_uncertainty': test_unc,
            })
        else:
            df_pred = pd.DataFrame({
                'smiles': list(test_smiles),
                'y_pred_proba': test_preds,
                'y_pred': (test_preds >= optimal_threshold).astype(int),
                'y_uncertainty': test_unc,
            })

        output_file = f"{inp.save_dir}/external_test_{'ensemble_' if inp.ensemble else ''}predictions.csv"
        df_pred.to_csv(output_file, index=False)
        logger.info(f"Predictions saved to {output_file}")


def _train_fusion_model(
    X_mpnn_train: np.ndarray,
    X_text_train: np.ndarray,
    y_train: np.ndarray,
    X_mpnn_val: np.ndarray,
    X_text_val: np.ndarray,
    y_val: np.ndarray,
    params: dict,
    inp: Union[InputArguments, TestInputArguments],
    device: torch.device,
    task_type: str = 'binary',
    num_classes: Optional[int] = None
) -> nn.Module:
    """Train a single fusion model.

    Args:
        X_mpnn_train: Training MPNN embeddings.
        X_text_train: Training text embeddings.
        y_train: Training targets.
        X_mpnn_val: Validation MPNN embeddings.
        X_text_val: Validation text embeddings.
        y_val: Validation targets.
        params: Hyperparameters from HPO.
        inp: Input configuration.
        device: Torch device.
        task_type: Task type.
        num_classes: Number of classes for multiclass.

    Returns:
        Trained fusion model.
    """
    from torch.utils.data import TensorDataset
    from torch.utils.data import DataLoader as TorchDataLoader
    from chemperium.model.fusion import ConcatFusionModel, CrossAttentionFusionModel

    # For binary/multilabel fusion: use BCEWithLogitsLoss with pos_weight
    # for class imbalance handling, and output raw logits (activation='linear').
    if task_type == 'binary':
        activation = 'linear'
        n_pos = float(y_train.sum())
        n_neg = float(len(y_train) - n_pos)
        pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    elif task_type == 'multilabel':
        activation = 'linear'
        if not getattr(inp, 'no_class_weight', False):
            ml_pos_weight = compute_multilabel_pos_weight(y_train).to(device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=ml_pos_weight)
        else:
            criterion = nn.BCEWithLogitsLoss()
    else:
        activation = get_output_activation_by_task(task_type)
        criterion = get_loss_function_by_task(
            task_type, masked=getattr(inp, 'masked', False))

    output_size = get_output_dimension(task_type, y_train, num_classes)

    mpnn_dim = X_mpnn_train.shape[1]
    text_dim = X_text_train.shape[1]
    projection_dim = params.get('projection_dim', getattr(inp, 'projection_dim', 128))
    num_heads = params.get('num_heads', getattr(inp, 'num_heads', 4))
    fusion_type = getattr(inp, 'fusion_type', 'concat')

    ModelClass = CrossAttentionFusionModel if fusion_type == 'cross_attention' else ConcatFusionModel

    model = ModelClass(
        mpnn_dim=mpnn_dim,
        text_dim=text_dim,
        projection_dim=projection_dim,
        hidden_size=params['hidden_size'],
        num_layers=params['num_layers'],
        output_size=output_size,
        hidden_activation=params['hidden_activation'],
        activation=activation,
        dropout=params['dropout'],
        l2=params['l2'],
        num_heads=num_heads,
    ).to(device)

    batch_size = params.get('batch_size', inp.batch_size)

    # Prepare target tensors
    if task_type == 'multiclass':
        y_train_tensor = torch.LongTensor(y_train.flatten().astype(int))
        y_val_tensor = torch.LongTensor(y_val.flatten().astype(int))
    elif task_type == 'multilabel':
        y_train_tensor = torch.FloatTensor(y_train)
        y_val_tensor = torch.FloatTensor(y_val)
    else:
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1) if len(y_train.shape) == 1 else torch.FloatTensor(y_train)
        y_val_tensor = torch.FloatTensor(y_val).unsqueeze(1) if len(y_val.shape) == 1 else torch.FloatTensor(y_val)

    train_loader = TorchDataLoader(
        TensorDataset(
            torch.FloatTensor(X_mpnn_train),
            torch.FloatTensor(X_text_train),
            y_train_tensor
        ),
        batch_size=batch_size, shuffle=True
    )
    val_loader = TorchDataLoader(
        TensorDataset(
            torch.FloatTensor(X_mpnn_val),
            torch.FloatTensor(X_text_val),
            y_val_tensor
        ),
        batch_size=batch_size, shuffle=False
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=params['init_lr'])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=params['decay'])
    early_stopping = EarlyStopping(patience=inp.patience)

    best_val_loss = float('inf')
    best_state = None

    mono = getattr(inp, 'monotonic', False)
    mono_weight = float(getattr(inp, 'monotonic_weight', 1.0))
    masked = getattr(inp, 'masked', False)

    for epoch in range(inp.max_epochs):
        model.train()
        for X_mpnn_batch, X_text_batch, y_batch in train_loader:
            X_mpnn_batch = X_mpnn_batch.to(device)
            X_text_batch = X_text_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            y_pred = model(X_mpnn_batch, X_text_batch)
            if task_type == 'multiclass':
                loss = criterion(y_pred, y_batch.long().squeeze())
            else:
                loss = criterion(y_pred, y_batch)

            if mono and y_pred.dim() == 2 and y_pred.shape[1] > 1:
                loss = loss + mono_weight * monotonic_penalty(y_pred, y_batch, masked)

            if model.l2_weight > 0:
                loss = loss + model.get_l2_loss()
            loss.backward()
            if not nan_safe_optimizer_step(loss, optimizer, model,
                                           clip_value=inp.clipvalue):
                logger.warning(
                    f"Skipping non-finite loss in fusion training epoch {epoch}")
                continue

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_mpnn_batch, X_text_batch, y_batch in val_loader:
                X_mpnn_batch = X_mpnn_batch.to(device)
                X_text_batch = X_text_batch.to(device)
                y_batch = y_batch.to(device)

                if task_type == 'multiclass':
                    val_loss += criterion(model(X_mpnn_batch, X_text_batch), y_batch.long().squeeze()).item() * len(y_batch)
                else:
                    val_loss += criterion(model(X_mpnn_batch, X_text_batch), y_batch).item() * len(y_batch)
        val_loss /= len(y_val)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        scheduler.step()

        log_metrics({
            "epoch": epoch + 1,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "lr": scheduler.get_last_lr()[0],
        })

        if early_stopping(val_loss, model):
            break

    if best_state:
        model.load_state_dict(best_state)

    return model


def test_fusion_external(
    save_dir: str,
    test_csv: str,
    mpnn_dir: str,
    fusion_type: str,
    prop: str,
    text_encoder_model: str = "all-MiniLM-L6-v2",
    description_column: str = "llm_description",
    test_text_emb: Optional[str] = None,
    distill_model_dir: Optional[str] = None,
) -> pd.DataFrame:
    """Load a trained fusion model and produce test predictions.

    Supports three text embedding sources (in priority order):
    1. Distilled model (``distill_model_dir``) — no LLM needed
    2. Pre-computed file (``test_text_emb``) — .npy or .npz
    3. On-the-fly encoding from CSV descriptions

    Args:
        save_dir: Directory with trained fusion model (model_config.json + weights).
        test_csv: Path to test CSV file.
        mpnn_dir: Path to pretrained MPNN for graph embeddings.
        fusion_type: "concat" or "cross_attention".
        prop: Target property column name.
        text_encoder_model: SentenceTransformer model for on-the-fly encoding.
        description_column: CSV column with text descriptions.
        test_text_emb: Path to pre-computed text embeddings (.npy or .npz).
        distill_model_dir: Path to distilled model directory (no LLM at inference).

    Returns:
        DataFrame with predictions.
    """
    from chemperium.training.represent import Representation
    from chemperium.utils.safe_io import load_model_safe
    from chemperium.model.fusion import ConcatFusionModel, CrossAttentionFusionModel

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model config
    with open(os.path.join(save_dir, "model_config.json")) as f:
        config = json.load(f)

    threshold = config.get("optimal_threshold", 0.5)
    ml_thresholds = config.get("optimal_thresholds", None)
    mpnn_dim = config["mpnn_dim"]
    text_dim = config["text_dim"]
    output_size = int(config.get("output_size", 1))
    params = config["hyperparameters"]

    use_logits = config.get("use_logits", False)
    task_type_cfg = config.get("task_type", "binary")
    activation = 'linear' if use_logits else get_output_activation_by_task(task_type_cfg)
    ModelClass = CrossAttentionFusionModel if fusion_type == "cross_attention" else ConcatFusionModel
    is_ensemble = config.get("ensemble", False)

    # Optional target scaler for regression predictions
    target_scaler = None
    scaler_path = os.path.join(save_dir, "scaler.json")
    if os.path.exists(scaler_path) and task_type_cfg == 'regression':
        from chemperium.utils.safe_io import load_scaler_json
        target_scaler = load_scaler_json(scaler_path)
        logger.info("Loaded target scaler from %s", scaler_path)

    def _make_model() -> nn.Module:
        """Construct a fresh fusion model from the saved hyperparameters.

        Reuses ``ModelClass`` (concat or cross-attention fusion), the
        embedding dimensions, and ``params`` captured from the outer
        scope, then moves the model to the active ``device``.

        Returns:
            Newly instantiated fusion model on ``device``.
        """
        return ModelClass(
            mpnn_dim=mpnn_dim,
            text_dim=text_dim,
            projection_dim=params.get("projection_dim", 128),
            hidden_size=params["hidden_size"],
            num_layers=params["num_layers"],
            output_size=output_size,
            hidden_activation=params["hidden_activation"],
            activation=activation,
            dropout=params["dropout"],
            l2=params["l2"],
            num_heads=params.get("num_heads", 4),
        ).to(device)

    # Load model(s)
    models: List[nn.Module] = []
    if is_ensemble:
        n_folds = config.get("n_folds", 10)
        for i in range(n_folds):
            model_path = os.path.join(save_dir, f"model_{i}.safetensors")
            if not os.path.exists(model_path):
                break
            m = _make_model()
            m = load_model_safe(model_path, m)
            m.eval()
            models.append(m)
        logger.info("Loaded %d ensemble fusion models", len(models))
    else:
        model_path = os.path.join(save_dir, "model.safetensors")
        if not os.path.exists(model_path):
            model_path = os.path.join(save_dir, "model_0.safetensors")
        m = _make_model()
        m = load_model_safe(model_path, m)
        m.eval()
        models.append(m)

    # Load test data
    df_test = pd.read_csv(test_csv)
    smiles_col = _get_smiles_column(df_test)
    test_smiles = df_test[smiles_col].tolist()

    # Extract MPNN embeddings
    rep = Representation(data_location=mpnn_dir, layer="readout")
    correct_smiles, X_mpnn = rep.predict(test_smiles)
    mpnn_smi_to_idx = {s: i for i, s in enumerate(correct_smiles)}

    # Sanity check against the saved fusion architecture.
    primary_dim = int(X_mpnn.shape[1])
    if primary_dim != mpnn_dim:
        raise ValueError(
            f"MPNN dim mismatch: fusion expects mpnn_dim={mpnn_dim}, "
            f"but Representation at mpnn_dir='{mpnn_dir}' produced {primary_dim}-dim "
            f"embeddings. The MPNN at mpnn_dir is not the one this fusion was trained against."
        )

    # Get text embeddings (distilled > pre-computed > on-the-fly)
    if distill_model_dir is not None:
        from chemperium.training.distill_predict import DistilledPredictor
        logger.info("Using distilled model for text embeddings: %s", distill_model_dir)
        distiller = DistilledPredictor(distill_model_dir)
        X_text = distiller.predict(test_smiles)

        # Align by MPNN availability
        keep = [i for i, smi in enumerate(test_smiles) if smi in mpnn_smi_to_idx]
        final_smiles = [test_smiles[i] for i in keep]
        mpnn_idx = [mpnn_smi_to_idx[test_smiles[i]] for i in keep]
        X_mpnn = X_mpnn[mpnn_idx]
        X_text = X_text[keep]

    elif test_text_emb is not None:
        logger.info("Loading pre-computed text embeddings from %s", test_text_emb)
        if test_text_emb.endswith(".npz"):
            data = np.load(test_text_emb, allow_pickle=True)
            X_text = data["X"].astype(np.float32) if "X" in data else data[data.files[0]].astype(np.float32)
            text_smiles = data["smiles"].tolist() if "smiles" in data else None
        else:
            X_text = np.load(test_text_emb).astype(np.float32)
            text_smiles = None

        if text_smiles is not None:
            text_smi_to_idx = {s: i for i, s in enumerate(text_smiles)}
            keep = []
            text_idx = []
            mpnn_idx = []
            for i, smi in enumerate(test_smiles):
                if smi in mpnn_smi_to_idx and smi in text_smi_to_idx:
                    keep.append(i)
                    text_idx.append(text_smi_to_idx[smi])
                    mpnn_idx.append(mpnn_smi_to_idx[smi])
            final_smiles = [test_smiles[i] for i in keep]
            X_mpnn = X_mpnn[mpnn_idx]
            X_text = X_text[text_idx]
        else:
            keep = [i for i, smi in enumerate(test_smiles) if smi in mpnn_smi_to_idx]
            final_smiles = [test_smiles[i] for i in keep]
            mpnn_idx = [mpnn_smi_to_idx[test_smiles[i]] for i in keep]
            X_mpnn = X_mpnn[mpnn_idx]
            X_text = X_text[keep]
    else:
        # Encode on-the-fly
        from sentence_transformers import SentenceTransformer

        if description_column not in df_test.columns:
            raise ValueError(f"Column '{description_column}' not found in {test_csv}")

        logger.info("Encoding test descriptions with %s", text_encoder_model)
        st_model = SentenceTransformer(text_encoder_model)

        keep = []
        for i, smi in enumerate(test_smiles):
            desc = df_test.iloc[i][description_column]
            if smi in mpnn_smi_to_idx and isinstance(desc, str) and len(desc.strip()) > 0:
                keep.append(i)

        final_smiles = [test_smiles[i] for i in keep]
        descriptions = [df_test.iloc[i][description_column] for i in keep]
        mpnn_idx = [mpnn_smi_to_idx[test_smiles[i]] for i in keep]
        X_mpnn = X_mpnn[mpnn_idx]

        X_text = st_model.encode(
            descriptions, batch_size=256, show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32)

    logger.info(
        "Test set: %d molecules, MPNN dim=%d, Text dim=%d",
        len(final_smiles), X_mpnn.shape[1], X_text.shape[1],
    )

    # Predict
    all_preds = []
    with torch.no_grad():
        mpnn_t = torch.FloatTensor(X_mpnn).to(device)
        text_t = torch.FloatTensor(X_text).to(device)
        for m in models:
            raw = m(mpnn_t, text_t)
            if use_logits:
                raw = torch.sigmoid(raw)
            preds_arr = raw.cpu().numpy()
            if task_type_cfg == 'regression' and target_scaler is not None:
                preds_arr = target_scaler.inverse_transform(preds_arr)
            if task_type_cfg not in ('regression', 'multilabel'):
                preds_arr = preds_arr.flatten()
            all_preds.append(preds_arr)

    preds_mean = np.asarray(np.mean(all_preds, axis=0))
    preds_std = np.asarray(np.std(all_preds, axis=0)) if len(models) > 1 else None

    if task_type_cfg == 'multilabel' and ml_thresholds is not None:
        effective_threshold = np.array(ml_thresholds).reshape(1, -1)
    else:
        effective_threshold = threshold

    # Multi-output (regression with many targets, multilabel) needs per-column
    # expansion. Single-output keeps the old `<prop>_prediction` naming.
    is_multi_output = preds_mean.ndim == 2 and preds_mean.shape[1] > 1
    cfg_names = config.get("property_names") or []
    if is_multi_output:
        if len(cfg_names) == preds_mean.shape[1]:
            col_names = list(cfg_names)
        else:
            split = [p.strip() for p in str(prop).split(',') if p.strip()]
            if len(split) == preds_mean.shape[1]:
                col_names = split
            else:
                col_names = [f'{prop}_{i}' for i in range(preds_mean.shape[1])]
    else:
        col_names = [str(prop)]
        if preds_mean.ndim == 2:
            preds_mean = preds_mean.flatten()
            if preds_std is not None:
                preds_std = preds_std.flatten()

    result: Dict[str, Any] = {'smiles': final_smiles}
    for i, name in enumerate(col_names):
        col_pred = preds_mean[:, i] if is_multi_output else preds_mean
        result[f'{name}_prediction'] = col_pred
        if preds_std is not None:
            col_std = preds_std[:, i] if is_multi_output else preds_std
            result[f'{name}_uncertainty'] = col_std

    # Class column only makes sense when we have a usable threshold:
    # - binary: a single optimal_threshold from training
    # - multilabel: per-label thresholds
    # Regression has no class concept. Multilabel without saved thresholds is skipped.
    if task_type_cfg == 'binary' and threshold is not None:
        cls_arr = (preds_mean >= threshold).astype(int)
        if is_multi_output:
            for i, name in enumerate(col_names):
                result[f'{name}_class'] = cls_arr[:, i]
        else:
            result[f'{col_names[0]}_class'] = cls_arr
    elif task_type_cfg == 'multilabel' and ml_thresholds is not None:
        cls_arr = (preds_mean >= effective_threshold).astype(int)
        for i, name in enumerate(col_names):
            result[f'{name}_class'] = cls_arr[:, i]

    df_pred = pd.DataFrame(result)
    pred_file = os.path.join(save_dir, "external_test_preds.csv")
    df_pred.to_csv(pred_file, index=False)
    logger.info("Saved %d predictions to %s", len(preds_mean), pred_file)
    if task_type_cfg == 'multilabel' and ml_thresholds is not None:
        logger.info("Using %d per-label thresholds", len(ml_thresholds))
    elif task_type_cfg == 'binary' and threshold is not None:
        logger.info("Threshold: %.4f, Predicted positive: %d/%d",
                    threshold, (preds_mean >= threshold).sum(), len(preds_mean))

    return df_pred


def predict_fusion(
    model_dir: str,
    smiles: Union[str, List[str]],
    mpnn_dir: Optional[str] = None,
    distill_model_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Predict with a trained fusion model from SMILES directly.

    Self-contained inference function that auto-discovers ``mpnn_model/`` and
    ``distill_model/`` subdirectories, handles SMILES alignment between the
    MPNN and distiller, and applies sigmoid when the model uses logits.

    If a ``calibrator.json`` file exists in *model_dir*, raw probabilities are
    mapped to calibrated probabilities using Platt scaling (logistic) or
    isotonic regression.  The threshold is applied to **raw** probabilities
    (as it was optimised on raw values during training).

    For ensemble models, the standard deviation across members is returned as
    ``uncertainty`` and converted to a ``confidence`` score in [0, 1] via
    ``1 - std / max_std`` (where *max_std* = 0.5, the theoretical maximum for
    probabilities in [0, 1]).

    Args:
        model_dir: Directory with trained fusion model (model_config.json +
            weights).  May also contain ``mpnn_model/`` and ``distill_model/``
            subdirectories.
        smiles: Single SMILES string or list of SMILES.
        mpnn_dir: Path to pretrained MPNN for graph embeddings.  If *None*,
            looks for ``<model_dir>/mpnn_model``.
        distill_model_dir: Path to distilled model directory.  If *None*,
            looks for ``<model_dir>/distill_model``.

    Returns:
        Dictionary with keys:

        * ``smiles`` — list of successfully parsed SMILES
        * ``probabilities_raw`` — mean raw probabilities across ensemble
        * ``probabilities`` — calibrated probabilities (same as raw if no
          calibrator)
        * ``predictions`` — thresholded binary predictions (on raw probs)
        * ``threshold`` — optimal threshold from model_config.json
        * ``uncertainty`` — ensemble std (ensemble only)
        * ``confidence`` — ``1 - std / 0.5``, clipped to [0, 1] (ensemble
          only)
        * ``per_model`` — individual model probabilities (ensemble only)
    """
    from chemperium.training.represent import Representation
    from chemperium.training.distill_predict import DistilledPredictor
    from chemperium.utils.safe_io import load_model_safe
    from chemperium.model.fusion import ConcatFusionModel, CrossAttentionFusionModel

    if isinstance(smiles, str):
        smiles = [smiles]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Auto-discover subdirectories
    if mpnn_dir is None:
        mpnn_dir = os.path.join(model_dir, "mpnn_model")
    if distill_model_dir is None:
        distill_model_dir = os.path.join(model_dir, "distill_model")

    if not os.path.isdir(mpnn_dir):
        raise FileNotFoundError(f"MPNN model directory not found: {mpnn_dir}")
    if not os.path.isdir(distill_model_dir):
        raise FileNotFoundError(
            f"Distilled model directory not found: {distill_model_dir}"
        )

    # Load fusion model config
    with open(os.path.join(model_dir, "model_config.json")) as f:
        config = json.load(f)

    # Load calibrator (optional)
    calibrator_path = os.path.join(model_dir, "calibrator.json")
    calibrator = None
    if os.path.exists(calibrator_path):
        with open(calibrator_path) as f:
            calibrator = json.load(f)
        logger.info(
            "Loaded %s calibrator from %s", calibrator["method"], calibrator_path
        )

    threshold = config.get("optimal_threshold", 0.5)
    ml_thresholds = config.get("optimal_thresholds", None)
    task_type_cfg = config.get("task_type", "binary")
    mpnn_dim = config["mpnn_dim"]
    text_dim = config["text_dim"]
    output_size = int(config.get("output_size", 1))
    params = config["hyperparameters"]
    fusion_type = config.get("fusion_type", "concat")
    use_logits = config.get("use_logits", False)
    activation = 'linear' if use_logits else get_output_activation_by_task(
        task_type_cfg,
    )
    ModelClass = (
        CrossAttentionFusionModel
        if fusion_type == "cross_attention"
        else ConcatFusionModel
    )
    is_ensemble = config.get("ensemble", False)

    # Load target scaler if one was saved during training (regression only).
    target_scaler = None
    scaler_path = os.path.join(model_dir, "scaler.json")
    if os.path.exists(scaler_path) and task_type_cfg == 'regression':
        from chemperium.utils.safe_io import load_scaler_json
        target_scaler = load_scaler_json(scaler_path)
        logger.info("Loaded target scaler from %s", scaler_path)

    def _make_model() -> nn.Module:
        """Construct a fresh fusion model from the saved hyperparameters.

        Identical to the factory inside :func:`test_fusion_external` but
        bound to the ``predict_fusion`` outer scope.

        Returns:
            Newly instantiated fusion model on ``device``.
        """
        return ModelClass(
            mpnn_dim=mpnn_dim,
            text_dim=text_dim,
            projection_dim=params.get("projection_dim", 128),
            hidden_size=params["hidden_size"],
            num_layers=params["num_layers"],
            output_size=output_size,
            hidden_activation=params["hidden_activation"],
            activation=activation,
            dropout=params["dropout"],
            l2=params["l2"],
            num_heads=params.get("num_heads", 4),
        ).to(device)

    # Load fusion model(s)
    models: List[nn.Module] = []
    if is_ensemble:
        n_folds = config.get("n_folds", 10)
        for i in range(n_folds):
            model_path = os.path.join(model_dir, f"model_{i}.safetensors")
            if not os.path.exists(model_path):
                break
            m = _make_model()
            m = load_model_safe(model_path, m)
            m.eval()
            models.append(m)
        logger.info("Loaded %d ensemble fusion models", len(models))
    else:
        model_path = os.path.join(model_dir, "model.safetensors")
        if not os.path.exists(model_path):
            model_path = os.path.join(model_dir, "model_0.safetensors")
        m = _make_model()
        m = load_model_safe(model_path, m)
        m.eval()
        models.append(m)

    # Extract MPNN embeddings (may drop unparseable molecules)
    rep = Representation(data_location=mpnn_dir, dimension="2d", layer="readout")
    correct_smiles, X_mpnn = rep.predict(smiles)
    mpnn_smi_to_idx = {s: i for i, s in enumerate(correct_smiles)}

    # Distilled text embeddings (processes all inputs)
    distiller = DistilledPredictor(distill_model_dir)
    X_text = distiller.predict(smiles)

    # Align: keep only molecules the MPNN could parse
    keep = [i for i, smi in enumerate(smiles) if smi in mpnn_smi_to_idx]
    final_smiles = [smiles[i] for i in keep]
    mpnn_idx = [mpnn_smi_to_idx[smiles[i]] for i in keep]
    X_mpnn_aligned = X_mpnn[mpnn_idx]
    X_text_aligned = X_text[keep]

    if len(final_smiles) == 0:
        return {
            "smiles": [],
            "probabilities": np.array([]),
            "predictions": np.array([]),
            "threshold": threshold,
        }

    dropped = len(smiles) - len(final_smiles)
    if dropped > 0:
        logger.warning(
            "Dropped %d/%d molecules that could not be parsed by MPNN",
            dropped, len(smiles),
        )

    # Predict
    all_preds = []
    with torch.no_grad():
        mpnn_t = torch.FloatTensor(X_mpnn_aligned).to(device)
        text_t = torch.FloatTensor(X_text_aligned).to(device)
        for m in models:
            raw = m(mpnn_t, text_t)
            if use_logits:
                raw = torch.sigmoid(raw)
            preds_arr = raw.cpu().numpy()
            if task_type_cfg == 'regression' and target_scaler is not None:
                preds_arr = target_scaler.inverse_transform(preds_arr)
            if task_type_cfg != 'regression' and task_type_cfg != 'multilabel':
                preds_arr = preds_arr.flatten()
            all_preds.append(preds_arr)

    # For regression / multilabel keep (n, d_out); for binary keep (n,).
    if task_type_cfg == 'regression':
        preds_mean = np.mean(all_preds, axis=0)
        preds_std = np.std(all_preds, axis=0) if len(all_preds) > 1 else None
        result_reg: Dict[str, Any] = {
            "smiles": final_smiles,
            "predictions": preds_mean,
            "property_names": config.get("property_names"),
        }
        if preds_std is not None:
            result_reg["uncertainty"] = preds_std
            result_reg["per_model"] = np.array(all_preds)
        return result_reg

    preds_mean = np.mean(all_preds, axis=0)

    # Calibrate probabilities
    if calibrator is not None:
        method = calibrator["method"]
        if method == "platt":
            coef = calibrator["coef"]
            intercept = calibrator["intercept"]
            logit = coef * preds_mean + intercept
            preds_calibrated = 1.0 / (1.0 + np.exp(-logit))
        elif method == "isotonic":
            x_thresholds = np.array(calibrator["X_thresholds"])
            y_thresholds = np.array(calibrator["y_thresholds"])
            preds_calibrated = np.interp(preds_mean, x_thresholds, y_thresholds)
            preds_calibrated = np.clip(preds_calibrated, 0.0, 1.0)
        else:
            logger.warning("Unknown calibrator method '%s', skipping", method)
            preds_calibrated = preds_mean
    else:
        preds_calibrated = preds_mean

    # Threshold is applied to raw probabilities (optimised on raw values)
    if task_type_cfg == 'multilabel' and ml_thresholds is not None:
        effective_threshold = np.array(ml_thresholds).reshape(1, -1)
    else:
        effective_threshold = threshold
    result: Dict[str, Any] = {
        "smiles": final_smiles,
        "probabilities_raw": preds_mean,
        "probabilities": preds_calibrated,
        "predictions": (preds_mean >= effective_threshold).astype(int),
        "threshold": effective_threshold,
    }
    if len(models) > 1:
        ensemble_std = np.std(all_preds, axis=0)
        # Confidence: 1 - std/max_std, where max_std=0.5 (theoretical max
        # for probabilities in [0, 1])
        confidence = np.clip(1.0 - ensemble_std / 0.5, 0.0, 1.0)
        result["uncertainty"] = ensemble_std
        result["confidence"] = confidence
        result["per_model"] = np.array(all_preds)

    return result


def compile_model(model: nn.Module, inp: Union[InputArguments, TestInputArguments]) -> nn.Module:
    """
    Compatibility function (PyTorch doesn't require compilation).

    Args:
        model: PyTorch model.
        inp: Configuration (unused).

    Returns:
        nn.Module: Same model unchanged.
    """

    return model

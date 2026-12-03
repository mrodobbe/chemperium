"""Model evaluation utilities for Chemperium.

Provides functions for evaluating trained models on test sets, computing
metrics for regression and classification tasks, and generating predictions
with uncertainty estimates for ensemble models.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Union, List, Optional
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score, f1_score, r2_score
import warnings

from chemperium.molecule.batch import create_data_loader
from chemperium.data.load_data import DataLoader as ChemperiumDataLoader
from chemperium.inp import InputArguments
from chemperium.data.load_test_data import TestInputArguments
import logging


logger = logging.getLogger('chemperium.evaluate')
warnings.filterwarnings('ignore')


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                                   y_pred_proba: np.ndarray, task_type: str,
                                   num_classes: Optional[int] = None) -> dict:
    """
    Compute metrics based on task type.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels (hard predictions).
        y_pred_proba: Predicted probabilities or logits.
        task_type: One of 'binary', 'multiclass', 'multilabel'.
        num_classes: Number of classes for multiclass (optional).

    Returns:
        dict: Dictionary of computed metrics.
    """
    metrics = {}
    if task_type == 'binary':
        # Missing labels (NaN) are left out
        valid = ~np.isnan(np.asarray(y_true, dtype=float))
        y_true = np.asarray(y_true)[valid].astype(int)
        y_pred = np.asarray(y_pred)[valid]
        y_pred_proba = np.asarray(y_pred_proba)[valid]
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['f1'] = f1_score(y_true, y_pred, zero_division=0)
        try:
            metrics['auc_roc'] = roc_auc_score(y_true, y_pred_proba)
        except ValueError:
            metrics['auc_roc'] = np.nan
    elif task_type == 'multiclass':
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
        try:
            metrics['auc_roc'] = roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average='macro')
        except ValueError:
            metrics['auc_roc'] = np.nan
    elif task_type == 'multilabel':
        # Missing labels (NaN) are left out: micro F1 pools the labels that are present, macro F1 averages
        # the per-label F1, and a molecule is an exact match when all its present labels are predicted.
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred)
        valid = ~np.isnan(y_true)
        metrics['f1_micro'] = f1_score(y_true[valid].astype(int), y_pred[valid], zero_division=0)
        per_label = [
            f1_score(y_true[valid[:, j], j].astype(int), y_pred[valid[:, j], j], zero_division=0)
            for j in range(y_true.shape[1]) if valid[:, j].any()
        ]
        metrics['f1_macro'] = float(np.mean(per_label)) if per_label else np.nan
        rows = valid.any(axis=1)
        match = ((y_true == y_pred) | ~valid).all(axis=1)
        metrics['exact_match'] = float(match[rows].mean()) if rows.any() else np.nan
    return metrics


def classification_prediction_frame(smiles, prediction: np.ndarray, inp,
                                    member_predictions: Optional[np.ndarray] = None) -> Optional[pd.DataFrame]:
    """Predictions of a multiclass or multilabel model as a table; ``None`` for the other task types.

    The network output of these models is a logit. Multilabel: ``<property>_prediction`` is the probability
    of each label. Multiclass: ``<property>_prediction`` is the predicted class and
    ``<property>_proba_class_<c>`` the probability of class ``c``. For an ensemble (``member_predictions``
    with shape ``(members, molecules, outputs)``), the logits are averaged first and
    ``<property>_uncertainty`` is the standard deviation of the member probabilities.
    """
    task_type = getattr(inp, "task_type", None)
    if task_type not in ("multiclass", "multilabel"):
        return None

    def to_proba(logits: np.ndarray) -> np.ndarray:
        logits = np.asarray(logits, dtype=float)
        if task_type == "multilabel":
            return 1.0 / (1.0 + np.exp(-logits))
        shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return shifted / shifted.sum(axis=-1, keepdims=True)

    prediction = np.asarray(prediction)
    if prediction.ndim == 1:
        prediction = prediction.reshape(-1, 1)
    proba = to_proba(prediction)
    sd = None if member_predictions is None else np.std(to_proba(np.asarray(member_predictions)), axis=0)
    df_pred = pd.DataFrame({"smiles": smiles.tolist() if hasattr(smiles, "tolist") else list(smiles)})
    if task_type == "multilabel":
        for j in range(proba.shape[1]):
            name = inp.property[j] if j < len(inp.property) else f"prop_{j}"
            df_pred[f"{name}_prediction"] = proba[:, j]
            if sd is not None:
                df_pred[f"{name}_uncertainty"] = sd[:, j]
    else:
        name = inp.property[0]
        df_pred[f"{name}_prediction"] = np.argmax(proba, axis=1)
        for c in range(proba.shape[1]):
            df_pred[f"{name}_proba_class_{c}"] = proba[:, c]
        if sd is not None:
            df_pred[f"{name}_uncertainty"] = sd.mean(axis=1)
    return df_pred


def evaluate_model(model: nn.Module, dl: ChemperiumDataLoader, test_indices: np.ndarray,
                   inp: Union[InputArguments, TestInputArguments]) -> pd.DataFrame:
    """
    Evaluate single model on test set with metrics.

    Calculates appropriate metrics based on task type (regression/classification)
    and handles multi-output predictions.

    Args:
        model: Trained PyTorch model.
        dl: Data loader with features and targets.
        test_indices: Indices of test samples.
        inp: Configuration specifying properties and settings.

    Returns:
        pd.DataFrame: Results with columns for predictions, true values,
            errors (regression), and SMILES.

    Note:
        - For regression: Calculates MAE, RMSE, R²
        - For classification: Calculates accuracy, F1, and classification report
        - Handles masked multi-task learning
    """

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    # Prepare test data
    if inp.fingerprint is None:
        # MPNN data
        test_graphs = [dl.graphs[i] for i in test_indices]
        test_y = dl.y[test_indices]
        test_loader = create_data_loader(test_graphs, test_y, batch_size=inp.batch_size,
                                         shuffle=False)
        is_mpnn = True
    else:
        # Fingerprint data
        test_x = dl.x[test_indices]
        test_y = dl.y[test_indices]
        test_loader = create_data_loader(fingerprints=test_x, y=test_y,
                                       batch_size=inp.batch_size, shuffle=False)
        is_mpnn = False

    smiles = dl.smiles[test_indices]

    # Make predictions
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for batch in test_loader:
            if is_mpnn and len(batch) > 2:
                # MPNN batch
                atom_features, bond_features, bond_pairs, xyz, bond_neighbors, \
                atom_neighbors, atom_bond_neighbors, mol_features, y = batch

                # Move to device
                atom_features = atom_features.to(device)
                bond_features = bond_features.to(device)
                bond_pairs = bond_pairs.to(device)
                xyz = xyz.to(device)
                bond_neighbors = bond_neighbors.to(device)
                atom_neighbors = atom_neighbors.to(device)
                atom_bond_neighbors = atom_bond_neighbors.to(device)
                mol_features = mol_features.to(device)

                # Forward pass
                y_pred = model(atom_features, bond_features, bond_pairs, xyz,
                              bond_neighbors, atom_neighbors, atom_bond_neighbors, mol_features)
            else:
                # FFN batch
                x, y = batch
                x = x.to(device)
                y_pred = model(x)
            
            all_predictions.append(y_pred.cpu().numpy())
            all_targets.append(y.cpu().numpy())
    
    # Concatenate predictions
    test_predictions = np.concatenate(all_predictions, axis=0)
    y_test = np.concatenate(all_targets, axis=0)
    
    # Inverse transform if scaler is used
    if inp.scaler and dl.scaler is not None:
        # Don't reshape if already 2D with multiple columns
        if len(y_test.shape) == 1:
            y_test = dl.scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(-1)
            test_predictions = dl.scaler.inverse_transform(test_predictions.reshape(-1, 1)).reshape(-1)
        else:
            y_test = dl.scaler.inverse_transform(y_test)
            test_predictions = dl.scaler.inverse_transform(test_predictions)
    
    # Handle different shapes
    if len(y_test.shape) > 1 and y_test.shape[1] == 1:
        y_test = y_test.reshape(-1)
        if test_predictions.ndim == 1 or test_predictions.shape[1] == 1:
            test_predictions = test_predictions.reshape(-1)
    
    # Determine task type
    task_type = getattr(inp, 'task_type', None)
    if task_type is None:
        # Infer from activation for backward compatibility
        if inp.activation == 'sigmoid':
            task_type = 'binary'
        elif inp.activation == 'softmax':
            task_type = 'multiclass'
        else:
            task_type = 'regression'

    num_classes = getattr(inp, 'num_classes', None)

    # Calculate metrics and create dataframe
    if task_type in ['binary', 'multiclass', 'multilabel']:
        # Classification metrics
        if task_type == 'multiclass':
            # Apply softmax and get class predictions
            import torch.nn.functional as F
            proba = F.softmax(torch.tensor(test_predictions), dim=1).numpy()
            y_pred_class = np.argmax(proba, axis=1)
            y_true_class = y_test.astype(int).flatten()

            # Compute metrics
            metrics = compute_classification_metrics(y_true_class, y_pred_class, proba, task_type, num_classes)
            print(f"Accuracy: {metrics['accuracy']:.3f}")
            print(f"F1 Score (macro): {metrics['f1_macro']:.3f}")
            if not np.isnan(metrics['auc_roc']):
                print(f"AUC-ROC: {metrics['auc_roc']:.3f}")
            logger.info(f"Multiclass metrics - Accuracy: {metrics['accuracy']:.3f}, F1_macro: {metrics['f1_macro']:.3f}")

            pred_dict = {
                "smiles": smiles,
                f"{inp.property[0]}_prediction": y_pred_class,
                f"{inp.property[0]}_true": y_true_class
            }
            # Add class probabilities
            for c in range(proba.shape[1]):
                pred_dict[f"{inp.property[0]}_proba_class_{c}"] = proba[:, c]
            df_pred = pd.DataFrame(pred_dict)

        elif task_type == 'multilabel':
            # Apply sigmoid and threshold
            proba = 1 / (1 + np.exp(-test_predictions))  # sigmoid
            ml_thresholds = getattr(inp, 'optimal_thresholds', None)
            if ml_thresholds is not None:
                thresholds = np.array(ml_thresholds).reshape(1, -1)
                logger.info(f"Using per-label thresholds from HPO (range: [{thresholds.min():.3f}, {thresholds.max():.3f}])")
            else:
                thresholds = 0.5
            y_pred_binary = (proba >= thresholds).astype(int)
            y_true_binary = y_test.astype(float)  # NaN marks a missing label

            # Compute metrics
            metrics = compute_classification_metrics(y_true_binary, y_pred_binary, proba, task_type)
            print(f"F1 Score (micro): {metrics['f1_micro']:.3f}")
            print(f"F1 Score (macro): {metrics['f1_macro']:.3f}")
            print(f"Exact Match Ratio: {metrics['exact_match']:.3f}")
            logger.info(f"Multilabel metrics - F1_micro: {metrics['f1_micro']:.3f}, F1_macro: {metrics['f1_macro']:.3f}")

            pred_dict = {"smiles": smiles}
            df_pred = pd.DataFrame(pred_dict)
            for i in range(len(inp.property)):
                df_pred[f"{inp.property[i]}_true"] = y_true_binary[:, i]
                df_pred[f"{inp.property[i]}_prediction"] = y_pred_binary[:, i]
                df_pred[f"{inp.property[i]}_proba"] = proba[:, i]

        else:  # binary
            if len(y_test.shape) == 1:
                pred_dict = {
                    "smiles": smiles,
                    f"{inp.property[0]}_prediction": test_predictions,
                    f"{inp.property[0]}_true": y_test
                }
                df_pred = pd.DataFrame(pred_dict)
            else:
                pred_dict = {"smiles": smiles}
                df_pred = pd.DataFrame(pred_dict)
                for i in range(len(inp.property)):
                    df_pred[f"{inp.property[i]}_true"] = y_test[:, i]
                    df_pred[f"{inp.property[i]}_prediction"] = test_predictions[:, i]

            present = ~np.isnan(y_test.flatten().astype(float))
            if present.any():
                y_pred_binary = (test_predictions.flatten()[present] > 0.5).astype(int)
                y_true_binary = y_test.flatten()[present].astype(int)
                metrics = compute_classification_metrics(y_true_binary, y_pred_binary,
                                                        test_predictions.flatten()[present], task_type)
                print(f"Accuracy: {metrics['accuracy']:.3f}")
                print(f"F1 Score: {metrics['f1']:.3f}")
                if not np.isnan(metrics['auc_roc']):
                    print(f"AUC-ROC: {metrics['auc_roc']:.3f}")

                report = classification_report(y_true_binary.flatten(), y_pred_binary.flatten())
                print(report)
    else:
        # Regression metrics
        if inp.masked and len(y_test.shape) > 1:
            # Handle masked multi-output regression
            mae_list = []
            rmse_list = []
            r2_list = []
            test_error = []
            
            for i in range(y_test.shape[1]):
                mask = ~np.isnan(y_test[:, i])
                y_test_filtered = y_test[mask, i]
                test_predictions_filtered = test_predictions[mask, i]

                prop_name = inp.property[i] if i < len(inp.property) else f"Property_{i}"

                if y_test_filtered.size == 0:
                    print(f"{prop_name}: no valid samples in test set, skipping metrics")
                    logger.warning(f"{prop_name}: no valid samples in test set; metrics set to NaN")
                    test_error.append(np.array([]))
                    mae_list.append(np.nan)
                    rmse_list.append(np.nan)
                    r2_list.append(np.nan)
                    continue

                test_error_i = abs(test_predictions_filtered - y_test_filtered)
                test_error.append(test_error_i)

                mae_i = np.average(test_error_i)
                rmse_i = np.sqrt(np.average(test_error_i ** 2))
                r2_i = r2_score(y_test_filtered, test_predictions_filtered) if y_test_filtered.size >= 2 else float("nan")

                print(f"{prop_name} MAE: {mae_i:.3f}")
                print(f"{prop_name} RMSE: {rmse_i:.3f}")
                print(f"{prop_name} R2: {r2_i:.3f}")

                mae_list.append(mae_i)
                rmse_list.append(rmse_i)
                r2_list.append(r2_i)

            mae = float(np.nanmean(mae_list)) if mae_list else float("nan")
            rmse = float(np.nanmean(rmse_list)) if rmse_list else float("nan")
            r2 = float(np.nanmean(r2_list)) if r2_list else float("nan")
        else:
            test_error = abs(test_predictions - y_test)
            mae = np.average(test_error)
            rmse = np.sqrt(np.average(test_error ** 2))
            r2 = r2_score(y_test, test_predictions)
        
        print(f"MAE: {mae:.3f}")
        print(f"RMSE: {rmse:.3f}")
        print(f"R2: {r2:.3f}")
        logger.info(f"Evaluation metrics - MAE: {mae:.3f}, RMSE: {rmse:.3f}, R2: {r2:.3f}")

        # Create output dataframe
        if len(y_test.shape) == 1:
            pred_dict = {
                f"{inp.property[0]}_prediction": test_predictions,
                f"{inp.property[0]}_true": y_test,
                "smiles": smiles,
                f"{inp.property[0]}_error": test_error
            }
            df_pred = pd.DataFrame(pred_dict)
        else:
            pred_dict = {"smiles": smiles}
            df_pred = pd.DataFrame(pred_dict)
            
            # Handle case where we have more outputs than property names
            num_outputs = y_test.shape[1]
            num_properties = len(inp.property)
            
            for i in range(num_outputs):
                # Use property name if available, otherwise use index
                if i < num_properties:
                    prop_name = inp.property[i]
                else:
                    prop_name = f"{inp.property[0]}_{i}" if num_properties > 0 else f"output_{i}"
                    
                df_pred[f"{prop_name}_true"] = y_test[:, i]
                df_pred[f"{prop_name}_prediction"] = test_predictions[:, i]
                if not inp.masked and inp.activation == "linear":
                    if isinstance(test_error, list) and i < len(test_error):
                        df_pred[f"{prop_name}_error"] = test_error[i]
                    elif isinstance(test_error, np.ndarray) and len(test_error.shape) > 1:
                        df_pred[f"{prop_name}_error"] = test_error[:, i]
    
    return df_pred


def evaluate_ensemble(models: List[nn.Module], dl: ChemperiumDataLoader, test_indices: np.ndarray,
                      inp: Union[InputArguments, TestInputArguments]) -> pd.DataFrame:
    """
    Evaluate ensemble of models with uncertainty estimates.

    Predictions are averaged across models, with standard deviation as
    uncertainty measure.

    Args:
        models: List of trained models.
        dl: Data loader.
        test_indices: Test set indices.
        inp: Configuration.

    Returns:
        pd.DataFrame: Results including mean predictions and standard deviations.
    """

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Prepare test data
    if inp.fingerprint is None:
        # MPNN data
        test_graphs = [dl.graphs[i] for i in test_indices]
        test_y = dl.y[test_indices]
        test_loader = create_data_loader(test_graphs, test_y, batch_size=inp.batch_size,
                                         shuffle=False)
        is_mpnn = True
    else:
        # Fingerprint data
        test_x = dl.x[test_indices]
        test_y = dl.y[test_indices]
        test_loader = create_data_loader(fingerprints=test_x, y=test_y,
                                       batch_size=inp.batch_size, shuffle=False)
        is_mpnn = False

    smiles = dl.smiles[test_indices]

    # Make predictions with each model
    ensemble_predictions = []

    for idx, model in enumerate(models):
        model = model.to(device)
        model.eval()

        model_predictions = []

        with torch.no_grad():
            for batch in test_loader:
                if is_mpnn and len(batch) > 2:
                    # MPNN batch
                    atom_features, bond_features, bond_pairs, xyz, bond_neighbors, \
                    atom_neighbors, atom_bond_neighbors, mol_features, y = batch

                    # Move to device
                    atom_features = atom_features.to(device)
                    bond_features = bond_features.to(device)
                    bond_pairs = bond_pairs.to(device)
                    xyz = xyz.to(device)
                    bond_neighbors = bond_neighbors.to(device)
                    atom_neighbors = atom_neighbors.to(device)
                    atom_bond_neighbors = atom_bond_neighbors.to(device)
                    mol_features = mol_features.to(device)

                    # Forward pass
                    y_pred = model(atom_features, bond_features, bond_pairs, xyz,
                                  bond_neighbors, atom_neighbors, atom_bond_neighbors, mol_features)
                else:
                    # FFN batch
                    x, y = batch
                    x = x.to(device)
                    y_pred = model(x)
                
                # Ensure we keep the shape
                model_predictions.append(y_pred.cpu().numpy())
        
        # Concatenate predictions for this model
        model_preds_concat = np.concatenate(model_predictions, axis=0)
        ensemble_predictions.append(model_preds_concat)
    
    # Stack predictions
    ensemble_predictions = np.array(ensemble_predictions)
    
    # Get targets
    all_targets = []
    for batch in test_loader:
        if is_mpnn and len(batch) > 2:
            y = batch[-1]
        else:
            _, y = batch
        all_targets.append(y.numpy())
    y_test = np.concatenate(all_targets, axis=0)
    
    # Calculate ensemble prediction (mean)
    prediction = np.mean(ensemble_predictions, axis=0)
    
    # Inverse transform if scaler is used
    if inp.scaler and dl.scaler is not None:
        if len(y_test.shape) == 1:
            y_test = dl.scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(-1)
        else:
            y_test = dl.scaler.inverse_transform(y_test)
            
        if len(prediction.shape) == 1:
            prediction = dl.scaler.inverse_transform(prediction.reshape(-1, 1)).reshape(-1)
        else:
            prediction = dl.scaler.inverse_transform(prediction)
    
    # Calculate standard deviation
    sd = np.std(ensemble_predictions, axis=0)
    if inp.scaler and dl.scaler is not None:
        # Handle scaler data_range_ which might be a scalar or array
        if hasattr(dl.scaler, 'data_range_'):
            sd = sd * dl.scaler.data_range_
    
    # Handle shapes - only reshape if truly 2D with single column
    if len(y_test.shape) > 1 and y_test.shape[1] == 1:
        y_test = y_test.reshape(-1)
        if prediction.ndim == 1 or prediction.shape[1] == 1:
            prediction = prediction.reshape(-1)
    
    if len(sd.shape) > 1 and sd.shape[1] == 1:
        sd = sd.reshape(-1)

    # Determine task type
    task_type = getattr(inp, 'task_type', None)
    if task_type is None:
        # Infer from activation for backward compatibility
        if inp.activation == 'sigmoid':
            task_type = 'binary'
        elif inp.activation == 'softmax':
            task_type = 'multiclass'
        else:
            task_type = 'regression'

    num_classes = getattr(inp, 'num_classes', None)

    # Calculate metrics and create dataframe (similar to single model evaluation)
    if task_type in ['binary', 'multiclass', 'multilabel']:
        # Classification
        if task_type == 'multiclass':
            # Apply softmax and get class predictions
            import torch.nn.functional as F
            proba = F.softmax(torch.tensor(prediction), dim=1).numpy()
            y_pred_class = np.argmax(proba, axis=1)
            y_true_class = y_test.astype(int).flatten()

            # Compute metrics
            metrics = compute_classification_metrics(y_true_class, y_pred_class, proba, task_type, num_classes)
            print(f"Accuracy: {metrics['accuracy']:.3f}")
            print(f"F1 Score (macro): {metrics['f1_macro']:.3f}")
            if not np.isnan(metrics['auc_roc']):
                print(f"AUC-ROC: {metrics['auc_roc']:.3f}")
            logger.info(f"Ensemble multiclass metrics - Accuracy: {metrics['accuracy']:.3f}, F1_macro: {metrics['f1_macro']:.3f}")

            pred_dict = {
                "smiles": smiles,
                f"{inp.property[0]}_prediction": y_pred_class,
                f"{inp.property[0]}_true": y_true_class
            }
            # Add class probabilities and uncertainty
            for c in range(proba.shape[1]):
                pred_dict[f"{inp.property[0]}_proba_class_{c}"] = proba[:, c]
            pred_dict[f"{inp.property[0]}_sd"] = np.std(ensemble_predictions, axis=0).mean(axis=1)
            df_pred = pd.DataFrame(pred_dict)

        elif task_type == 'multilabel':
            # Apply sigmoid and threshold
            proba = 1 / (1 + np.exp(-prediction))  # sigmoid
            ml_thresholds = getattr(inp, 'optimal_thresholds', None)
            if ml_thresholds is not None:
                thresholds = np.array(ml_thresholds).reshape(1, -1)
                logger.info(f"Using per-label thresholds from HPO (range: [{thresholds.min():.3f}, {thresholds.max():.3f}])")
            else:
                thresholds = 0.5
            y_pred_binary = (proba >= thresholds).astype(int)
            y_true_binary = y_test.astype(float)  # NaN marks a missing label

            # Compute metrics
            metrics = compute_classification_metrics(y_true_binary, y_pred_binary, proba, task_type)
            print(f"F1 Score (micro): {metrics['f1_micro']:.3f}")
            print(f"F1 Score (macro): {metrics['f1_macro']:.3f}")
            print(f"Exact Match Ratio: {metrics['exact_match']:.3f}")
            logger.info(f"Ensemble multilabel metrics - F1_micro: {metrics['f1_micro']:.3f}, F1_macro: {metrics['f1_macro']:.3f}")

            pred_dict = {"smiles": smiles}
            df_pred = pd.DataFrame(pred_dict)
            for i in range(len(inp.property)):
                df_pred[f"{inp.property[i]}_true"] = y_true_binary[:, i]
                df_pred[f"{inp.property[i]}_prediction"] = y_pred_binary[:, i]
                df_pred[f"{inp.property[i]}_proba"] = proba[:, i]
                df_pred[f"{inp.property[i]}_sd"] = sd[:, i]

        else:  # binary
            if len(y_test.shape) == 1:
                pred_dict = {
                    "smiles": smiles,
                    f"{inp.property[0]}_prediction": prediction,
                    f"{inp.property[0]}_true": y_test,
                    f"{inp.property[0]}_sd": sd
                }
                df_pred = pd.DataFrame(pred_dict)
            else:
                pred_dict = {"smiles": smiles}
                df_pred = pd.DataFrame(pred_dict)
                for i in range(len(inp.property)):
                    df_pred[f"{inp.property[i]}_true"] = y_test[:, i]
                    df_pred[f"{inp.property[i]}_prediction"] = prediction[:, i]
                    df_pred[f"{inp.property[i]}_sd"] = sd[:, i]
    else:
        # Regression
        if inp.masked and len(y_test.shape) > 1:
            # Handle masked multi-output regression
            mae_list = []
            rmse_list = []
            r2_list = []
            test_error = []
            
            for i in range(y_test.shape[1]):
                mask = ~np.isnan(y_test[:, i])
                y_test_filtered = y_test[mask, i]
                prediction_filtered = prediction[mask, i]

                prop_name = inp.property[i] if i < len(inp.property) else f"Property_{i}"

                if y_test_filtered.size == 0:
                    print(f"{prop_name}: no valid samples in test set, skipping metrics")
                    logger.warning(f"{prop_name}: no valid samples in test set; metrics set to NaN")
                    test_error.append(np.array([]))
                    mae_list.append(np.nan)
                    rmse_list.append(np.nan)
                    r2_list.append(np.nan)
                    continue

                test_error_i = abs(prediction_filtered - y_test_filtered)
                test_error.append(test_error_i)

                mae_i = np.average(test_error_i)
                rmse_i = np.sqrt(np.average(test_error_i ** 2))
                r2_i = r2_score(y_test_filtered, prediction_filtered) if y_test_filtered.size >= 2 else float("nan")

                print(f"{prop_name} MAE: {mae_i:.3f}")
                print(f"{prop_name} RMSE: {rmse_i:.3f}")
                print(f"{prop_name} R2: {r2_i:.3f}")

                mae_list.append(mae_i)
                rmse_list.append(rmse_i)
                r2_list.append(r2_i)

            mae = float(np.nanmean(mae_list)) if mae_list else float("nan")
            rmse = float(np.nanmean(rmse_list)) if rmse_list else float("nan")
            r2 = float(np.nanmean(r2_list)) if r2_list else float("nan")
        else:
            test_error = abs(prediction - y_test)
            mae = np.average(test_error)
            rmse = np.sqrt(np.average(test_error ** 2))
            r2 = r2_score(y_test, prediction)
        
        print(f"MAE: {mae:.3f}")
        print(f"RMSE: {rmse:.3f}")
        print(f"R2: {r2:.3f}")
        logger.info(f"Ensemble evaluation - MAE: {mae:.3f}, RMSE: {rmse:.3f}, R2: {r2:.3f}")

        if len(y_test.shape) == 1:
            pred_dict = {
                f"{inp.property[0]}_prediction": prediction,
                f"{inp.property[0]}_true": y_test,
                "smiles": smiles,
                f"{inp.property[0]}_error": test_error,
                f"{inp.property[0]}_sd": sd
            }
            df_pred = pd.DataFrame(pred_dict)
        else:
            pred_dict = {"smiles": smiles}
            df_pred = pd.DataFrame(pred_dict)
            for i in range(len(inp.property)):
                df_pred[f"{inp.property[i]}_true"] = y_test[:, i]
                df_pred[f"{inp.property[i]}_prediction"] = prediction[:, i]
                if not inp.masked:
                    df_pred[f"{inp.property[i]}_error"] = test_error[:, i]
                df_pred[f"{inp.property[i]}_sd"] = sd[:, i]
    
    return df_pred


def external_model_test(model: nn.Module, dl: ChemperiumDataLoader,
                        inp: Union[InputArguments, TestInputArguments]) -> pd.DataFrame:
    """
    Test single model on external dataset without ground truth.

    Args:
        model: Trained model.
        dl: Data loader for test molecules.
        inp: Configuration.

    Returns:
        pd.DataFrame: Predictions for each molecule.
    """

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    # Determine output shape first
    if inp.property == "sigma":
        output_shape = 55
    else:
        output_shape = len(inp.property)
    
    # Prepare test data
    if inp.fingerprint is None:
        # MPNN data
        test_loader = create_data_loader(dl.graphs, np.array([]), batch_size=inp.batch_size,
                                         shuffle=False)
        is_mpnn = True
    else:
        # Fingerprint data
        test_loader = create_data_loader(fingerprints=dl.x, y=np.array([]),
                                       batch_size=inp.batch_size, shuffle=False)
        is_mpnn = False

    smiles = dl.smiles

    # Make predictions
    all_predictions = []

    with torch.no_grad():
        for batch in test_loader:
            if is_mpnn and len(batch) > 2:
                # MPNN batch
                atom_features, bond_features, bond_pairs, xyz, bond_neighbors, \
                atom_neighbors, atom_bond_neighbors, mol_features, _ = batch

                # Move to device
                atom_features = atom_features.to(device)
                bond_features = bond_features.to(device)
                bond_pairs = bond_pairs.to(device)
                xyz = xyz.to(device)
                bond_neighbors = bond_neighbors.to(device)
                atom_neighbors = atom_neighbors.to(device)
                atom_bond_neighbors = atom_bond_neighbors.to(device)
                mol_features = mol_features.to(device)

                # Forward pass
                y_pred = model(atom_features, bond_features, bond_pairs, xyz,
                              bond_neighbors, atom_neighbors, atom_bond_neighbors, mol_features)
            else:
                # FFN batch
                x, _ = batch
                x = x.to(device)
                y_pred = model(x)
            
            all_predictions.append(y_pred.cpu().numpy())
    
    # Concatenate predictions
    test_predictions = np.concatenate(all_predictions, axis=0)
    
    # Inverse transform if scaler is used
    if inp.scaler and dl.scaler is not None:
        # Don't reshape if already 2D with multiple columns
        if len(test_predictions.shape) == 1:
            test_predictions = dl.scaler.inverse_transform(test_predictions.reshape(-1, 1)).reshape(-1)
        else:
            test_predictions = dl.scaler.inverse_transform(test_predictions)

    df_class = classification_prediction_frame(smiles, test_predictions, inp)
    if df_class is not None:
        return df_class

    # Create output dataframe
    if inp.property == "sigma":
        output_shape = 55
    else:
        output_shape = len(inp.property)
    
    # Ensure proper shape handling
    if output_shape == 1:
        # Ensure 1D arrays for single output
        if len(test_predictions.shape) > 1 and test_predictions.shape[1] == 1:
            prediction = test_predictions.reshape(-1)
        else:
            prediction = test_predictions
    
    # Handle single vs multi-output
    if output_shape == 1 and len(test_predictions.shape) > 1 and test_predictions.shape[1] == 1:
        # Single output but 2D array
        test_predictions = test_predictions.reshape(-1)
    
    if output_shape == 1:
        # Ensure 1D array for single output
        if len(test_predictions.shape) > 1:
            test_predictions = test_predictions.reshape(-1)
        pred_dict = {
            "smiles": smiles.tolist() if hasattr(smiles, 'tolist') else smiles,
            f"{inp.property[0]}_prediction": test_predictions
        }
        df_pred = pd.DataFrame(pred_dict)
    else:
        pred_dict = {"smiles": smiles}
        df_pred = pd.DataFrame(pred_dict)

        num_outputs = test_predictions.shape[1] if len(test_predictions.shape) > 1 else 1
        num_properties = len(inp.property)
        if inp.property == "sigma":
            for j in range(55):
                df_pred[f"sig_{j}_prediction"] = test_predictions[:, j]
        else:
            for i in range(num_outputs):
                if i < num_properties:
                    prop_name = inp.property[i]
                else:
                    prop_name = f"{inp.property[0]}_{i}" if num_properties > 0 else f"output_{i}"
                df_pred[f"{prop_name}_prediction"] = test_predictions[:, i]

    return df_pred


def external_ensemble_test(models: List[nn.Module], dl: ChemperiumDataLoader,
                           inp: Union[InputArguments, TestInputArguments]) -> pd.DataFrame:
    """
    Test ensemble on external dataset with uncertainty quantification.

    Args:
        models: List of trained models.
        dl: Test data loader.
        inp: Configuration.

    Returns:
        pd.DataFrame: Mean predictions and uncertainties.
    """

    # Similar to external_model_test but with ensemble predictions
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Determine output shape first
    if inp.property == "sigma":
        output_shape = 55
    else:
        output_shape = len(inp.property)

    dl.y = np.array([])
    # Prepare test data
    if inp.fingerprint is None:
        test_loader = create_data_loader(dl.graphs, dl.y, batch_size=inp.batch_size,
                                         shuffle=False)
        is_mpnn = True
    else:
        test_loader = create_data_loader(fingerprints=dl.x, y=dl.y,
                                       batch_size=inp.batch_size, shuffle=False)
        is_mpnn = False

    smiles = dl.smiles

    # Make predictions with each model
    ensemble_predictions = []

    for model in models:
        model = model.to(device)
        model.eval()

        model_predictions = []

        with torch.no_grad():
            for batch in test_loader:
                if is_mpnn and len(batch) > 2:
                    atom_features, bond_features, bond_pairs, xyz, bond_neighbors, \
                    atom_neighbors, atom_bond_neighbors, mol_features, _ = batch

                    # Move to device
                    atom_features = atom_features.to(device)
                    bond_features = bond_features.to(device)
                    bond_pairs = bond_pairs.to(device)
                    xyz = xyz.to(device)
                    bond_neighbors = bond_neighbors.to(device)
                    atom_neighbors = atom_neighbors.to(device)
                    atom_bond_neighbors = atom_bond_neighbors.to(device)
                    mol_features = mol_features.to(device)

                    y_pred = model(atom_features, bond_features, bond_pairs, xyz,
                                  bond_neighbors, atom_neighbors, atom_bond_neighbors, mol_features)
                else:
                    x, _ = batch
                    x = x.to(device)
                    y_pred = model(x)
                
                model_predictions.append(y_pred.cpu().numpy())
        
        ensemble_predictions.append(np.concatenate(model_predictions, axis=0))
    
    # Calculate ensemble prediction
    ensemble_predictions = np.array(ensemble_predictions)
    prediction = np.mean(ensemble_predictions, axis=0)

    df_class = classification_prediction_frame(smiles, prediction, inp, member_predictions=ensemble_predictions)
    if df_class is not None:
        return df_class
    
    # Inverse transform
    if inp.scaler and dl.scaler is not None:
        # Don't reshape if already 2D with multiple columns
        if len(prediction.shape) == 1:
            prediction = dl.scaler.inverse_transform(prediction.reshape(-1, 1)).reshape(-1)
        else:
            prediction = dl.scaler.inverse_transform(prediction)
    
    # Calculate uncertainty
    sd = np.std(ensemble_predictions, axis=0)
    if inp.scaler and dl.scaler is not None:
        # Handle scaler data_range_ which might be a scalar or array
        if hasattr(dl.scaler, 'data_range_'):
            if isinstance(dl.scaler.data_range_, np.ndarray):
                if output_shape == 1 and len(dl.scaler.data_range_) == 1:
                    sd = sd * dl.scaler.data_range_[0]
                else:
                    sd = sd * dl.scaler.data_range_
            else:
                sd = sd * dl.scaler.data_range_
    
    # Ensure sd is the right shape
    if len(sd.shape) > 1 and sd.shape[1] == 1:
        sd = sd.reshape(-1)
    
    # Create output dataframe
    if inp.property == "sigma":
        output_shape = 55
    else:
        output_shape = len(inp.property)
    
    if output_shape == 1:
        # Ensure 1D arrays for single output
        if len(prediction.shape) > 1:
            prediction = prediction.reshape(-1)
        if len(sd.shape) > 1:
            sd = sd.reshape(-1)
                    
        pred_dict = {
            "smiles": smiles.tolist() if hasattr(smiles, 'tolist') else list(smiles),
            f"{inp.property[0]}_prediction": prediction.tolist() if hasattr(prediction, 'tolist') else list(prediction),
            f"{inp.property[0]}_uncertainty": sd.tolist() if hasattr(sd, 'tolist') else list(sd)
        }
        df_pred = pd.DataFrame(pred_dict)
    else:
        pred_dict = {"smiles": smiles}
        df_pred = pd.DataFrame(pred_dict)
        
        # Handle case where we have more outputs than property names
        num_outputs = prediction.shape[1] if len(prediction.shape) > 1 else 1
        num_properties = len(inp.property)
        
        if "sigma" in inp.property:
            # Special case for sigma
            for j in range(output_shape):
                df_pred[f"sig_{j}_prediction"] = prediction[:, j]
                df_pred[f"sig_{j}_uncertainty"] = sd[:, j]
        else:
            for i in range(num_outputs):
                # Use property name if available, otherwise use index
                if i < num_properties:
                    prop_name = inp.property[i]
                else:
                    prop_name = f"{inp.property[0]}_{i}" if num_properties > 0 else f"output_{i}"
                    
                df_pred[f"{prop_name}_prediction"] = prediction[:, i]
                df_pred[f"{prop_name}_uncertainty"] = sd[:, i]

    return df_pred

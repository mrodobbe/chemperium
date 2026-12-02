"""Knowledge distillation: train an MPNN to predict text embeddings.

Distills the LLM + SentenceTransformer pipeline into a fast 2D MPNN,
eliminating the need for an LLM at inference time (~1000x speedup).

Pipeline::

    Training:   SMILES + description -> SentenceTransformer -> target embedding
                SMILES -> Mol3DGraph -> Distilled MPNN -> predicted embedding
                Loss = MSE + cosine_weight * CosineEmbeddingLoss

    Inference:  SMILES -> Distilled MPNN -> pseudo-embedding (no LLM needed)
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Tuple, TYPE_CHECKING, Union

if TYPE_CHECKING:
    import optuna

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import KFold
from torch.optim.lr_scheduler import ExponentialLR

from chemperium.data.load_data import DataLoader as ChemperiumDataLoader
from chemperium.inp import InputArguments, TEXT_ENCODER_MODELS
from chemperium.model.mpnn import MPNN
from chemperium.molecule.batch import create_data_loader
from chemperium.training.run import EarlyStopping
from chemperium.utils.safe_io import save_model_safe
from chemperium.utils.wandb_logger import init_wandb, log_metrics, finish_wandb, make_optuna_wandb_callback

logger = logging.getLogger("chemperium.training.distill")


def _create_distill_mpnn(
    sample_graph: Any,
    embedding_dim: int,
    inp: InputArguments,
) -> nn.Module:
    """Create an MPNN configured for embedding prediction.

    Args:
        sample_graph: A sample Mol3DGraph to infer feature dimensions.
        embedding_dim: Output dimension (must match text encoder dim).
        inp: Configuration with architecture hyperparameters.

    Returns:
        An MPNN with linear output activation sized to embedding_dim.
    """
    kwargs = dict(
        d_atoms=sample_graph.atom_features.shape[1],
        d_bonds=sample_graph.bond_representations.shape[1],
        d_out=embedding_dim,
        hidden_message=inp.hidden_message,
        representation_size=inp.representation_size,
        depth=inp.depth,
        hidden_size=inp.hidden_size,
        layers=inp.num_layers,
        include_3d=False,
        mean_readout=True,
        mfd=False,
        activation="linear",
        hidden_activation=inp.hidden_activation,
        message_activation=getattr(inp, "message_activation", "ReLU"),
        dropout=inp.dropout,
        batch_normalization=inp.batch_normalization,
        l2_value=inp.l2,
    )
    return MPNN(**kwargs)


def _load_data_and_targets(
    inp: InputArguments,
) -> Tuple[List[Any], np.ndarray, int]:
    """Load molecular graphs and encode text descriptions as targets.

    Args:
        inp: Configuration with input_file, description_column,
            text_encoder_model, and 2D mode settings.

    Returns:
        Tuple of (graphs, targets, embedding_dim) where targets
        has shape (n_molecules, embedding_dim).
    """
    import pandas as pd
    from chemperium.llm.encode import TextEncoder

    dl = ChemperiumDataLoader(inp)
    graphs = dl.graphs
    smiles = dl.smiles
    logger.info("Built %d molecular graphs", len(graphs))

    # Encode text descriptions
    encoder = TextEncoder(inp.text_encoder_model)
    embedding_dim = encoder.embedding_dim

    df = pd.read_csv(inp.input_file)
    smiles_col = _find_smiles_column(df)

    # Align: DataLoader may have dropped invalid molecules
    dl_smiles_set = set(smiles)
    mask = df[smiles_col].isin(dl_smiles_set)
    df_aligned = df[mask].reset_index(drop=True)

    descriptions = df_aligned[inp.description_column].tolist()
    text_embeddings = encoder.encode(
        descriptions, batch_size=256, show_progress=True, normalize=True
    )

    # Build SMILES → embedding mapping and align to DataLoader order
    smi_to_emb = {
        smi: text_embeddings[i]
        for i, smi in enumerate(df_aligned[smiles_col])
    }
    targets = np.array([smi_to_emb[s] for s in smiles], dtype=np.float32)

    logger.info(
        "Text embedding dim: %d, Targets shape: %s",
        embedding_dim, targets.shape,
    )
    return graphs, targets, embedding_dim


def _find_smiles_column(df: "pd.DataFrame") -> str:
    """Find the SMILES column name in a DataFrame."""
    for col in ["isosmiles", "smiles", "SMILES"]:
        if col in df.columns:
            return col
    raise ValueError("No SMILES column found in CSV (expected isosmiles, smiles, or SMILES)")


def predict_embeddings(
    model: nn.Module,
    graphs: List[Any],
    batch_size: int,
) -> np.ndarray:
    """Predict embeddings for a list of molecular graphs.

    Args:
        model: Trained distillation MPNN.
        graphs: List of Mol3DGraph objects.
        batch_size: Batch size for inference.

    Returns:
        Array of shape (n_molecules, embedding_dim).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    embedding_dim = model.output_layer.out_features
    dummy_y = np.zeros((len(graphs), embedding_dim), dtype=np.float32)
    loader = create_data_loader(
        graphs, dummy_y, batch_size=batch_size, shuffle=False,
    )

    all_preds = []
    with torch.no_grad():
        for batch in loader:
            (atom_f, bond_f, bond_pairs, xyz, bond_n, atom_n,
             atom_bond_n, mol_f, _) = batch
            atom_f = atom_f.to(device); bond_f = bond_f.to(device)
            bond_pairs = bond_pairs.to(device); xyz = xyz.to(device)
            bond_n = bond_n.to(device); atom_n = atom_n.to(device)
            atom_bond_n = atom_bond_n.to(device); mol_f = mol_f.to(device)
            preds = model(atom_f, bond_f, bond_pairs, xyz,
                          bond_n, atom_n, atom_bond_n, mol_f)
            all_preds.append(preds.cpu().numpy())

    return np.concatenate(all_preds, axis=0)


def evaluate_distillation(
    preds: np.ndarray,
    true: np.ndarray,
) -> Dict[str, float]:
    """Compute distillation quality metrics.

    Args:
        preds: Predicted embeddings of shape (n, embedding_dim).
        true: Ground-truth embeddings of shape (n, embedding_dim).

    Returns:
        Dictionary with mse, cosine_similarity_mean, cosine_similarity_std,
        mean_r2, and n_samples.
    """
    mse = float(np.mean((preds - true) ** 2))

    cos_sims = []
    for p, t in zip(preds, true):
        norm_p = np.linalg.norm(p)
        norm_t = np.linalg.norm(t)
        if norm_p > 1e-8 and norm_t > 1e-8:
            cos_sims.append(float(np.dot(p, t) / (norm_p * norm_t)))

    cos_sim_mean = float(np.mean(cos_sims)) if cos_sims else 0.0
    cos_sim_std = float(np.std(cos_sims)) if cos_sims else 0.0

    r2_per_dim = []
    for d in range(preds.shape[1]):
        ss_res = np.sum((true[:, d] - preds[:, d]) ** 2)
        ss_tot = np.sum((true[:, d] - np.mean(true[:, d])) ** 2)
        if ss_tot > 0:
            r2_per_dim.append(1 - ss_res / ss_tot)
    mean_r2 = float(np.mean(r2_per_dim)) if r2_per_dim else 0.0

    return {
        "mse": mse,
        "cosine_similarity_mean": cos_sim_mean,
        "cosine_similarity_std": cos_sim_std,
        "mean_r2": mean_r2,
        "n_samples": len(preds),
    }


def train_distillation_model(
    graphs: List[Any],
    targets: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    inp: InputArguments,
    embedding_dim: int,
) -> nn.Module:
    """Train a single distillation MPNN.

    Args:
        graphs: List of Mol3DGraph objects.
        targets: Target text embeddings of shape (n, embedding_dim).
        train_idx: Training indices.
        val_idx: Validation indices.
        inp: Configuration with architecture and training hyperparameters.
        embedding_dim: Output dimension of the text encoder.

    Returns:
        Trained MPNN with best validation loss weights restored.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_graphs = [graphs[i] for i in train_idx]
    val_graphs = [graphs[i] for i in val_idx]
    train_y = targets[train_idx]
    val_y = targets[val_idx]

    train_loader = create_data_loader(
        train_graphs, train_y, batch_size=inp.batch_size, shuffle=True,
    )
    val_loader = create_data_loader(
        val_graphs, val_y, batch_size=inp.batch_size, shuffle=False,
    )

    model = _create_distill_mpnn(graphs[0], embedding_dim, inp)
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=inp.init_lr)
    scheduler = ExponentialLR(optimizer, gamma=inp.decay_rate)
    criterion = nn.MSELoss()

    cosine_weight = getattr(inp, "cosine_weight", 0.1)
    cosine_loss_fn = nn.CosineEmbeddingLoss()

    early_stopping = EarlyStopping(patience=inp.patience)
    step_count = 0

    logger.info(
        "  Training: %d samples, Validation: %d samples, Device: %s",
        len(train_idx), len(val_idx), device,
    )

    for epoch in range(inp.max_epochs):
        # Train
        model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            (atom_f, bond_f, bond_pairs, xyz, bond_n, atom_n,
             atom_bond_n, mol_f, y) = batch
            atom_f = atom_f.to(device); bond_f = bond_f.to(device)
            bond_pairs = bond_pairs.to(device); xyz = xyz.to(device)
            bond_n = bond_n.to(device); atom_n = atom_n.to(device)
            atom_bond_n = atom_bond_n.to(device); mol_f = mol_f.to(device)
            y = y.to(device)
            y_pred = model(atom_f, bond_f, bond_pairs, xyz,
                           bond_n, atom_n, atom_bond_n, mol_f)

            loss = criterion(y_pred, y)

            if cosine_weight > 0:
                ones = torch.ones(y.shape[0], device=device)
                cos_loss = cosine_loss_fn(y_pred, y, ones)
                loss = loss + cosine_weight * cos_loss

            if hasattr(model, "get_l2_loss"):
                loss = loss + model.get_l2_loss()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=inp.clipvalue)
            optimizer.step()

            total_loss += loss.item() * len(y)
            n_batches += 1

        step_count += n_batches
        if step_count >= inp.decay_steps:
            scheduler.step()
            step_count = 0

        train_loss = total_loss / len(train_idx)

        # Validate
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_true = []
        with torch.no_grad():
            for batch in val_loader:
                (atom_f, bond_f, bond_pairs, xyz, bond_n, atom_n,
                 atom_bond_n, mol_f, y) = batch
                atom_f = atom_f.to(device); bond_f = bond_f.to(device)
                bond_pairs = bond_pairs.to(device); xyz = xyz.to(device)
                bond_n = bond_n.to(device); atom_n = atom_n.to(device)
                atom_bond_n = atom_bond_n.to(device); mol_f = mol_f.to(device)
                y = y.to(device)
                y_pred = model(atom_f, bond_f, bond_pairs, xyz,
                               bond_n, atom_n, atom_bond_n, mol_f)

                loss = criterion(y_pred, y)
                val_loss += loss.item() * len(y)
                all_preds.append(y_pred.cpu().numpy())
                all_true.append(y.cpu().numpy())

        val_loss = val_loss / len(val_idx)

        preds_arr = np.concatenate(all_preds)
        true_arr = np.concatenate(all_true)
        cos_sim = float(np.mean([
            np.dot(p, t) / (np.linalg.norm(p) * np.linalg.norm(t) + 1e-8)
            for p, t in zip(preds_arr, true_arr)
        ]))

        if epoch % 10 == 0:
            logger.info(
                "  Epoch %d/%d - Train: %.5f, Val: %.5f, CosSim: %.4f",
                epoch + 1, inp.max_epochs, train_loss, val_loss, cos_sim,
            )

        log_metrics({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_cosine_sim": cos_sim,
            "lr": scheduler.get_last_lr()[0],
        })

        if early_stopping(val_loss, model):
            logger.info("  Early stopping at epoch %d", epoch + 1)
            break

    early_stopping.load_best_model(model)
    return model


def run_distillation_training(inp: InputArguments) -> None:
    """Train a distillation MPNN (single or ensemble).

    Orchestrates the full distillation pipeline: load data, encode text
    targets, train model(s), save config and weights, evaluate quality.

    Args:
        inp: Configuration. Key fields:
            - input_file: Training CSV with a description column.
            - text_encoder_model: SentenceTransformer model name.
            - description_column: CSV column with text descriptions.
            - save_dir: Output directory.
            - ensemble / outer_folds: For ensemble distillation.
            - distill_hpo_dir: Optional HPO results to load.
            - cosine_weight: Weight for cosine similarity loss.
    """
    os.makedirs(inp.save_dir, exist_ok=True)
    torch.manual_seed(inp.seed)
    np.random.seed(inp.seed)

    # Load HPO results if available
    hpo_dir = getattr(inp, "distill_hpo_dir", None)
    if hpo_dir:
        _load_distill_hpo_params(hpo_dir, inp)

    # Load data and encode targets
    graphs, targets, embedding_dim = _load_data_and_targets(inp)

    # Train
    if inp.ensemble:
        n_folds = inp.outer_folds
        logger.info("Ensemble distillation (%d folds)", n_folds)
        print(f"\n{'=' * 70}")
        print(f"ENSEMBLE DISTILLATION ({n_folds} folds)")
        print(f"{'=' * 70}")

        kf = KFold(n_splits=n_folds, shuffle=True, random_state=inp.seed)
        models = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(graphs)):
            logger.info("--- Fold %d/%d ---", fold, n_folds)
            print(f"\n--- Fold {fold}/{n_folds} ---")
            init_wandb(
                inp,
                suffix=f"fold_{fold}",
                job_type="distill_fold",
                extra_config={"fold_idx": fold, "n_folds": n_folds, "embedding_dim": embedding_dim},
            )
            try:
                model = train_distillation_model(
                    graphs, targets, train_idx, val_idx, inp, embedding_dim,
                )
            finally:
                finish_wandb(inp)
            save_model_safe(model, os.path.join(inp.save_dir, f"model_{fold}"))
            models.append(model)
    else:
        logger.info("Single model distillation")
        print(f"\n{'=' * 70}")
        print("SINGLE MODEL DISTILLATION")
        print(f"{'=' * 70}")

        n = len(graphs)
        indices = np.random.permutation(n)
        split = int(0.8 * n)
        train_idx = indices[:split]
        val_idx = indices[split:]

        init_wandb(
            inp,
            job_type="distill",
            extra_config={"embedding_dim": embedding_dim},
        )
        try:
            model = train_distillation_model(
                graphs, targets, train_idx, val_idx, inp, embedding_dim,
            )
        finally:
            finish_wandb(inp)
        save_model_safe(model, os.path.join(inp.save_dir, "model"))
        models = [model]

    # Save config
    config = {
        "task": "distillation",
        "text_encoder_model": inp.text_encoder_model,
        "description_column": inp.description_column,
        "embedding_dim": embedding_dim,
        "ensemble": inp.ensemble,
        "n_folds": inp.outer_folds if inp.ensemble else 1,
        "architecture": {
            "hidden_message": inp.hidden_message,
            "representation_size": inp.representation_size,
            "depth": inp.depth,
            "hidden_size": inp.hidden_size,
            "num_layers": inp.num_layers,
            "hidden_activation": inp.hidden_activation,
            "message_activation": getattr(inp, "message_activation", "ReLU"),
            "dropout": inp.dropout,
            "batch_normalization": inp.batch_normalization,
            "l2": inp.l2,
        },
        "training": {
            "epochs": inp.max_epochs,
            "patience": inp.patience,
            "batch_size": inp.batch_size,
            "init_lr": inp.init_lr,
            "decay": inp.decay_rate,
            "cosine_weight": getattr(inp, "cosine_weight", 0.1),
        },
    }
    config_path = os.path.join(inp.save_dir, "distill_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    logger.info("Saved distill config to %s", config_path)

    # Evaluate in-sample quality
    print(f"\n{'=' * 70}")
    print("EVALUATING IN-SAMPLE QUALITY")
    print(f"{'=' * 70}")

    if inp.ensemble:
        all_fold_preds = [predict_embeddings(m, graphs, inp.batch_size) for m in models]
        train_preds = np.mean(all_fold_preds, axis=0)
    else:
        train_preds = predict_embeddings(models[0], graphs, inp.batch_size)

    metrics = evaluate_distillation(train_preds, targets)
    print(f"  MSE:              {metrics['mse']:.6f}")
    print(f"  Cosine Similarity: {metrics['cosine_similarity_mean']:.4f} "
          f"+/- {metrics['cosine_similarity_std']:.4f}")
    print(f"  Mean R^2:          {metrics['mean_r2']:.4f}")

    # Evaluate on test set if provided
    test_file = getattr(inp, "test_file", None)
    if test_file:
        _evaluate_test_set(inp, models, embedding_dim)

    print(f"\nDone! Model saved to {inp.save_dir}")


def _evaluate_test_set(
    inp: InputArguments,
    models: List[nn.Module],
    embedding_dim: int,
) -> None:
    """Evaluate distillation quality on an external test set."""
    import pandas as pd
    from chemperium.llm.encode import TextEncoder

    print(f"\n{'=' * 70}")
    print("EVALUATING ON TEST SET")
    print(f"{'=' * 70}")

    test_inp = InputArguments.from_dict({
        "input_file": inp.test_file,
        "property": inp.property,
        "save_dir": inp.save_dir,
        "seed": inp.seed,
        "batch_size": inp.batch_size,
        "ratio": (1.0, 0.0, 0.0),
        "scaler": False,
        "store_models": False,
    })

    dl_test = ChemperiumDataLoader(test_inp)
    test_graphs = dl_test.graphs
    test_smiles = dl_test.smiles

    # Encode test descriptions
    encoder = TextEncoder(inp.text_encoder_model)
    df_test = pd.read_csv(inp.test_file)
    smiles_col = _find_smiles_column(df_test)

    test_smiles_set = set(test_smiles)
    mask_test = df_test[smiles_col].isin(test_smiles_set)
    df_test_aligned = df_test[mask_test].reset_index(drop=True)

    descriptions = df_test_aligned[inp.description_column].tolist()
    test_text_embs = encoder.encode(
        descriptions, batch_size=256, show_progress=True, normalize=True
    )

    smi_to_test_emb = {
        smi: test_text_embs[i]
        for i, smi in enumerate(df_test_aligned[smiles_col])
    }
    test_targets = np.array(
        [smi_to_test_emb[s] for s in test_smiles], dtype=np.float32
    )

    if len(models) > 1:
        all_test_preds = [predict_embeddings(m, test_graphs, inp.batch_size) for m in models]
        test_preds = np.mean(all_test_preds, axis=0)
    else:
        test_preds = predict_embeddings(models[0], test_graphs, inp.batch_size)

    test_metrics = evaluate_distillation(test_preds, test_targets)
    print(f"  MSE:              {test_metrics['mse']:.6f}")
    print(f"  Cosine Similarity: {test_metrics['cosine_similarity_mean']:.4f} "
          f"+/- {test_metrics['cosine_similarity_std']:.4f}")
    print(f"  Mean R^2:          {test_metrics['mean_r2']:.4f}")

    # Save predicted embeddings
    np.save(os.path.join(inp.save_dir, "test_predicted_embeddings.npy"), test_preds)
    np.save(os.path.join(inp.save_dir, "test_true_embeddings.npy"), test_targets)

    with open(os.path.join(inp.save_dir, "test_metrics.json"), "w") as f:
        json.dump(test_metrics, f, indent=2)

    logger.info("Saved test embeddings and metrics to %s", inp.save_dir)


def _load_distill_hpo_params(hpo_dir: str, inp: InputArguments) -> None:
    """Load distillation HPO best parameters into inp."""
    hpo_file = os.path.join(hpo_dir, "best_params.json")
    if not os.path.exists(hpo_file):
        raise FileNotFoundError(f"No best_params.json found in {hpo_dir}")

    logger.info("Loading distillation HPO results from %s", hpo_file)
    with open(hpo_file) as f:
        hpo_results = json.load(f)

    bp = hpo_results["best_params"]
    inp.hidden_message = bp["hidden_message"]
    inp.representation_size = bp["representation_size"]
    inp.depth = bp["depth"]
    inp.hidden_size = bp["hidden_size"]
    inp.num_layers = bp["num_layers"]
    inp.hidden_activation = bp["hidden_activation"]
    inp.message_activation = bp.get("message_activation", "ReLU")
    inp.dropout = bp["dropout"]
    inp.l2 = bp["l2"]
    inp.init_lr = bp["init_lr"]
    inp.decay_rate = bp["decay"]
    inp.batch_size = bp["batch_size"]
    inp.cosine_weight = hpo_results.get("cosine_weight", inp.cosine_weight)

    print(f"Loaded distillation HPO: trial {hpo_results.get('best_trial')}, "
          f"cosine sim {hpo_results.get('best_value', '?')}")


# ---------------------------------------------------------------------------
# Distillation HPO
# ---------------------------------------------------------------------------

def run_distillation_hpo(inp: InputArguments) -> optuna.Study:
    """Run Optuna HPO for distillation MPNN architecture.

    Optimizes cosine similarity between predicted and true text embeddings
    using N-fold cross-validation.

    Args:
        inp: Configuration. Key fields:
            - input_file: Training CSV with description column.
            - text_encoder_model: SentenceTransformer model.
            - description_column: CSV column with descriptions.
            - save_dir: Output directory for best_params.json.
            - n_trials: Number of Optuna trials.
            - n_folds: Number of CV folds.
            - cosine_weight: Weight for cosine similarity loss.

    Returns:
        The completed Optuna study.
    """
    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import MedianPruner
    from datetime import datetime
    import warnings
    warnings.filterwarnings("ignore")

    os.makedirs(inp.save_dir, exist_ok=True)
    torch.manual_seed(inp.seed)
    np.random.seed(inp.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # Load data and targets
    graphs, targets, embedding_dim = _load_data_and_targets(inp)

    d_atoms = graphs[0].atom_features.shape[1]
    d_bonds = graphs[0].bond_representations.shape[1]

    # Setup CV splits
    kf = KFold(n_splits=inp.n_folds, shuffle=True, random_state=inp.seed)
    splits = list(kf.split(np.arange(len(graphs))))

    cosine_weight = getattr(inp, "cosine_weight", 0.1)

    def objective(trial: "optuna.Trial") -> float:
        """Optuna objective for knowledge-distillation MPNN HPO.

        Trains a distillation MPNN per CV fold with hyperparameters sampled
        from ``trial`` and returns the mean validation loss (combined MSE
        + ``cosine_weight`` * cosine loss) across folds.

        Args:
            trial: Active Optuna trial used to sample hyperparameters.

        Returns:
            Mean fold validation loss for this trial.
        """
        hyperparams = {
            "num_layers": trial.suggest_int("num_layers", 2, 7),
            "hidden_size": trial.suggest_categorical(
                "hidden_size", [64, 128, 256, 512, 768, 1024]
            ),
            "dropout": trial.suggest_float("dropout", 0.0, 0.3, step=0.05),
            "l2": trial.suggest_float("l2", 1e-8, 1e-3, log=True),
            "init_lr": trial.suggest_float("init_lr", 1e-5, 5e-3, log=True),
            "decay": trial.suggest_float("decay", 0.90, 0.99, step=0.01),
            "batch_size": trial.suggest_categorical(
                "batch_size", [16, 32, 64, 128, 256]
            ),
            "hidden_activation": trial.suggest_categorical(
                "hidden_activation", ["LeakyReLU", "ReLU", "ELU", "GELU", "swish"]
            ),
            "depth": trial.suggest_int("depth", 3, 8),
            "hidden_message": trial.suggest_categorical(
                "hidden_message", [64, 128, 256, 512, 768]
            ),
            "representation_size": trial.suggest_categorical(
                "representation_size", [64, 128, 256, 384, 512]
            ),
            "message_activation": trial.suggest_categorical(
                "message_activation", ["ReLU", "LeakyReLU", "ELU"]
            ),
        }

        fold_cos_sims = []

        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            val_loss, val_cos = _train_hpo_fold(
                graphs, targets, train_idx, val_idx,
                hyperparams, embedding_dim,
                d_atoms, d_bonds,
                inp.max_epochs, inp.patience,
                device, cosine_weight, inp.clipvalue,
            )
            fold_cos_sims.append(val_cos)

            trial.report(-np.mean(fold_cos_sims), fold_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        mean_cos = float(np.mean(fold_cos_sims))
        std_cos = float(np.std(fold_cos_sims))
        logger.info(
            "  Trial %d: cosine_sim = %.4f +/- %.4f",
            trial.number, mean_cos, std_cos,
        )
        return -mean_cos  # Minimize negative cosine similarity

    study_name = f"distill_hpo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    study = optuna.create_study(
        study_name=study_name,
        direction="minimize",
        sampler=TPESampler(seed=inp.seed),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=2),
    )

    print(f"\n{'=' * 70}")
    print(f"DISTILLATION HPO: {inp.n_trials} trials, {inp.n_folds} folds")
    print(f"{'=' * 70}\n")

    wandb_cb = make_optuna_wandb_callback(inp, metric_name="neg_cosine_sim")
    callbacks = [wandb_cb] if wandb_cb is not None else None
    study.optimize(objective, n_trials=inp.n_trials, callbacks=callbacks)

    # Save results
    best = study.best_trial
    best_cos = -best.value

    results = {
        "best_trial": best.number,
        "best_value": best_cos,
        "best_params": best.params,
        "study_name": study_name,
        "n_trials": inp.n_trials,
        "n_folds": inp.n_folds,
        "text_encoder_model": inp.text_encoder_model,
        "embedding_dim": embedding_dim,
        "cosine_weight": cosine_weight,
    }

    output_file = os.path.join(inp.save_dir, "best_params.json")
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'=' * 70}")
    print("DISTILLATION HPO COMPLETE")
    print(f"{'=' * 70}")
    print(f"Best trial: {best.number}")
    print(f"Best cosine similarity: {best_cos:.4f}")
    print(f"Best params:")
    for k, v in best.params.items():
        print(f"  {k}: {v}")
    print(f"\nSaved to {output_file}")

    return study


def _train_hpo_fold(
    graphs: List[Any],
    targets: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    hyperparams: Dict[str, Any],
    embedding_dim: int,
    d_atoms: int,
    d_bonds: int,
    max_epochs: int,
    patience: int,
    device: torch.device,
    cosine_weight: float,
    clipvalue: float = 0.1,
) -> Tuple[float, float]:
    """Train one HPO fold and return (val_loss, val_cosine_similarity)."""
    train_graphs = [graphs[i] for i in train_idx]
    val_graphs = [graphs[i] for i in val_idx]
    train_y = targets[train_idx]
    val_y = targets[val_idx]

    batch_size = hyperparams["batch_size"]
    train_loader = create_data_loader(
        train_graphs, train_y, batch_size=batch_size, shuffle=True
    )
    val_loader = create_data_loader(
        val_graphs, val_y, batch_size=batch_size, shuffle=False
    )

    model = MPNN(
        d_atoms=d_atoms,
        d_bonds=d_bonds,
        d_out=embedding_dim,
        hidden_message=hyperparams["hidden_message"],
        representation_size=hyperparams["representation_size"],
        depth=hyperparams["depth"],
        hidden_size=hyperparams["hidden_size"],
        layers=hyperparams["num_layers"],
        include_3d=False,
        mean_readout=True,
        mfd=False,
        activation="linear",
        hidden_activation=hyperparams["hidden_activation"],
        message_activation=hyperparams["message_activation"],
        dropout=hyperparams["dropout"],
        batch_normalization=False,
        l2_value=hyperparams["l2"],
    )

    try:
        model = model.to(device)
    except RuntimeError:
        model = model.to("cpu")
        device = torch.device("cpu")

    optimizer = torch.optim.Adam(model.parameters(), lr=hyperparams["init_lr"])
    scheduler = ExponentialLR(optimizer, gamma=hyperparams["decay"])
    criterion = nn.MSELoss()
    cosine_loss_fn = nn.CosineEmbeddingLoss()

    early_stopping = EarlyStopping(patience=patience, min_delta=1e-5)
    best_cos = -1.0
    step_count = 0

    for epoch in range(max_epochs):
        model.train()
        n_batches = 0
        for batch in train_loader:
            (atom_f, bond_f, bond_pairs, xyz, bond_n, atom_n,
             atom_bond_n, mol_f, y) = batch

            atom_f = atom_f.to(device)
            bond_f = bond_f.to(device)
            bond_pairs = bond_pairs.to(device)
            xyz = xyz.to(device)
            bond_n = bond_n.to(device)
            atom_n = atom_n.to(device)
            atom_bond_n = atom_bond_n.to(device)
            mol_f = mol_f.to(device)
            y = y.to(device)

            y_pred = model(atom_f, bond_f, bond_pairs, xyz,
                           bond_n, atom_n, atom_bond_n, mol_f)

            loss = criterion(y_pred, y)
            if cosine_weight > 0:
                ones = torch.ones(y.shape[0], device=device)
                loss = loss + cosine_weight * cosine_loss_fn(y_pred, y, ones)
            if hasattr(model, "get_l2_loss"):
                loss = loss + model.get_l2_loss()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=clipvalue)
            optimizer.step()
            n_batches += 1

        step_count += n_batches
        if step_count >= 10000:
            scheduler.step()
            step_count = 0

        # Validate
        val_loss, val_cos = _validate_distillation_fold(
            model, val_loader, criterion, device
        )
        best_cos = max(best_cos, val_cos)

        if early_stopping(val_loss, model):
            break

    # Cleanup
    del model, optimizer, scheduler, train_loader, val_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return val_loss, best_cos


def _validate_distillation_fold(
    model: nn.Module,
    val_loader: Any,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Validate a distillation fold, returning (loss, cosine_similarity)."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_true = []

    with torch.no_grad():
        for batch in val_loader:
            (atom_f, bond_f, bond_pairs, xyz, bond_n, atom_n,
             atom_bond_n, mol_f, y) = batch

            atom_f = atom_f.to(device)
            bond_f = bond_f.to(device)
            bond_pairs = bond_pairs.to(device)
            xyz = xyz.to(device)
            bond_n = bond_n.to(device)
            atom_n = atom_n.to(device)
            atom_bond_n = atom_bond_n.to(device)
            mol_f = mol_f.to(device)
            y = y.to(device)

            y_pred = model(atom_f, bond_f, bond_pairs, xyz,
                           bond_n, atom_n, atom_bond_n, mol_f)

            loss = criterion(y_pred, y)
            total_loss += loss.item() * len(y)
            all_preds.append(y_pred.cpu().numpy())
            all_true.append(y.cpu().numpy())

    n_total = sum(len(t) for t in all_true)
    avg_loss = total_loss / n_total
    preds = np.concatenate(all_preds)
    true = np.concatenate(all_true)

    cos_sims = []
    for p, t in zip(preds, true):
        norm_p = np.linalg.norm(p)
        norm_t = np.linalg.norm(t)
        if norm_p > 1e-8 and norm_t > 1e-8:
            cos_sims.append(np.dot(p, t) / (norm_p * norm_t))
    mean_cos = float(np.mean(cos_sims)) if cos_sims else 0.0

    return avg_loss, mean_cos

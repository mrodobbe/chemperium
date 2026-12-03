"""Command-line interface for Chemperium.

Provides CLI entry points for training, testing, and hyperparameter
optimization of molecular property prediction models.
"""

import logging
import os
from datetime import datetime


def setup_logging(save_dir: str, prefix: str = "chemperium") -> logging.Logger:
    """
    Set up logging configuration for CLI commands.

    Args:
        save_dir (str): Directory to save log files.
        prefix (str): Prefix for log filename.

    Returns:
        logging.Logger: Configured logger instance.
    """
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(save_dir, f"{prefix}_{timestamp}.log")

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

    return logging.getLogger('chemperium')


def train_cli():
    """
    CLI entry point for training Chemperium models.

    Parses command-line arguments and runs model training. Supports:
    - Standard MPNN training
    - Transfer learning
    - Embedding-based training

    Usage:
        chemperium-train --data data.csv --property logP --save_dir ./results
    """
    import torch
    from chemperium.inp import InputArguments
    from chemperium.data.load_data import DataLoader, input_checker
    from chemperium.training.run import run_training, run_transfer, run_embedding_training, run_fusion_training
    from chemperium.utils.safe_io import save_config_json

    # Check GPU availability
    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.empty_cache()
    else:
        print("No GPU available, using CPU")

    inputs = InputArguments()
    input_checker(inputs.save_dir)

    logger = setup_logging(inputs.save_dir, "train")
    logger.info(f"Starting Chemperium training")
    logger.info(f"Save directory: {inputs.save_dir}")
    logger.info(f"Input file: {inputs.input_file}")
    logger.info(f"Property: {inputs.property}")

    # Save configuration
    save_config_json(inputs, inputs.save_dir, None)

    if inputs.fusion:
        logger.info("Fusion training mode")
        logger.info(f"Fusion type: {inputs.fusion_type}")
        logger.info(f"Embedding dir: {inputs.embedding_dir}")
        logger.info(f"Text embedding file: {inputs.text_embedding_file}")
        if hasattr(inputs, 'hpo_dir') and inputs.hpo_dir:
            logger.info(f"HPO dir: {inputs.hpo_dir}")
        run_fusion_training(inputs)
    elif inputs.embedding:
        logger.info("Embedding-based training mode")
        logger.info(f"Embedding dir: {inputs.embedding_dir}")
        if hasattr(inputs, 'hpo_dir') and inputs.hpo_dir:
            logger.info(f"HPO dir: {inputs.hpo_dir}")
        run_embedding_training(inputs)
    elif inputs.transfer:
        logger.info("Transfer learning mode")
        logger.info(f"Transfer file: {inputs.transfer_file}")
        dl_large = DataLoader(inputs)
        run_transfer(dl_large, inputs)
    else:
        logger.info("Standard training mode")
        dl = DataLoader(inputs)
        pretrained = None
        if getattr(inputs, "init_dir", None):
            from chemperium.training.run import load_init_models
            pretrained = load_init_models(inputs.init_dir, dl, inputs)
        run_training(dl, inputs, pretrained_models=pretrained)

    logger.info("Training completed successfully")
    print(f"\nFINISHED! Results saved in {inputs.save_dir}")


def test_cli():
    """
    CLI entry point for testing Chemperium models.

    Loads pretrained models and evaluates on test data.

    Usage:
        chemperium-test --save_dir ./model --test_data test.csv
    """
    import pandas as pd
    from chemperium.inp import InputArguments
    from chemperium.data.load_data import DataLoader
    from chemperium.data.load_test_data import read_csv, load_models
    from chemperium.data.parse_csv import df_from_csv
    from chemperium.training.run import test_external_dataset

    inp = InputArguments(training_type="test")

    print(f"Loading models from: {inp.save_dir}")
    print(f"Test file: {inp.test_file}")

    # The model configuration says whether the model is 2D or 3D and which fingerprint it uses,
    # so load it before reading the molecules
    models, scaler = load_models(inp)
    if inp.fingerprint is not None and inp.include_3d:
        # Fingerprints from a geometry (RDF, GauL-HDAD): a table with headers, read as at training time
        df = df_from_csv(inp.test_file, inp.include_3d, inp.ff_3d, inp.smiles_column)
    elif inp.fingerprint is not None:
        # Fingerprint/LLM models need the full CSV with all columns
        df = pd.read_csv(inp.test_file)
    else:
        df = read_csv(inp)
    dl_test = DataLoader(input_pars=inp, transfer=False, test=True, df=df)
    dl_test.scaler = scaler

    test_external_dataset(models, scaler, inp, dl_test)

    print(f"\nFINISHED! Results saved in {inp.save_dir}")


def hpo_cli():
    """
    CLI entry point for hyperparameter optimization.

    Runs Bayesian optimization using Optuna to find optimal model
    hyperparameters with cross-validation.

    Usage:
        chemperium-hpo --hpo --data data.csv --property active --task_type binary
    """
    from chemperium.inp import InputArguments
    from chemperium.training.hpo import run_optimization, generate_training_command

    inp = InputArguments(training_type="train")

    if not inp.hpo:
        print("=" * 70)
        print("CHEMPERIUM HYPERPARAMETER OPTIMIZATION")
        print("=" * 70)
        print("\nError: --hpo flag must be set to run hyperparameter optimization")
        print("\nUsage:")
        print("  chemperium-hpo --hpo --data <file> --property <prop> [options]")
        print("\nRequired arguments:")
        print("  --hpo                  Enable HPO mode")
        print("  --data <file>          Path to training CSV file")
        print("  --property <prop>      Target property column name")
        print("\nTask type (default: binary):")
        print("  --task_type <type>     One of: binary, multiclass, multilabel, regression")
        print("\nModel type:")
        print("  --2d                   Use 2D MPNN (recommended for most cases)")
        print("  --3d                   Use 3D MPNN (requires 3D coordinates)")
        print("  --fingerprint <type>   Use fingerprint FFN: morgan, maccs, rdf, hdad")
        print("                         (morgan and maccs need no geometry: add --2d)")
        print("  --embedding            Use pretrained MPNN embeddings")
        print("  --embedding_dir <dir>  Path to pretrained MPNN for embeddings")
        print("\nAdvanced model options (for fine-grained control):")
        print("  --topology             Disable 3D features")
        print("  --simple               Use simple atom/bond features")
        print("  --mean_readout         Use mean readout in MPNN")
        print("  --rdf                  Use radial distribution functions (3D)")
        print("  --mfd                  Use molecular feature descriptors (3D)")
        print("\nOptional arguments:")
        print("  --save_dir <dir>       Output directory (default: Results)")
        print("  --n_trials <n>         Number of optimization trials (default: 100)")
        print("  --n_folds <n>          Number of CV folds (default: 5)")
        print("  --optimize_metric <m>  Metric to optimize")
        print("  --epochs <n>           Max epochs per fold (default: 700)")
        print("  --patience <n>         Early stopping patience (default: 75)")
        print("\nExamples:")
        print("  # Binary classification with 2D MPNN")
        print("  chemperium-hpo --hpo --data data.csv --property active \\")
        print("      --task_type binary --2d")
        print("\n  # Regression with 3D MPNN")
        print("  chemperium-hpo --hpo --data data.csv --property logP \\")
        print("      --task_type regression --3d")
        print("\n  # Morgan fingerprint model")
        print("  chemperium-hpo --hpo --data data.csv --property active \\")
        print("      --task_type binary --fingerprint morgan --2d")
        print("\nThe run ends by printing the chemperium-train command for the best trial.")
        return

    print("=" * 70)
    print("CHEMPERIUM HYPERPARAMETER OPTIMIZATION")
    print("=" * 70)
    print(f"\nData file: {inp.input_file}")
    print(f"Property: {inp.property}")
    print(f"Task type: {inp.task_type}")
    print(f"Save directory: {inp.save_dir}")

    study = run_optimization(inp)

    print("\n" + "=" * 70)
    print("RECOMMENDED TRAINING COMMAND")
    print("=" * 70)
    print(generate_training_command(study.best_params, inp))

    print(f"\nHPO FINISHED! Results saved in {inp.save_dir}")


def distill_cli():
    """CLI entry point for training distillation models.

    Trains an MPNN to predict SentenceTransformer embeddings directly
    from molecular graphs, eliminating the LLM at inference time.

    Usage:
        chemperium-distill --distill --data train.csv --property logP \
            --save_dir ./distill --text_encoder_model all-MiniLM-L6-v2 \
            --description_column llm_description --2d --epochs 300

        # With HPO results:
        chemperium-distill --distill --data train.csv --property logP \
            --save_dir ./distill --distill_hpo_dir ./distill_hpo --2d

        # Ensemble:
        chemperium-distill --distill --data train.csv --property logP \
            --save_dir ./distill --2d --ensemble --folds 10
    """
    import torch
    from chemperium.inp import InputArguments
    from chemperium.training.distill import run_distillation_training

    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.empty_cache()
    else:
        print("No GPU available, using CPU")

    inputs = InputArguments()

    # Allow --distill_data as alias for --data
    if inputs.distill_data is not None:
        inputs.input_file = inputs.distill_data

    logger = setup_logging(inputs.save_dir, "distill")
    logger.info("Starting distillation training")
    logger.info(f"Input file: {inputs.input_file}")
    logger.info(f"Text encoder: {inputs.text_encoder_model}")
    logger.info(f"Save directory: {inputs.save_dir}")

    print("=" * 70)
    print("CHEMPERIUM TEXT EMBEDDING DISTILLATION")
    print("=" * 70)
    print(f"\nData file: {inputs.input_file}")
    print(f"Text encoder: {inputs.text_encoder_model}")
    print(f"Description column: {inputs.description_column}")
    print(f"Cosine weight: {inputs.cosine_weight}")
    print(f"Ensemble: {inputs.ensemble} (folds: {inputs.outer_folds})")
    print(f"Save directory: {inputs.save_dir}")

    run_distillation_training(inputs)

    logger.info("Distillation training completed")
    print(f"\nFINISHED! Distillation model saved in {inputs.save_dir}")


def distill_hpo_cli():
    """CLI entry point for distillation hyperparameter optimization.

    Runs Bayesian optimization using Optuna to find optimal distillation
    MPNN architecture. Optimizes cosine similarity with cross-validation.

    Usage:
        chemperium-distill-hpo --hpo --data train.csv --property logP \
            --save_dir ./distill_hpo --text_encoder_model all-MiniLM-L6-v2 \
            --description_column llm_description --2d \
            --n_trials 50 --n_folds 5 --epochs 30 --patience 10
    """
    import torch
    from chemperium.inp import InputArguments
    from chemperium.training.distill import run_distillation_hpo

    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.empty_cache()
    else:
        print("No GPU available, using CPU")

    inputs = InputArguments()

    # Allow --distill_data as alias for --data
    if inputs.distill_data is not None:
        inputs.input_file = inputs.distill_data

    logger = setup_logging(inputs.save_dir, "distill_hpo")
    logger.info("Starting distillation HPO")

    print("=" * 70)
    print("CHEMPERIUM DISTILLATION HPO")
    print("=" * 70)
    print(f"\nData file: {inputs.input_file}")
    print(f"Text encoder: {inputs.text_encoder_model}")
    print(f"Trials: {inputs.n_trials}, Folds: {inputs.n_folds}")
    print(f"Save directory: {inputs.save_dir}")

    study = run_distillation_hpo(inputs)

    logger.info("Distillation HPO completed")
    print(f"\nFINISHED! HPO results saved in {inputs.save_dir}")


def oof_cli():
    """CLI entry point for out-of-fold predictions and thresholds of existing ensembles.

    Recomputes ``oof_predictions.csv`` and ``oof_threshold.json`` for ensembles trained with
    ``chemperium-train`` (standard or transfer mode), e.g. by an older chemperium version. Each member is
    predicted on its own validation fold; the reconstruction is checked against ``validation_preds.csv``.
    Fusion ensembles write these files during training.

    Usage:
        chemperium-oof --save_dir ./results/model_dir [./other_dir ...] --metric mcc
    """
    import argparse

    from chemperium.training.oof import oof_from_model_dir

    parser = argparse.ArgumentParser(description="Out-of-fold predictions and threshold for ensembles")
    parser.add_argument("--save_dir", nargs="+", required=True, help="Ensemble directories")
    parser.add_argument("--metric", default="mcc", help="Metric maximised to choose the threshold")
    parser.add_argument("--no_check", action="store_true",
                        help="Skip reproducing validation_preds.csv before computing out-of-fold predictions")
    parser.add_argument("--out_dir", default=None,
                        help="Write the OOF files here instead of into --save_dir (one --save_dir only)")
    args = parser.parse_args()
    if args.out_dir and len(args.save_dir) > 1:
        parser.error("--out_dir needs a single --save_dir")

    for save_dir in args.save_dir:
        record = oof_from_model_dir(save_dir, metric=args.metric, check=not args.no_check, out_dir=args.out_dir)
        print(f"{save_dir}: threshold {record['optimal_threshold_oof']:.3f} "
              f"({args.metric} {record['metric_value_oof']:.3f}, n={record['n_oof']}"
              + (f", check max |diff| {record['check_max_abs_diff']:.1e}" if "check_max_abs_diff" in record else "")
              + ")")


def predict_cli():
    """CLI entry point for unified model prediction.

    Auto-detects the model architecture from config files and runs inference.
    Works with standard MPNN/FFN, distillation, fusion and embedding models.

    Usage:
        chemperium-predict --model_dir ./my_model --smiles "CCO" "c1ccccc1"
        chemperium-predict --model_dir ./my_model --smiles_file test.csv
        chemperium-predict --model_dir ./my_model --smiles_file test.csv --output preds.csv
    """
    import argparse

    import numpy as np
    import pandas as pd

    from chemperium.training.unified_predict import Predictor, detect_model_type

    parser = argparse.ArgumentParser(
        prog="chemperium-predict",
        description="Unified inference for any Chemperium model.",
    )
    parser.add_argument(
        "--model_dir", required=True,
        help="Path to saved model directory",
    )
    parser.add_argument(
        "--smiles", nargs="+",
        help="One or more SMILES strings",
    )
    parser.add_argument(
        "--smiles_file",
        help="CSV file containing SMILES (reads first column by default)",
    )
    parser.add_argument(
        "--smiles_column", default=None,
        help="Column name for SMILES in the CSV file",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output CSV path (default: <model_dir>/predictions.csv)",
    )
    parser.add_argument(
        "--batch_size", type=int, default=64,
        help="Batch size for inference (default: 64)",
    )
    parser.add_argument(
        "--device", default=None,
        help="Torch device: cuda, cpu, or auto (default: auto)",
    )
    parser.add_argument(
        "--model_type", default=None,
        choices=["standard", "distillation", "fusion", "embedding"],
        help="Override auto-detection of model architecture",
    )
    parser.add_argument(
        "--mpnn_dir", default=None,
        help="Path to MPNN model directory (fusion models only)",
    )
    parser.add_argument(
        "--distill_model_dir", default=None,
        help="Path to distilled model directory (fusion models only)",
    )

    args = parser.parse_args()

    # Validate input
    if args.smiles is None and args.smiles_file is None:
        parser.error("At least one of --smiles or --smiles_file is required")

    # Read SMILES
    if args.smiles_file is not None:
        df_in = pd.read_csv(args.smiles_file)
        if args.smiles_column is not None:
            smiles = df_in[args.smiles_column].tolist()
        else:
            # Use first column
            smiles = df_in.iloc[:, 0].tolist()
    else:
        smiles = args.smiles

    # Detect and report
    detected = args.model_type or detect_model_type(args.model_dir)
    print("=" * 60)
    print("CHEMPERIUM PREDICT")
    print("=" * 60)
    print(f"\nModel directory: {args.model_dir}")
    print(f"Architecture:    {detected}")
    print(f"Input molecules: {len(smiles)}")

    # Load and predict
    predictor = Predictor(
        args.model_dir,
        device=args.device,
        model_type=args.model_type,
        mpnn_dir=args.mpnn_dir,
        distill_model_dir=args.distill_model_dir,
    )
    result = predictor.predict(
        smiles,
        batch_size=args.batch_size,
    )

    # Build output DataFrame
    if "dataframe" in result:
        df_out = result["dataframe"]
    else:
        df_out = pd.DataFrame({"smiles": result["smiles"]})
        predictions = result["predictions"]
        if predictions is not None and len(predictions) > 0:
            if predictions.ndim == 1:
                col_name = "prediction"
                if predictor.property_names and len(predictor.property_names) == 1:
                    col_name = f"{predictor.property_names[0]}_prediction"
                df_out[col_name] = predictions
            else:
                names = predictor.property_names or [
                    f"prop_{i}" for i in range(predictions.shape[1])
                ]
                for j, name in enumerate(names):
                    df_out[f"{name}_prediction"] = predictions[:, j]
        uncertainty = result.get("uncertainty")
        if uncertainty is not None and len(uncertainty) > 0:
            if isinstance(uncertainty, np.ndarray) and uncertainty.ndim == 1:
                df_out["uncertainty"] = uncertainty
            elif isinstance(uncertainty, np.ndarray) and uncertainty.ndim == 2:
                names = predictor.property_names or [
                    f"prop_{i}" for i in range(uncertainty.shape[1])
                ]
                for j, name in enumerate(names):
                    df_out[f"{name}_uncertainty"] = uncertainty[:, j]

    # Save
    output_path = args.output or os.path.join(args.model_dir, "predictions.csv")
    df_out.to_csv(output_path, index=False)
    print(f"\nPredictions saved to {output_path}")
    print(f"FINISHED! {len(df_out)} predictions written.")


def representation_cli() -> None:
    """CLI entry point for unified representation extraction.

    Auto-detects the model architecture and extracts a named intermediate
    activation (readout, a specific FC layer, penultimate, fused head, text
    embedding, …). Works across standard MPNN/FFN, distillation,
    fusion, and embedding models.

    Usage::

        chemperium-representation --model_dir ./my_model --smiles "CCO" \\
            --layer penultimate --output embeddings.npz

        chemperium-representation --model_dir ./my_model \\
            --smiles_file test.csv --layer readout
    """
    import argparse

    import numpy as np
    import pandas as pd

    from chemperium.training.unified_predict import detect_model_type
    from chemperium.training.unified_represent import UnifiedRepresentation

    parser = argparse.ArgumentParser(
        prog="chemperium-representation",
        description="Unified representation extraction for any Chemperium model.",
    )
    parser.add_argument("--model_dir", required=True,
                        help="Path to saved model directory")
    parser.add_argument("--smiles", nargs="+",
                        help="One or more SMILES strings")
    parser.add_argument("--smiles_file",
                        help="CSV file containing SMILES (first column by default)")
    parser.add_argument("--smiles_column", default=None,
                        help="Column name for SMILES in the CSV file")
    parser.add_argument("--layer", default="readout",
                        help="Layer name to extract (default: readout). "
                             "Use --list_layers to see available layers.")
    parser.add_argument("--fc_layer_index", type=int, default=None,
                        help="Extract a specific FC layer by 0-indexed position "
                             "(overrides --layer)")
    parser.add_argument("--list_layers", action="store_true",
                        help="List available layers for this model and exit")
    parser.add_argument("--output", default=None,
                        help="Output path. Default: "
                             "<model_dir>/representations.npz")
    parser.add_argument("--format", default="npz", choices=["npz", "csv"],
                        help="Output format (default: npz)")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for inference (default: 64)")
    parser.add_argument("--device", default=None,
                        help="Torch device: cuda, cpu, or auto (default: auto)")
    parser.add_argument("--dimension", default="2d", choices=["2d", "3d"],
                        help="Model dimension mode (standard MPNN only)")
    parser.add_argument("--model_type", default=None,
                        choices=["standard", "distillation", "fusion", "embedding"],
                        help="Override auto-detection of model architecture")
    parser.add_argument("--mpnn_dir", default=None,
                        help="Path to MPNN sub-model (fusion/embedding only)")
    parser.add_argument("--distill_model_dir", default=None,
                        help="Path to distilled sub-model (fusion only)")

    args = parser.parse_args()

    detected = args.model_type or detect_model_type(args.model_dir)
    print("=" * 60)
    print("CHEMPERIUM REPRESENTATION")
    print("=" * 60)
    print(f"\nModel directory: {args.model_dir}")
    print(f"Architecture:    {detected}")

    rep = UnifiedRepresentation(
        args.model_dir,
        dimension=args.dimension,
        device=args.device,
        model_type=args.model_type,
        mpnn_dir=args.mpnn_dir,
        distill_model_dir=args.distill_model_dir,
    )

    if args.list_layers:
        info = rep.get_layer_info()
        print("\nAvailable layers:")
        for name, dim in sorted(info.items()):
            print(f"  {name:<20s} dim={dim}")
        return

    if args.smiles is None and args.smiles_file is None:
        parser.error("At least one of --smiles or --smiles_file is required "
                     "(or pass --list_layers)")

    if args.smiles_file is not None:
        df_in = pd.read_csv(args.smiles_file)
        if args.smiles_column is not None:
            smiles = df_in[args.smiles_column].tolist()
        else:
            smiles = df_in.iloc[:, 0].tolist()
    else:
        smiles = args.smiles

    print(f"Layer:           {args.layer}"
          + (f" (fc_index={args.fc_layer_index})"
             if args.fc_layer_index is not None else ""))
    print(f"Input molecules: {len(smiles)}")

    parsed_smiles, embeddings = rep.predict(
        smiles,
        layer=args.layer,
        fc_layer_index=args.fc_layer_index,
        batch_size=args.batch_size,
    )

    print(f"Output shape:    {embeddings.shape}")

    output_path = args.output or os.path.join(
        args.model_dir,
        f"representations.{args.format}",
    )

    if args.format == "npz":
        np.savez(
            output_path,
            smiles=np.array(parsed_smiles, dtype=object),
            embeddings=embeddings.astype(np.float32),
            layer=np.array(args.layer, dtype=object),
            model_type=np.array(detected, dtype=object),
        )
    else:  # csv
        cols = {"smiles": parsed_smiles}
        for j in range(embeddings.shape[1]):
            cols[f"dim_{j}"] = embeddings[:, j]
        pd.DataFrame(cols).to_csv(output_path, index=False)

    print(f"\nRepresentations saved to {output_path}")
    print(f"FINISHED! {len(parsed_smiles)} rows written.")

"""Input argument parsing and configuration for Chemperium.

This module provides command-line argument parsing and configuration classes
for training, testing, and hyperparameter optimization of molecular property
prediction models.
"""

import argparse
import os.path as path

# Short name → HuggingFace model ID mapping for text encoders
TEXT_ENCODER_MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "e5-large": "intfloat/e5-large-v2",
    "gte-base": "thenlper/gte-base",
    "nomic": "nomic-ai/nomic-embed-text-v1",
    "modernbert": "nomic-ai/modernbert-embed-base",
    "matscibert": "m3rg-iitd/matscibert",
    "chemberta": "DeepChem/ChemBERTa-77M-MTR",
    "qwen3": "Qwen/Qwen3-Embedding-0.6B",
}


class ArgParser:
    """Command-line argument parser for Chemperium.

    Defines all available command-line arguments for training, testing,
    hyperparameter optimization, and model configuration.

    Attributes:
        parser (argparse.ArgumentParser): The argument parser instance.
    """

    def __init__(self) -> None:
        """Initialize the underlying :class:`argparse.ArgumentParser`.

        All Chemperium CLI flags are registered here, so constructing
        ``ArgParser()`` is sufficient to expose the full command-line
        interface via ``self.parser``.
        """
        self.parser = argparse.ArgumentParser(description="Train the 3D MPNN")
        self.parser.add_argument("--save_dir", type=str, help="Folder to store results", default="Results")
        self.parser.add_argument("--property", type=str, help="Target property/ies", default="magic-property")
        self.parser.add_argument("--data", type=str, help="Choose dataset", default="../../test_data/test_example.csv")
        self.parser.add_argument("--gmm_file", type=str, default=None,
                                 help="GauL-HDAD: reuse the Gaussian mixtures in this gmm_dictionary.json "
                                      "(default: fit them on the training data)")
        self.parser.add_argument("--fingerprint", type=str, help="Use non-learned representation")
        self.parser.add_argument("--fingerprint_file", type=str, default=None,
                                 help="Path to NPZ with precomputed feature vectors keyed by SMILES "
                                      "(used by --fingerprint precomputed).")
        self.parser.add_argument("--text_encoder_model", type=str, default="all-MiniLM-L6-v2",
                                 help="Sentence transformer model for text embeddings")
        self.parser.add_argument("--description_column", type=str, default="llm_description",
                                 help="CSV column containing one text description per molecule")
        self.parser.add_argument("--smiles_column", type=str, default="isosmiles",
                                 help="CSV column containing SMILES strings")

        self.parser.add_argument("--test_data", type=str,
                                 help="External test data. chemperium-train predicts it after training")
        self.parser.add_argument("--transfer_data", type=str, help="Choose transfer data")
        self.parser.add_argument("--transfer_property", type=str, help="Choose property to be predicted")
        self.parser.add_argument("--activation", type=str, default="linear",
                                 help="No effect: the output activation follows from --task_type")
        self.parser.add_argument("--hidden_activation", type=str, help="Choose hidden activation", default="LeakyReLU")
        self.parser.add_argument("--message_activation", type=str, help="Choose message activation", default="ReLU")

        self.parser.add_argument("--batch", type=int, help="Choose batch size", default=128)
        self.parser.add_argument("--transfer_batch", type=int, default=128,
                                 help="No effect: the transfer step uses --batch")
        self.parser.add_argument("--seed", type=int, help="Random generator seed", default=210995)
        self.parser.add_argument("--epochs", type=int, help="Maximal number of epochs", default=700)
        self.parser.add_argument("--patience", type=int, help="Choose patience", default=75)
        self.parser.add_argument("--transfer_patience", type=int,
                                 help="Choose patience for transferred model", default=30)
        self.parser.add_argument("--depth", type=int, help="Message-passing radius", default=6)
        self.parser.add_argument("--folds", type=int, help="Number of folds for ensemble", default=1)
        self.parser.add_argument("--num_layers", type=int, help="Choose number of hidden layers", default=5)
        self.parser.add_argument("--hidden_size", type=int,
                                 help="Choose number of neurons per hidden layer", default=500)
        self.parser.add_argument("--hidden_message", type=int,
                                 help="Choose number of neurons per hidden bond representation", default=512)
        self.parser.add_argument("--representation_size", type=int,
                                 help="Choose size of learned representation", default=256)
        self.parser.add_argument("--init_lr", type=float, help="Choose initial learning rate", default=1.0e-4)
        self.parser.add_argument("--decay", type=float, help="Choose decay rate", default=0.95)
        self.parser.add_argument("--decay_steps", type=int, help="Choose decay steps", default=10000)
        self.parser.add_argument("--dropout", type=float, help="Choose dropout rate", default=0.0)
        self.parser.add_argument("--l2", type=float, help="Choose L2 regularization value", default=0.0)
        self.parser.add_argument("--batch_normalization", action='store_true', help="Add batch normalization layer")
        self.parser.add_argument("--clip", type=float, help="Choose gradient clipping value", default=0.1)
        self.parser.add_argument("--cutoff", type=float, help="Choose cutoff distance", default=None)
        self.parser.add_argument("--max_bond_pairs", type=int, default=250,
                                 help="3D graphs: skip a molecule with more directed atom pairs within the cutoff")
        self.parser.add_argument("--ratio", type=float, help="Choose train:val:test ratio", default=None, nargs="+")

        self.parser.add_argument("--ensemble", action='store_true', help="Train ensemble")
        self.parser.add_argument("--ff", action='store_true', help="Generate 3D geometries via MMFF94")
        self.parser.add_argument("--masked", action='store_true', help="Add output mask")
        self.parser.add_argument("--no_class_weight", action='store_true',
                                 help="Disable per-label class weighting for multilabel classification")
        self.parser.add_argument("--monotonic", action='store_true',
                                 help="Add monotonic penalty across output columns")
        self.parser.add_argument("--monotonic_weight", type=float, default=1.0,
                                 help="Weight for monotonic penalty (default: 1.0)")
        self.parser.add_argument("--rdf", action='store_true', help="Use RDF in representation")
        self.parser.add_argument("--cdf", action='store_true', help="No effect")
        self.parser.add_argument("--mfd", action='store_true', help="Use MFD in representation")
        self.parser.add_argument("--no_bias", action='store_false', help="Do not use bias")
        self.parser.add_argument("--simple", action='store_true', help="Use simple features in representation")
        self.parser.add_argument("--charge", action='store_true', help="No effect")
        self.parser.add_argument("--no_hydrogens", action='store_true', help="Remove hydrogens in 3D graph")
        self.parser.add_argument("--mean_readout", action='store_true', help="Use mean readout function else sum")
        self.parser.add_argument("--topology", action='store_false', help="Only use 2D information")

        # Convenience flags for 2D/3D mode
        self.parser.add_argument("--2d", dest="mode_2d", action='store_true',
                                 help="Use 2D MPNN mode (sets --topology --simple --mean_readout)")
        self.parser.add_argument("--3d", dest="mode_3d", action='store_true',
                                 help="Use 3D MPNN mode (sets --rdf --mfd --mean_readout)")
        self.parser.add_argument("--no_scaler", action='store_false',
                                 help="Do not scale the targets to [0, 1] (multiclass targets are never scaled)")
        self.parser.add_argument("--save_dl", action='store_true', help="Save DataLoader for later in .pkl file")
        self.parser.add_argument("--test", action='store_true', help="Test external dataset")
        self.parser.add_argument("--transfer", action='store_true', help="Perform transfer learning")
        self.parser.add_argument("--locked_transfer", action='store_true',
                                 help="No effect: --transfer always keeps message passing and readout frozen")
        self.parser.add_argument("--init_dir", type=str, default=None,
                                 help="Start the MPNN(s) from the weights of a pretrained model directory (a distilled "
                                      "student with distill_config.json, or a chemperium MPNN with model_config.json); "
                                      "the pretrained architecture is used and the output layer is rebuilt for the task. "
                                      "Early stopping then uses --transfer_patience.")
        self.parser.add_argument("--init_freeze", type=str, default="none", choices=["none", "mpnn"],
                                 help="With --init_dir: 'mpnn' freezes message passing and readout, "
                                      "'none' fine-tunes all weights")
        self.parser.add_argument("--store_models", action='store_true', help="Store trained ANNs")

        self.parser.add_argument("--distances", action='store_true',
                                 help="Interatomic distances in GauL-HDAD. Without --distances, --angles and "
                                      "--dihedrals, all three are used")
        self.parser.add_argument("--angles", action='store_true', help="Bond angles in GauL-HDAD")
        self.parser.add_argument("--dihedrals", action='store_true', help="Dihedral angles in GauL-HDAD")
        self.parser.add_argument("--radicals", action='store_true', help="Add radicals in GauL-HDAD")
        self.parser.add_argument("--carbenium", action='store_true', help="Add carbenium in GauL-HDAD")
        self.parser.add_argument("--plot_gmm", action='store_true', help="Plot GMM in GauL-HDAD")
        self.parser.add_argument("--plot_hist", action='store_true', help="Plot histograms in GauL-HDAD")
        self.parser.add_argument("--max_iter", type=int, help="Max number of GMM iterations in GauL-HDAD", default=100)
        self.parser.add_argument("--tol", type=float, help="GMM toleration in GauL-HDAD", default=1e-4)

        self.parser.add_argument("--embedding", action='store_true', help="Use embedding-based transfer learning")
        self.parser.add_argument("--embedding_dir", type=str, help="Directory with pretrained MPNN for embeddings")
        self.parser.add_argument("--embedding_layer", type=str, default="readout",
                                 help="MPNN layer for embeddings: readout, penultimate, all")
        self.parser.add_argument("--hpo_dir", type=str, help="Directory with HPO results (best_params.json)")

        # Fusion model arguments
        self.parser.add_argument("--fusion", action='store_true', help="Enable fusion mode (MPNN + text embeddings)")
        self.parser.add_argument("--fusion_type", type=str, default="concat",
                                 choices=["concat", "cross_attention"],
                                 help="Fusion architecture: concat or cross_attention")
        self.parser.add_argument("--text_embedding_file", type=str,
                                 help="Path to pre-computed text embeddings .npy file")
        self.parser.add_argument("--shuffle_text", action='store_true',
                                 help="Ablation control: shuffle text embeddings randomly")
        self.parser.add_argument("--projection_dim", type=int, default=128,
                                 help="Projection dimension for fusion model")
        self.parser.add_argument("--num_heads", type=int, default=4,
                                 help="Number of attention heads for cross-attention fusion")

        # HPO-specific arguments
        self.parser.add_argument("--hpo", action='store_true', help="Run hyperparameter optimization")
        self.parser.add_argument("--task_type", type=str, default="binary",
                                 choices=["binary", "multiclass", "multilabel", "regression"],
                                 help="Type of prediction task")
        self.parser.add_argument("--n_trials", type=int, default=100,
                                 help="Number of HPO trials")
        self.parser.add_argument("--n_folds", type=int, default=5,
                                 help="Number of cross-validation folds for HPO")
        self.parser.add_argument("--study_name", type=str, default="chemperium_hpo",
                                 help="Name for the Optuna study")
        self.parser.add_argument("--optimize_metric", type=str, default=None,
                                 help="Metric to optimize (default depends on task type)")
        self.parser.add_argument("--n_startup_trials", type=int, default=10,
                                 help="Random trials before Bayesian optimization")
        self.parser.add_argument("--n_jobs", type=int, default=1,
                                 help="Number of parallel jobs for HPO")
        self.parser.add_argument("--resume_study", action='store_true',
                                 help="Resume from existing Optuna study")
        self.parser.add_argument("--num_classes", type=int, default=None,
                                 help="Number of classes for multiclass classification")

        # Distillation arguments
        self.parser.add_argument("--distill", action='store_true',
                                 help="Enable distillation mode (train MPNN to predict text embeddings)")
        self.parser.add_argument("--distill_data", type=str, default=None,
                                 help="Training CSV for distillation (with description column)")
        self.parser.add_argument("--cosine_weight", type=float, default=0.1,
                                 help="Weight for cosine similarity loss in distillation (0 = MSE only)")
        self.parser.add_argument("--distill_model_dir", type=str, default=None,
                                 help="Path to trained distillation model (for prediction/fusion inference)")
        self.parser.add_argument("--distill_hpo_dir", type=str, default=None,
                                 help="HPO results directory for distillation")

        # Weights & Biases logging
        self.parser.add_argument("--wandb", action='store_true',
                                 help="Enable Weights & Biases logging for training runs")
        self.parser.add_argument("--wandb_project", type=str, default="chemperium",
                                 help="W&B project name (default: chemperium)")
        self.parser.add_argument("--wandb_entity", type=str, default=None,
                                 help="W&B entity (team or user); None uses personal account")
        self.parser.add_argument("--wandb_run_name", type=str, default=None,
                                 help="W&B run name (default: derived from save_dir)")
        self.parser.add_argument("--wandb_tags", type=str, nargs="+", default=None,
                                 help="W&B tags for the run (space-separated)")


class InputArguments:
    """Configuration container for Chemperium training and inference.

    Parses command-line arguments and stores all configuration parameters
    for model architecture, training, features, and hyperparameter optimization.

    Args:
        training_type: Either "train" or "test" mode. Defaults to "train".

    Attributes:
        fingerprint: Fingerprint type (None for MPNN, or "morgan", "rdf", etc.).
        property: List of target property names.
        batch_size: Training batch size.
        max_epochs: Maximum training epochs.
        patience: Early stopping patience.
        hidden_size: Hidden layer size.
        num_layers: Number of hidden layers.
        depth: Message passing depth (MPNN only).
        include_3d: Whether to use 3D coordinates.
        ensemble: Whether to train ensemble models.
        hpo: Whether to run hyperparameter optimization.
    """

    # Default values for all attributes, used by from_dict()
    _DEFAULTS: dict = {
        "save_dl": False,
        "data_type": "molecules",
        "training_type": "train",
        "transfer": False,
        "test": False,
        "locked_transfer": True,
        "init_dir": None,
        "init_freeze": "none",
        "store_models": False,
        "gmm_file": None,
        "input_file": None,
        "transfer_file": None,
        "test_file": None,
        "save_dir": "Results",
        "property": ["magic-property"],
        "transfer_property": None,
        "fingerprint": None,
        "fingerprint_file": None,
        "text_encoder_model": "sentence-transformers/all-MiniLM-L6-v2",
        "description_column": "llm_description",
        "smiles_column": "isosmiles",
        "ff_3d": False,
        "processors": 10,
        "seed": 210995,
        "scaler": True,
        "include_3d": False,
        "charge": False,
        "rdf": False,
        "cdf": False,
        "mfd": False,
        "simple_features": True,
        "no_hydrogens": False,
        "mean_readout": True,
        "num_layers": 5,
        "hidden_size": 500,
        "hidden_activation": "LeakyReLU",
        "message_activation": "ReLU",
        "activation": "linear",
        "dropout": 0.0,
        "batch_normalization": False,
        "l2": 0.0,
        "bias": True,
        "max_epochs": 700,
        "patience": 75,
        "transfer_patience": 30,
        "batch_size": 128,
        "transfer_batch": 128,
        "ratio": (0.8, 0.1, 0.1),
        "init_lr": 1.0e-4,
        "clipvalue": 0.1,
        "decay_rate": 0.95,
        "decay_steps": 10000,
        "cutoff": None,
        "max_bond_pairs": 250,
        "hidden_message": 512,
        "depth": 6,
        "representation_size": 256,
        "ensemble": False,
        "outer_folds": 1,
        "inner_folds": 9,
        "masked": False,
        "no_class_weight": False,
        "monotonic": False,
        "monotonic_weight": 1.0,
        "embedding": False,
        "embedding_dir": None,
        "embedding_layer": "readout",
        "hpo_dir": None,
        "fusion": False,
        "fusion_type": "concat",
        "text_embedding_file": None,
        "shuffle_text": False,
        "projection_dim": 128,
        "num_heads": 4,
        "distances": False,
        "angles": False,
        "dihedrals": False,
        "tol": 1e-4,
        "max_iter": 100,
        "plot_gmm": False,
        "plot_hist": False,
        "radicals": False,
        "carbenium": False,
        "hpo": False,
        "task_type": "binary",
        "n_trials": 100,
        "n_folds": 5,
        "study_name": "chemperium_hpo",
        "optimize_metric": None,
        "n_startup_trials": 10,
        "n_jobs": 1,
        "resume_study": False,
        "num_classes": None,
        "distill": False,
        "distill_data": None,
        "cosine_weight": 0.1,
        "distill_model_dir": None,
        "distill_hpo_dir": None,
        "wandb": False,
        "wandb_project": "chemperium",
        "wandb_entity": None,
        "wandb_run_name": None,
        "wandb_tags": None,
        "color_1": "#0F4C81",
        "color_2": "#EA733D",
        "color_3": "#D01C1F",
        "font": "Arial",
        "font_size": 24,
    }

    @classmethod
    def from_dict(cls, config: dict) -> "InputArguments":
        """Create InputArguments from a dictionary without CLI parsing.

        Initializes all attributes to their defaults, then overrides with
        values from ``config``. This is the recommended way to create
        InputArguments programmatically (e.g., from distillation scripts
        or the Python API).

        Args:
            config: Dictionary of parameter overrides. Keys should match
                attribute names (e.g., "input_file", "property", "depth").

        Returns:
            A fully initialized InputArguments instance.

        Example:
            >>> inp = InputArguments.from_dict({
            ...     "input_file": "data.csv",
            ...     "property": ["logP"],
            ...     "save_dir": "./output",
            ...     "include_3d": False,
            ... })
        """
        instance = cls.__new__(cls)
        instance.dir = path.abspath(path.join("__file__", "../../.."))

        # Apply all defaults
        for key, value in cls._DEFAULTS.items():
            setattr(instance, key, value)

        # Override with user config
        for key, value in config.items():
            setattr(instance, key, value)

        # Resolve text encoder model short names
        instance.text_encoder_model = TEXT_ENCODER_MODELS.get(
            instance.text_encoder_model, instance.text_encoder_model
        )

        # Default transfer_property to property if not set
        if instance.transfer_property is None:
            instance.transfer_property = instance.property

        instance._default_hdad_channels()
        return instance

    def _default_hdad_channels(self) -> None:
        """GauL-HDAD with no channel chosen uses distances, angles and dihedrals."""
        if self.fingerprint == "hdad" and not (self.distances or self.angles or self.dihedrals):
            self.distances = self.angles = self.dihedrals = True

    def __init__(self, training_type: str = "train"):
        """Parse the CLI and populate every configuration attribute.

        This constructor invokes :class:`ArgParser`, which calls
        ``parse_args()`` on the active process arguments. Use
        :meth:`from_dict` instead when building an
        :class:`InputArguments` programmatically (no CLI).

        Args:
            training_type: One of ``"train"`` or ``"test"``. Controls
                whether ``input_file`` is read from ``--data`` (training)
                or left ``None`` (inference).
        """
        # Data processing
        args = ArgParser().parser.parse_args()
        self.save_dl = args.save_dl
        self.data_type = "molecules"  # molecules, reactions, mixtures
        self.training_type = training_type  # training or test
        self.transfer = args.transfer
        self.test = args.test or (training_type == "train" and args.test_data is not None)
        self.init_dir = args.init_dir
        self.init_freeze = args.init_freeze
        self.locked_transfer = True
        self.store_models = args.store_models
        self.dir = path.abspath(path.join("__file__", "../../.."))
        self.gmm_file = args.gmm_file

        if training_type == "train":
            self.input_file = args.data
        else:
            self.input_file = None

        if args.transfer_data is not None:
            self.transfer_file = args.transfer_data
        else:
            self.transfer_file = None

        if args.test_data is not None:
            self.test_file = args.test_data
        else:
            self.test_file = None

        if args.save_dir is None:
            self.save_dir = self.dir + "/Results/"
        else:
            self.save_dir = args.save_dir

        if "," in args.property:
            self.property = args.property.split(",")
        else:
            self.property = [args.property]

        if args.transfer_property is None:
            self.transfer_property = self.property
        elif "," in args.transfer_property:
            self.transfer_property = args.transfer_property.split(",")
        else:
            self.transfer_property = [args.transfer_property]

        if args.fingerprint is None:
            self.fingerprint = None
        else:
            self.fingerprint = args.fingerprint
        self.fingerprint_file = args.fingerprint_file

        self.text_encoder_model = TEXT_ENCODER_MODELS.get(
            args.text_encoder_model, args.text_encoder_model
        )
        self.description_column = args.description_column
        self.smiles_column = args.smiles_column

        self.ff_3d = args.ff
        self.processors = 10
        self.seed = args.seed
        self.scaler = args.no_scaler

        # Features
        self.include_3d = args.topology
        self.charge = args.charge
        self.rdf = args.rdf
        self.cdf = args.cdf
        self.mfd = args.mfd
        self.simple_features = args.simple
        self.no_hydrogens = args.no_hydrogens
        self.mean_readout = args.mean_readout

        # Apply convenience mode flags (--2d or --3d)
        if args.mode_2d:
            self.include_3d = False
            self.simple_features = True
            self.mean_readout = True
        elif args.mode_3d:
            self.include_3d = True
            self.rdf = True
            self.mfd = True
            self.mean_readout = True

        uses_graph = args.fingerprint is None and not args.embedding and not args.fusion
        if training_type == "train" and uses_graph and not (self.rdf or self.simple_features):
            raise ValueError(
                "No atom features selected, so the model would see every atom as empty. "
                "Add --2d (molecular graph from SMILES) or --3d (graph with 3D geometry). "
                "For fine-grained control use --simple and/or --rdf."
            )

        # Hyperparameters

        self.num_layers = args.num_layers
        self.hidden_size = args.hidden_size
        self.hidden_activation = args.hidden_activation
        self.message_activation = args.message_activation
        self.activation = args.activation
        self.dropout = args.dropout
        self.batch_normalization = args.batch_normalization
        self.l2 = args.l2
        self.bias = args.no_bias
        self.max_epochs = args.epochs  # 1000
        self.patience = args.patience
        self.transfer_patience = args.transfer_patience
        self.batch_size = args.batch
        self.transfer_batch = args.transfer_batch
        if args.ratio is None:
            self.ratio = (0.8, 0.1, 0.1)
        elif sum(args.ratio) != 1:
            raise ValueError(f"Training:validation:test ratio does not sum to 1!")
        else:
            self.ratio = tuple(args.ratio)
        self.init_lr = args.init_lr
        self.clipvalue = args.clip
        self.decay_rate = args.decay
        self.decay_steps = args.decay_steps
        self.cutoff = args.cutoff
        self.max_bond_pairs = args.max_bond_pairs
        self.hidden_message = args.hidden_message  # 512
        self.depth = args.depth
        self.representation_size = args.representation_size  # 256

        self.ensemble = args.ensemble
        self.outer_folds = args.folds
        self.inner_folds = 9
        self.masked = args.masked
        self.monotonic = args.monotonic
        self.monotonic_weight = args.monotonic_weight

        # Embedding transfer learning
        self.embedding = args.embedding
        self.embedding_dir = args.embedding_dir
        self.embedding_layer = args.embedding_layer if hasattr(args, 'embedding_layer') else "readout"
        self.hpo_dir = args.hpo_dir

        # Fusion model
        self.fusion = args.fusion
        self.fusion_type = args.fusion_type
        self.text_embedding_file = args.text_embedding_file
        self.shuffle_text = args.shuffle_text
        self.projection_dim = args.projection_dim
        self.num_heads = args.num_heads

        # GauL-HDAD
        self.distances = args.distances
        self.angles = args.angles
        self.dihedrals = args.dihedrals
        self.tol = args.tol
        self.max_iter = args.max_iter
        self.plot_gmm = args.plot_gmm
        self.plot_hist = args.plot_hist
        self.radicals = args.radicals
        self.carbenium = args.carbenium
        self._default_hdad_channels()

        # HPO settings
        self.hpo = args.hpo
        self.task_type = args.task_type
        self.n_trials = args.n_trials
        self.n_folds = args.n_folds
        self.study_name = args.study_name
        self.optimize_metric = args.optimize_metric
        self.n_startup_trials = args.n_startup_trials
        self.n_jobs = args.n_jobs
        self.resume_study = args.resume_study
        self.num_classes = args.num_classes

        # Distillation
        self.distill = args.distill
        self.distill_data = args.distill_data
        self.cosine_weight = args.cosine_weight
        self.distill_model_dir = args.distill_model_dir
        self.distill_hpo_dir = args.distill_hpo_dir

        # Weights & Biases
        self.wandb = args.wandb
        self.wandb_project = args.wandb_project
        self.wandb_entity = args.wandb_entity
        self.wandb_run_name = args.wandb_run_name
        self.wandb_tags = args.wandb_tags

        # Plotting
        self.color_1 = "#0F4C81"  # Pantone Classic Blue
        self.color_2 = "#EA733D"  # Pantone Red 032 C
        self.color_3 = "#D01C1F"  # Pantone Fiery Red
        self.font = "Arial"
        self.font_size = 24

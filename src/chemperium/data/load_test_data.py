"""Model and configuration loading utilities for inference.

Defines :class:`TestInputArguments` (a no-CLI default-configured
:class:`~chemperium.inp.InputArguments` substitute used by the pretrained
predictors) and the helper functions that load saved MPNN /
FFN models, scalers, and configuration metadata into memory for inference.
"""

import pandas as pd
import os, json
import os.path as path
from pathlib import Path
import pickle
import numpy as np
from typing import Union, List, Tuple, Dict, Any, Optional
from sklearn.preprocessing import MinMaxScaler

from rdkit import Chem
from rdkit.Chem.rdchem import Mol

from chemperium.data.parse_csv import make_3d_mol
from chemperium.inp import InputArguments
from chemperium.model.mpnn import MPNN
from chemperium.model.ffn import NeuralNetwork
from chemperium.utils.safe_io import load_file, load_config_json

import torch
import torch.nn as nn

class TestInputArguments:
    """Configuration for testing and inference with pretrained models.

    Default configuration class for model inference that doesn't require
    CLI argument parsing. Provides sensible defaults for all parameters.

    Args:
        dimension: Model dimension mode, either "2d" or "3d" (default: 3d).
            - "2d": Uses simple 2D features without 3D coordinates
            - "3d": Uses RDF, MFD, and 3D geometry features

    Attributes:
        fingerprint: Fingerprint type or None for MPNN.
        include_3d: Whether to use 3D coordinates.
        ensemble: Whether to use ensemble prediction.
        property: Target property names.
        save_dir: Directory containing trained models.
    """

    def __init__(self, dimension: Union[None, str] = None):
        """Initialize the inference configuration with default settings.

        Args:
            dimension: Model dimension mode. Either ``"2d"`` (simple 2D
                features, no 3D coordinates) or ``"3d"`` (RDF, MFD, and 3D
                geometry features). ``None`` defaults to the existing 3D
                configuration.
        """
        self.training_type = "test"  # training or test
        self.data_type = "molecules"
        self.transfer = False
        self.locked_transfer = True
        self.test = True
        self.store_models = False
        self.dir = path.abspath(path.join(path.dirname(path.abspath(__file__)), "../../.."))
        self.mean_readout = True
        self.scaler = True
        self.ensemble = True
        self.ff_3d = False
        self.no_hydrogens = False
        self.property = [""]
        self.save_dir = ""
        self.test_file = ""
        self.input_file = ""
        self.transfer_file = ""
        self.store_models = False
        self.transfer_property = [""]
        self.save_dl = False
        self.seed = 210995
        self.include_3d = True
        self.charge = False
        self.rdf = True
        self.cdf = False
        self.mfd = True
        self.simple_features = False
        self.num_layers = 5
        self.hidden_size = 256
        self.hidden_activation = "ReLU"
        self.message_activation = "swish"
        self.activation = "linear"
        self.dropout = 0.0
        self.batch_normalization = False
        self.l2 = 0.0
        self.bias = True
        self.max_epochs = 700
        self.patience = 50
        self.transfer_patience = 20
        self.batch_size = 64
        self.transfer_batch = 8
        self.ratio = (0.8, 0.1, 0.1)
        self.init_lr = 1e-3
        self.clipvalue = 0.1
        self.decay_rate = 0.95
        self.decay_steps = 10000
        self.masked = False
        self.monotonic = False
        self.monotonic_weight = 1.0
        self.cutoff = 2.1
        self.max_bond_pairs = 250
        self.hidden_message = 64
        self.depth = 5
        self.representation_size = 256
        self.outer_folds = 1
        self.gmm_file = None  # GauL-HDAD mixtures to reuse; None fits them on the training data
        self.fingerprint = None

        # Plotting
        self.color_1 = "#0F4C81"  # Pantone Classic Blue
        self.color_2 = "#EA733D"  # Pantone Red 032 C
        self.color_3 = "#D01C1F"  # Pantone Fiery Red
        self.font = "Arial"
        self.font_size = 24

        # GauL-HDAD
        self.processors = 10
        self.distances = True
        self.angles = True
        self.dihedrals = True
        self.tol = 1e-4
        self.max_iter = 100
        self.plot_gmm = False
        self.plot_hist = False
        self.radicals = True
        self.carbenium = False

        # LLM text embedding settings
        self.text_encoder_model = "all-MiniLM-L6-v2"
        self.description_column = "llm_description"
        self.smiles_column = "isosmiles"

        # Embedding and HPO settings
        self.embedding = False
        self.embedding_dir = None
        self.embedding_layer = "readout"
        self.hpo_dir = None

        # Task type settings
        self.task_type = 'regression'
        self.num_classes = None

        if dimension is not None:
            if dimension == "2d":
                self.include_3d = False
                self.simple_features = True
                self.mean_readout = True
                self.rdf = False
                self.cdf = False
                self.scaler = True
                self.ensemble = True
                self.ff_3d = False
                self.no_hydrogens = False
                self.gasteiger = False
                self.charge = False
                self.property = [""]
                self.save_dir = ""
                self.mfd = False
            else:
                self.include_3d = True
                self.simple_features = False
                self.rdf = True
                self.mfd = True
                self.cutoff = 2.1


def read_csv(inp: Union[TestInputArguments, InputArguments],
             smiles: Union[List[str], None] = None,
             xyz_list: Union[List[str], None] = None) -> pd.DataFrame:
    """
    Read CSV data or create DataFrame from SMILES and XYZ coordinates.

    This function processes molecular data from either a CSV file or directly from
    provided SMILES and XYZ strings. It handles 2D and 3D molecular representations
    and creates RDKit molecule objects with proper 3D conformations.

    Args:
        inp (Union[TestInputArguments, InputArguments]): Input configuration object
            containing settings like include_3d and test_file paths.
        smiles (Union[List[str], None], optional): List of SMILES strings. If None,
            reads from CSV file specified in inp.
        xyz_list (Union[List[str], None], optional): List of XYZ coordinate strings.
            Required when inp.include_3d is True and smiles is provided.

    Returns:
        pd.DataFrame: DataFrame with columns:
            - smiles: SMILES strings
            - xyz: XYZ coordinate strings (empty if 2D)
            - RDMol: RDKit molecule objects (only if 3D)

    Raises:
        ValueError: If xyz_list is None when 3D coordinates are required.

    Example:
        >>> inp = TestInputArguments("3d")
        >>> smiles = ["CCO", "CC(C)O"]
        >>> xyz = ["6\\nethanol\\nC 0.0 0.0 0.0\\n...", "7\\nisopropanol\\n..."]
        >>> df = read_csv(inp, smiles=smiles, xyz_list=xyz)
    """

    if smiles is None:
        csv = inp.test_file
        df_in = pd.read_csv(csv, header=None, index_col=None)
        smiles = df_in[0].tolist()
        if inp.include_3d and xyz_list is None and not inp.ff_3d:
            xyz_list = df_in[1].tolist()
        # elif inp.include_3d and xyz_list is None:
        #    raise ValueError("xyz_list cannot be None!")

    # Without coordinates, a model trained on force-field geometries (ff_3d) gets them the
    # same way at prediction time: DataLoader.get_rdmol generates them from the SMILES.
    if not inp.include_3d or (inp.ff_3d and xyz_list is None):
        df_out = pd.DataFrame({"smiles": smiles})
        df_out["xyz"] = ""
        return df_out

    data_dict = {"smiles": [],
                 "xyz": [],
                 "RDMol": []}  # type: Dict[str, List[Union[str, Mol]]]

    for i in range(len(smiles)):
        smi = smiles[i]
        if xyz_list is not None:
            xyz = xyz_list[i]
        else:
            raise ValueError("xyz_list cannot be None!")
        # The same construction as at training time (parse_csv.make_3d_mol): atoms and
        # coordinates from the XYZ block, bond orders from the SMILES. The atoms of the XYZ
        # block do not have to follow the SMILES.
        m1 = make_3d_mol(xyz, smi)
        if m1 is None:
            print(f"Molecule {smiles[i]} could not be parsed.")
            continue
        data_dict["smiles"].append(smi)
        data_dict["xyz"].append(xyz)
        data_dict["RDMol"].append(m1)

    df_out = pd.DataFrame(data_dict)
    return df_out


def remap_ffn_state_dict(state_dict: dict, model: nn.Module) -> dict:
    """
    Remap state dict keys to match the current FFN model structure.

    This function handles compatibility issues when loading saved FFN models
    by remapping layer indices to match the expected model architecture.

    Args:
        state_dict (dict): Original state dictionary from saved model.
        model (nn.Module): Target model to load the state dict into.

    Returns:
        dict: Remapped state dictionary with corrected layer indices.
    """

    new_state_dict = {}
    
    # Get the expected keys from the model
    model_keys = list(model.state_dict().keys())
    
    # Create a mapping from old indices to new indices
    old_to_new_idx = {}
    linear_layer_idx = 0
    
    # First pass: map the linear layers
    for key in sorted(state_dict.keys()):
        if key.startswith('layers.') and '.weight' in key:
            # Extract old index
            old_idx = int(key.split('.')[1])
            old_to_new_idx[old_idx] = linear_layer_idx
            linear_layer_idx += 1
    
    # Second pass: copy all parameters with new indices
    for key, value in state_dict.items():
        if key.startswith('layers.'):
            parts = key.split('.')
            old_idx = int(parts[1])
            if old_idx in old_to_new_idx:
                new_idx = old_to_new_idx[old_idx]
                new_key = f'layers.{new_idx}.{parts[2]}'
                new_state_dict[new_key] = value
        else:
            # Copy other keys as-is (like output_layer)
            new_state_dict[key] = value
    
    return new_state_dict


def remap_mpnn_state_dict(state_dict: dict) -> dict:
    """
    Remap MPNN state dict keys to match the current model structure.

    Handles backward compatibility for MPNN models saved with different
    layer naming conventions.

    Args:
        state_dict (dict): Original state dictionary from saved model.

    Returns:
        dict: Remapped state dictionary with updated key names.
    """

    mapping = {
        'message_passing.bond_input_step.bond_linear': 'message_passing.bond_input_step.W_ib',
        'message_passing.message_linear': 'message_passing.W_m',
        'message_passing.hidden_linear': 'message_passing.W_hm',
        'readout.output_linear': 'readout.W_o',
        'mfd_layer': 'mol_fc',
        'ff_layers': 'fc_layers'
    }

    new_state_dict = {}
    for key, value in state_dict.items():
        new_key = key
        for old_pattern, new_pattern in mapping.items():
            if old_pattern in key:
                new_key = key.replace(old_pattern, new_pattern)
                break
        new_state_dict[new_key] = value

    return new_state_dict


def load_pytorch_model(model_path: str, inp: Union[InputArguments, TestInputArguments],
                       config: Optional[Dict[str, Any]] = None) -> nn.Module:
    """
    Load a single PyTorch model from file.

    Supports loading from both SafeTensors (.safetensors) and pickle (.pt) formats.
    Automatically detects model type (MPNN or FFN) and creates the appropriate
    architecture with inferred parameters.

    Args:
        model_path (str): Path to the model file (.pt or .safetensors).
        inp (Union[InputArguments, TestInputArguments]): Input configuration
            containing model hyperparameters as fallbacks.

    Returns:
        nn.Module: Loaded PyTorch model (either MPNN or NeuralNetwork).

    Raises:
        ValueError: If model weights cannot be found in checkpoint.
        RuntimeError: If state dict cannot be loaded into model.

    Example:
        >>> inp = TestInputArguments()
        >>> model = load_pytorch_model("model_0.pt", inp)
    """

    # Check if SafeTensors version exists
    safetensors_path = str(Path(model_path).with_suffix('.safetensors'))
    json_path = str(Path(model_path).with_suffix('.json'))

    if os.path.exists(safetensors_path):
        # Load state dict from SafeTensors
        state_dict = load_file(safetensors_path)
    else:
        # Fallback to original pickle-based loading
        checkpoint = torch.load(model_path, map_location='cpu')

        # Extract state dict from checkpoint (keeping all the original logic)
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            elif 'model' in checkpoint:
                state_dict = checkpoint['model']
            elif any(key.endswith('.weight') or key.endswith('.bias') for key in checkpoint.keys()):
                state_dict = checkpoint
            else:
                for key, value in checkpoint.items():
                    if isinstance(value, dict) and any(
                            k.endswith('.weight') or k.endswith('.bias') for k in value.keys()):
                        state_dict = value
                        break
                else:
                    raise ValueError("Cannot find model weights in checkpoint")
        else:
            state_dict = checkpoint
            # print("Loaded raw state dict")
    
    is_mpnn = any('message_passing' in key or 'readout' in key for key in state_dict.keys())

    if config is not None and 'architecture' in config:
        arch = config['architecture']

        # Binary MPNN models are trained with a sigmoid output layer
        # (get_output_activation_by_task), but model_config.json files written by
        # chemperium <= 1.0.5 store input_args['activation'] ('linear') instead.
        # Rebuild them with the activation they were trained with, otherwise
        # predictions come back as logits.
        out_activation = arch.get('activation', inp.activation)
        if (is_mpnn and out_activation == 'linear'
                and config.get('input_args', {}).get('task_type') == 'binary'):
            out_activation = 'sigmoid'

        if is_mpnn:
            model = MPNN(
                d_atoms=arch.get('d_atoms', 100),
                d_bonds=arch.get('d_bonds', 12),
                d_out=arch.get('d_out', 1),
                hidden_message=arch.get('hidden_message', inp.hidden_message),
                representation_size=arch.get('representation_size', inp.representation_size),
                depth=arch.get('depth', inp.depth),
                hidden_size=arch.get('hidden_size', inp.hidden_size),
                layers=arch.get('layers', inp.num_layers),
                include_3d=arch.get('include_3d', inp.include_3d),
                mean_readout=arch.get('mean_readout', inp.mean_readout),
                mfd=arch.get('mfd', inp.mfd),
                activation=out_activation,
                hidden_activation=arch.get('hidden_activation', inp.hidden_activation),
                message_activation=arch.get('message_activation', inp.message_activation),
                dropout=arch.get('dropout', inp.dropout),
                batch_normalization=arch.get('batch_normalization', inp.batch_normalization),
                l2_value=arch.get('l2_value', inp.l2)
            )
        else:
            model = NeuralNetwork(
                input_size=arch.get('input_size', 100),
                output_size=arch.get('output_size', 1),
                hidden_size=arch.get('hidden_size', inp.hidden_size),
                num_layers=arch.get('num_layers', inp.num_layers),
                hidden_activation=arch.get('hidden_activation', inp.hidden_activation),
                activation=arch.get('activation', inp.activation),
                dropout=arch.get('dropout', inp.dropout),
                batch_normalization=arch.get('batch_normalization', inp.batch_normalization),
                l2=arch.get('l2', inp.l2),
                bias=arch.get('bias', inp.bias)
            )
    else:
    
        if is_mpnn:
            d_atoms = None
            cat_dim = None
            for key in state_dict.keys():
                if 'readout.W_o.weight' in key:
                    cat_dim = state_dict[key].shape[1]
                    break

            # Get d_bonds from message_passing
            d_bonds = None
            for key in state_dict.keys():
                if 'message_passing.bond_input_step.W_ib.weight' in key:
                    d_bonds = state_dict[key].shape[1]
                    break

            # Get hidden_message from W_ib output
            hidden_message = None
            for key in state_dict.keys():
                if 'message_passing.bond_input_step.W_ib.weight' in key:
                    hidden_message = state_dict[key].shape[0]
                    break

            # Calculate d_atoms
            if cat_dim is not None and hidden_message is not None:
                d_atoms = cat_dim - hidden_message

            # Get output dimension
            d_out = None
            for key in state_dict.keys():
                if 'output_layer.weight' in key:
                    d_out = state_dict[key].shape[0]
                    break

            # Get representation size from readout
            representation_size = None
            for key in state_dict.keys():
                if 'readout.W_o.weight' in key:
                    representation_size = state_dict[key].shape[0]
                    break

            # Get hidden size from first FC layer
            hidden_size = None
            for key in state_dict.keys():
                if 'fc_layers.0.weight' in key:
                    hidden_size = state_dict[key].shape[0]
                    break

            # Count number of FC layers
            num_layers = 0
            for key in state_dict.keys():
                if 'fc_layers' in key and 'weight' in key:
                    layer_idx = int(key.split('.')[1])
                    num_layers = max(num_layers, layer_idx + 1)

            # Create model with inferred parameters
            model = MPNN(
                d_atoms=d_atoms or 100,  # Default if not found
                d_bonds=d_bonds or 12,   # Default if not found
                d_out=d_out or 1,
                hidden_message=hidden_message or inp.hidden_message,
                representation_size=representation_size or inp.representation_size,
                depth=inp.depth,
                hidden_size=hidden_size or inp.hidden_size,
                layers=num_layers or inp.num_layers,
                include_3d=inp.include_3d,
                mean_readout=inp.mean_readout,
                mfd=inp.mfd,
                activation=inp.activation,
                hidden_activation=inp.hidden_activation,
                message_activation=inp.message_activation,
                dropout=inp.dropout,
                batch_normalization=inp.batch_normalization,
                l2_value=inp.l2
            )
        else:
            # For FFN, get input and output dimensions
            input_size = None
            output_size = None
            hidden_size = None

            # Look for the first layer to get input size
            for key in state_dict.keys():
                if 'layers.0.weight' in key:
                    input_size = state_dict[key].shape[1]
                    hidden_size = state_dict[key].shape[0]
                    break

            # Look for output layer
            for key in state_dict.keys():
                if 'output_layer.weight' in key:
                    output_size = state_dict[key].shape[0]
                    break

            # Count layers more carefully
            # In the Sequential model, indices go 0 (Linear), 1 (BN), 2 (Act), 3 (Dropout), 4 (Linear), etc.
            layer_indices = []
            for key in state_dict.keys():
                if 'layers' in key and '.weight' in key:
                    # Extract the index
                    parts = key.split('.')
                    if len(parts) >= 2 and parts[1].isdigit():
                        layer_indices.append(int(parts[1]))

            if layer_indices:
                layer_indices = sorted(set(layer_indices))
                num_layers = len(layer_indices)

            layer_keys = [k for k in state_dict.keys() if k.startswith('layers.')]

            model = NeuralNetwork(
                input_size=input_size or 100,
                output_size=output_size or 1,
                hidden_size=hidden_size or inp.hidden_size,
                num_layers=num_layers if num_layers > 0 else inp.num_layers,
                hidden_activation=inp.hidden_activation,
                activation=inp.activation,
                dropout=inp.dropout,
                batch_normalization=inp.batch_normalization,
                l2=inp.l2,
                bias=inp.bias
            )

    # Load the state dict with remapping
    try:
        if is_mpnn:
            remapped_state_dict = remap_mpnn_state_dict(state_dict)
            model.load_state_dict(remapped_state_dict, strict=True)
        elif not is_mpnn:
            try:
                model.load_state_dict(state_dict, strict=True)
            except RuntimeError as e:
                remapped_state_dict = remap_ffn_state_dict(state_dict, model)
                model.load_state_dict(remapped_state_dict, strict=True)
        else:
            model.load_state_dict(state_dict, strict=True)
    except RuntimeError as e:
        print(f"Error loading state dict: {e}")
        print("\nModel state dict keys:")
        for key in model.state_dict().keys():
            print(f"  {key}: shape {model.state_dict()[key].shape}")
        print("\nCheckpoint state dict keys:")
        for key in state_dict.keys():
            if isinstance(state_dict[key], torch.Tensor):
                print(f"  {key}: shape {state_dict[key].shape}")
            else:
                print(f"  {key}: {type(state_dict[key])}")
        raise
    
    model.eval()
    
    return model


def load_models(inp: Union[InputArguments, TestInputArguments]) -> Tuple[List[nn.Module], Union[MinMaxScaler, None]]:
    """
    Load all PyTorch models from a directory.

    Loads all model files (.pt or .safetensors) from the specified directory
    and optionally loads the associated scaler for output transformation.

    Args:
        inp (Union[InputArguments, TestInputArguments]): Input configuration
            containing save_dir and scaler settings.

    Returns:
        Tuple[List[nn.Module], Union[MinMaxScaler, None]]:
            - List of loaded PyTorch models
            - MinMaxScaler if inp.scaler is True and scaler file exists, else None

    Raises:
        ValueError: If no model files are found in the directory.

    Example:
        >>> inp = TestInputArguments()
        >>> inp.save_dir = "./models"
        >>> models, scaler = load_models(inp)
        >>> print(f"Loaded {len(models)} models")
    """

    from chemperium.utils.safe_io import load_scaler_json
    models = []

    try:
        config = load_config_json(inp.save_dir)
        # print(f"Loaded model configuration from {inp.save_dir}/model_config.json")

        for key in ['property', 'include_3d', 'simple_features', 'mean_readout',
                    'mfd', 'rdf', 'cutoff', 'max_bond_pairs', 'ensemble', 'fingerprint', 'masked',
                    'activation', 'hidden_activation', 'message_activation',
                    'monotonic', 'monotonic_weight', 'task_type', 'num_classes', 'scaler',
                    'ff_3d', 'distances', 'angles', 'dihedrals', 'radicals', 'carbenium']:
            if key in config['input_args'] and hasattr(inp, key):
                setattr(inp, key, config['input_args'][key])
    except FileNotFoundError:
        # print(f"Warning: No model configuration found in {inp.save_dir}")
        config = None

    model_files = sorted([f for f in os.listdir(f"{inp.save_dir}") if f.endswith(".pt") or f.endswith(".safetensors")])

    seen_models = set()
    filtered_files = []
    for f in model_files:
        base_name = Path(f).stem
        if base_name not in seen_models:
            seen_models.add(base_name)
            # Check if safetensors version exists
            if f.endswith('.pt') and f"{base_name}.safetensors" in model_files:
                continue  # Skip .pt if .safetensors exists
            filtered_files.append(f)

    if not filtered_files:
        raise ValueError(f"No PyTorch models (.pt or .safetensors files) found in {inp.save_dir}")


    for model_file in filtered_files:
        model_path = f"{inp.save_dir}/{model_file}"
        try:
            model = load_pytorch_model(model_path, inp, config)
            models.append(model)
        except Exception as e:
            print(f"Error loading {model_file}: {e}")
            raise

    # print(f"\nSuccessfully loaded {len(models)} models")
        
    # Load scaler if available
    if inp.scaler:
        # Try JSON first
        scaler_json_path = f"{inp.save_dir}/scaler.json"
        scaler_pkl_path = f"{inp.save_dir}/scaler.pkl"

        if os.path.exists(scaler_json_path):
            scaler = load_scaler_json(scaler_json_path)
            # print(f"Loaded scaler from {scaler_json_path}")
        elif os.path.exists(scaler_pkl_path):
            with open(scaler_pkl_path, "rb") as f:
                scaler = pickle.load(f)
            # print(f"Loaded scaler from {scaler_pkl_path} (legacy format)")
        else:
            # print(f"Warning: Scaler file not found")
            scaler = None
    else:
        scaler = None

    return models, scaler

"""Safe I/O utilities for Chemperium models and configurations.

Provides functions for safely saving and loading models using SafeTensors
format, configuration files as JSON, scalers, and GMM dictionaries.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, Any
import torch.nn as nn
from safetensors.torch import save_file, load_file
from sklearn.preprocessing import MinMaxScaler
from sklearn.mixture import GaussianMixture


def save_config_json(inp: Any, save_dir: str, model: nn.Module = None):
    """
    Save complete configuration and model architecture to JSON.

    This saves all InputArguments/TestInputArguments parameters along with
    model architecture details for later reconstruction.

    Args:
        inp: InputArguments or TestInputArguments object
        save_dir (str): Directory to save config
        model (nn.Module, optional): Model to extract architecture from
    """
    # Convert InputArguments to dict
    input_args = {}
    for key, value in inp.__dict__.items():
        # Convert numpy arrays and other non-serializable types
        if isinstance(value, np.ndarray):
            input_args[key] = value.tolist()
        elif isinstance(value, (list, tuple, str, int, float, bool, type(None))):
            input_args[key] = value
        elif isinstance(value, Path):
            input_args[key] = str(value)
        else:
            # For other types, try to convert to string
            try:
                input_args[key] = str(value)
            except:
                input_args[key] = repr(value)

    config = {
        'input_args': input_args,
        'model_type': None,
        'architecture': {}
    }

    # Extract model architecture if provided
    if model is not None:
        config['model_type'] = model.__class__.__name__

        if hasattr(model, 'd_atoms'):  # MPNN
            config['architecture'] = {
                'd_atoms': model.d_atoms,
                'd_bonds': model.d_bonds,
                'd_out': model.d_out,
                'hidden_message': model.message_passing.hidden_size,
                'representation_size': model.readout.hidden_size,
                'depth': model.message_passing.depth,
                'hidden_size': model.fc_layers[0].out_features if len(model.fc_layers) > 0 else model.hidden_size,
                'layers': len(model.fc_layers),
                'include_3d': model.message_passing.include_3d,
                'mean_readout': model.message_passing.mean_readout,
                'mfd': model.mfd,
                'activation': getattr(model, 'activation', config['input_args'].get('activation', 'linear')),
                'hidden_activation': config['input_args'].get('hidden_activation', 'LeakyReLU'),
                'message_activation': config['input_args'].get('message_activation', 'LeakyReLU'),
                'dropout': model.dropout_rate,
                'batch_normalization': model.batch_normalization,
                'l2_value': config['input_args'].get('l2', 0.0)
            }
        elif hasattr(model, 'input_size'):  # FFN
            config['architecture'] = {
                'input_size': model.input_size,
                'output_size': model.output_size,
                'hidden_size': model.hidden_size,
                'num_layers': model.num_layers,
                'hidden_activation': model.hidden_activation,
                'activation': model.activation,
                'dropout': model.dropout_rate,
                'batch_normalization': model.batch_normalization,
                'l2': config['input_args'].get('l2', 0.0),
                'bias': config['input_args'].get('bias', True)
            }

    # Save to JSON
    config_path = Path(save_dir) / 'model_config.json'
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)

    print(f"Saved model configuration to {config_path}")


def load_config_json(save_dir: str) -> Dict[str, Any]:
    """
    Load model configuration from JSON.

    Args:
        save_dir (str): Directory containing model_config.json

    Returns:
        Dict containing input_args, architecture, and model_type
    """
    config_path = Path(save_dir) / 'model_config.json'

    if not config_path.exists():
        # Try legacy path
        legacy_path = Path(save_dir) / 'mpnn_config.json'
        if legacy_path.exists():
            config_path = legacy_path
        else:
            raise FileNotFoundError(f"No configuration file found in {save_dir}")

    with open(config_path, 'r') as f:
        config = json.load(f)

    return config


def save_model_safe(model: nn.Module, filepath: str):
    """
    Save PyTorch model using SafeTensors format.

    Saves model weights in SafeTensors format for secure loading
    and architecture info as JSON.

    Args:
        model (nn.Module): PyTorch model to save.
        filepath (str): Base filepath (extensions added automatically).
    """

    filepath = Path(filepath)
    # Save weights in SafeTensors format
    save_file(model.state_dict(), str(filepath.with_suffix('.safetensors')))

    # Save model architecture info separately as JSON
    model_info = {
        'model_class': model.__class__.__name__,
        # Add any architecture parameters needed for reconstruction
    }
    with open(filepath.with_suffix('.json'), 'w') as f:
        json.dump(model_info, f)


def load_model_safe(filepath: str, model: nn.Module, strict: bool = True) -> nn.Module:
    """
    Load PyTorch model from SafeTensors format.

    Args:
        filepath (str): Base filepath to load from.
        model (nn.Module): Initialized model to load weights into.
        strict (bool): Whether to strictly enforce that the keys in state_dict
            match the keys returned by model.state_dict(). Default True.

    Returns:
        nn.Module: Model with loaded weights.
    """

    filepath = Path(filepath)
    state_dict = load_file(str(filepath.with_suffix('.safetensors')))
    model.load_state_dict(state_dict, strict=strict)
    return model


def save_scaler_json(scaler: MinMaxScaler, filepath: str):
    """
    Save MinMaxScaler parameters as JSON.

    Args:
        scaler (MinMaxScaler): Fitted sklearn scaler.
        filepath (str): Output JSON filepath.
    """

    scaler_params = {
        'feature_range': list(scaler.feature_range),
        'data_min': scaler.data_min_.tolist() if hasattr(scaler, 'data_min_') else None,
        'data_max': scaler.data_max_.tolist() if hasattr(scaler, 'data_max_') else None,
        'data_range': scaler.data_range_.tolist() if hasattr(scaler, 'data_range_') else None,
        'scale': scaler.scale_.tolist() if hasattr(scaler, 'scale_') else None,
        'min': scaler.min_.tolist() if hasattr(scaler, 'min_') else None,
        'n_features_in': scaler.n_features_in_ if hasattr(scaler, 'n_features_in_') else None,
        'n_samples_seen': int(scaler.n_samples_seen_) if hasattr(scaler, 'n_samples_seen_') else None
    }

    with open(filepath, 'w') as f:
        json.dump(scaler_params, f, indent=2)


def load_scaler_json(filepath: str) -> MinMaxScaler:
    """
    Load MinMaxScaler from JSON parameters.

    Args:
        filepath (str): JSON file path.

    Returns:
        MinMaxScaler: Reconstructed scaler with saved parameters.
    """

    with open(filepath, 'r') as f:
        params = json.load(f)

    scaler = MinMaxScaler(feature_range=tuple(params['feature_range']))

    # Restore fitted parameters
    if params['data_min'] is not None:
        scaler.data_min_ = np.array(params['data_min'])
        scaler.data_max_ = np.array(params['data_max'])
        scaler.data_range_ = np.array(params['data_range'])
        scaler.scale_ = np.array(params['scale'])
        scaler.min_ = np.array(params['min'])
        scaler.n_features_in_ = params['n_features_in']
        scaler.n_samples_seen_ = params['n_samples_seen']

    return scaler


def save_gmm_dict_json(gmm_dict: Dict[str, GaussianMixture], filepath: str):
    """
    Save dictionary of GMM models as JSON.

    Args:
        gmm_dict (Dict[str, GaussianMixture]): Feature name to GMM mapping.
        filepath (str): Output JSON filepath.
    """

    gmm_params = {}

    for key, gmm in gmm_dict.items():
        gmm_params[key] = {
            'n_components': gmm.n_components,
            'covariance_type': gmm.covariance_type,
            'means': gmm.means_.tolist(),
            'covariances': gmm.covariances_.tolist(),
            'weights': gmm.weights_.tolist(),
            'precisions': gmm.precisions_.tolist() if hasattr(gmm, 'precisions_') else None,
            'precisions_cholesky': gmm.precisions_cholesky_.tolist() if hasattr(gmm, 'precisions_cholesky_') else None,
            'converged': bool(gmm.converged_),
            'n_iter': int(gmm.n_iter_),
            'lower_bound': float(gmm.lower_bound_) if hasattr(gmm, 'lower_bound_') else None,
            'tol': gmm.tol,
            'max_iter': gmm.max_iter
        }

    with open(filepath, 'w') as f:
        json.dump(gmm_params, f, indent=2)


def load_gmm_dict_json(filepath: str) -> Dict[str, GaussianMixture]:
    """
    Load GMM dictionary from JSON.

    Args:
        filepath (str): JSON file path.

    Returns:
        Dict[str, GaussianMixture]: Reconstructed GMM dictionary.
    """

    with open(filepath, 'r') as f:
        gmm_params = json.load(f)

    gmm_dict = {}
    for key, params in gmm_params.items():
        gmm = GaussianMixture(
            n_components=params['n_components'],
            covariance_type=params['covariance_type'],
            tol=params['tol'],
            max_iter=params['max_iter']
        )

        # Restore fitted parameters
        gmm.means_ = np.array(params['means'])
        gmm.covariances_ = np.array(params['covariances'])
        gmm.weights_ = np.array(params['weights'])
        if params['precisions'] is not None:
            gmm.precisions_ = np.array(params['precisions'])
        if params['precisions_cholesky'] is not None:
            gmm.precisions_cholesky_ = np.array(params['precisions_cholesky'])
        gmm.converged_ = params['converged']
        gmm.n_iter_ = params['n_iter']
        if params['lower_bound'] is not None:
            gmm.lower_bound_ = params['lower_bound']

        gmm_dict[key] = gmm

    return gmm_dict


def convert_pickle_to_json(pickle_path: str, json_path: str = None, data_type: str = "auto"):
    """
    Convert pickle files to JSON format for security compliance.

    Supports conversion of GMM dictionaries, scalers, and generic dictionaries.

    Args:
        pickle_path (str): Path to the pickle file.
        json_path (str, optional): Output JSON path. Defaults to same name with .json extension.
        data_type (str): Type of data ('gmm', 'scaler', 'dict', 'auto').
            'auto' will attempt to detect the type.

    Returns:
        str: Path to the created JSON file.

    Raises:
        ValueError: If data type cannot be determined or is unsupported.

    Example:
        >>> convert_pickle_to_json("model/gmm_dictionary.pickle")
        'model/gmm_dictionary.json'
    """
    import pickle
    from pathlib import Path

    pickle_path = Path(pickle_path)
    if json_path is None:
        json_path = pickle_path.with_suffix('.json')
    else:
        json_path = Path(json_path)

    # Load pickle file
    with open(pickle_path, 'rb') as f:
        data = pickle.load(f)

    # Auto-detect data type
    if data_type == "auto":
        if isinstance(data, dict):
            # Check if it's a GMM dictionary
            first_value = next(iter(data.values()), None)
            if first_value is not None and hasattr(first_value, 'n_components'):
                data_type = "gmm"
            else:
                data_type = "dict"
        elif hasattr(data, 'feature_range') and hasattr(data, 'scale_'):
            data_type = "scaler"
        else:
            raise ValueError(f"Cannot auto-detect data type for {pickle_path}")

    # Convert based on type
    if data_type == "gmm":
        save_gmm_dict_json(data, str(json_path))
    elif data_type == "scaler":
        save_scaler_json(data, str(json_path))
    elif data_type == "dict":
        # Generic dictionary - convert to JSON directly
        def make_serializable(obj):
            """Recursively convert ``numpy``/container types to JSON-safe Python.

            Args:
                obj: Arbitrary object — arrays, scalars, dicts, lists,
                    tuples, or already-serialisable primitives.

            Returns:
                A JSON-safe representation of ``obj``.
            """
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.floating)):
                return obj.item()
            elif isinstance(obj, dict):
                return {k: make_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [make_serializable(v) for v in obj]
            return obj

        serializable_data = make_serializable(data)
        with open(json_path, 'w') as f:
            json.dump(serializable_data, f, indent=2)
    else:
        raise ValueError(f"Unsupported data type: {data_type}")

    print(f"Converted {pickle_path} -> {json_path}")
    return str(json_path)


def save_topological_dict_json(topo_dict: Dict[str, Any], filepath: str):
    """
    Save topological dictionary as JSON.

    Args:
        topo_dict (Dict[str, Any]): Topological dictionary mapping environments to indices.
        filepath (str): Output JSON filepath.
    """
    # Convert any numpy types to Python types
    def make_serializable(obj):
        """Recursively coerce keys/values to JSON-safe Python equivalents.

        Differs from the generic-dict variant in that ``dict`` keys are
        stringified, since topological dictionaries can use tuple/int
        keys that JSON cannot encode.

        Args:
            obj: Arbitrary object to coerce.

        Returns:
            A JSON-safe representation of ``obj``.
        """
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, dict):
            return {str(k): make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [make_serializable(v) for v in obj]
        return obj

    serializable_dict = make_serializable(topo_dict)

    with open(filepath, 'w') as f:
        json.dump(serializable_dict, f, indent=2)


def load_topological_dict_json(filepath: str) -> Dict[str, Any]:
    """
    Load topological dictionary from JSON.

    Args:
        filepath (str): JSON file path.

    Returns:
        Dict[str, Any]: Topological dictionary.
    """
    with open(filepath, 'r') as f:
        return json.load(f)

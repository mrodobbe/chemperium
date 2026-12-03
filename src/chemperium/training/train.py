"""Public training API for Chemperium models.

Provides the main train() function for training MPNN and FFN models on
molecular property prediction tasks.
"""

from typing import Union, List, Dict, Any
from chemperium.data.load_test_data import TestInputArguments
from chemperium.data.load_data import DataLoader, input_checker
from chemperium.training.run import run_training, run_transfer


def train(input_file: str,
          prop: Union[str, List[str]],
          save_dir: str,
          input_args: Union[None, Dict[str, Any]] = None) -> None:
    """
    Train MPNN models from scratch.

    Main entry point for training new models on molecular property data.

    Args:
        input_file (str): Path to CSV file with training data. Must contain
            'smiles' column and property columns.
        prop (Union[str, List[str]]): Target property name(s) to predict.
            Can be comma-separated string or list.
        save_dir (str): Directory to save trained models and results.
        input_args (Union[None, Dict[str, Any]], optional): Configuration
            overrides. See inp.py for all options.

    Note:
        The function will automatically:
        - Create save directory if needed
        - Detect transfer learning if transfer_file provided
        - Enable ensemble if outer_folds > 1
        - Run external test if test_file provided

    Example:
        >>> # Single property
        >>> train("data.csv", "logp", "./logp_model/")
        >>>
        >>> # Multiple properties with custom settings
        >>> config = {
        ...     "include_3d": False, "simple_features": True, "rdf": False, "mfd": False,  # 2D MPNN
        ...     "max_epochs": 500,
        ...     "batch_size": 64,
        ...     "outer_folds": 5,     # ensemble of 5 models
        ...     "store_models": True,
        ... }
        >>> train("data.csv", ["bp", "mp"], "./thermo_model/", config)
    """

    inputs = TestInputArguments()
    inputs.test = False
    inputs.ensemble = False
    setattr(inputs, "input_file", input_file)

    if input_args is not None:
        for key, value in input_args.items():
            setattr(inputs, key, value)

    if type(prop) is str:
        prop = prop.split(",")

    setattr(inputs, "property", prop)
    setattr(inputs, "save_dir", save_dir)

    if inputs.transfer_file != "":
        inputs.transfer = True
        if inputs.transfer_property in (None, [""], ""):
            inputs.transfer_property = prop
        elif isinstance(inputs.transfer_property, str):
            inputs.transfer_property = inputs.transfer_property.split(",")

    if inputs.test_file != "":
        inputs.test = True

    if inputs.outer_folds > 1:
        inputs.ensemble = True

    input_checker(inputs.save_dir)
    from chemperium.utils.safe_io import save_config_json
    save_config_json(inputs, inputs.save_dir, None)

    dl = DataLoader(inputs)
    if inputs.transfer:
        run_transfer(dl, inputs)
    else:
        run_training(dl, inputs)

    print(f"FINISHED! The results are written in {inputs.save_dir}.")

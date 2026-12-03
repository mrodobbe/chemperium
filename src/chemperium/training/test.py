"""Public testing API for Chemperium models.

Provides the main test() function for evaluating pretrained MPNN and FFN
models on new molecular data.
"""

from typing import Union, List, Dict, Any

import pandas as pd
from chemperium.inp import InputArguments
from chemperium.data.load_data import DataLoader
from chemperium.data.load_test_data import read_csv, load_models, TestInputArguments
from chemperium.training.run import test_external_dataset


def test(smiles: List[str],
         prop: Union[str, List[str]],
         save_dir: str,
         xyz: Union[List[str], None] = None,
         return_results: bool = False,
         input_args: Union[None, Dict[str, Any]] = None) -> Union[None, pd.DataFrame]:
    """
    Test pre-trained MPNN models on new molecules.

    Loads saved models and makes predictions on provided SMILES/structures.

    Args:
        smiles (List[str]): SMILES strings to predict.
        prop (Union[str, List[str]]): Property names (must match training).
        save_dir (str): Directory containing saved models.
        xyz (Union[List[str], None], optional): XYZ coordinates for 3D models.
        return_results (bool, optional): Return DataFrame instead of saving.
            Defaults to False.
        input_args (Union[None, Dict[str, Any]], optional): Override default
            configuration parameters.

    Returns:
        Union[None, pd.DataFrame]: Predictions if return_results=True.

    Example:
        >>> smiles = ["CCO", "CC(=O)O", "c1ccccc1"]
        >>> results = test(smiles, "logp", "./models/", return_results=True)
        >>> print(results[["smiles", "logp_prediction"]])
    """

    inputs = TestInputArguments()
    inputs.training_type = "test"

    if input_args is not None:
        for key, value in input_args.items():
            setattr(inputs, key, value)

    if type(prop) is str:
        prop = prop.split(",")

    inputs.test = True

    setattr(inputs, "property", prop)
    setattr(inputs, "save_dir", save_dir)

    # The model configuration says whether the model is 2D or 3D, so load it before reading the molecules
    models, scaler = load_models(inputs)
    df = read_csv(inputs, smiles=smiles, xyz_list=xyz)
    dl_test = DataLoader(input_pars=inputs, transfer=False, test=True, df=df)
    dl_test.scaler = scaler
    res = test_external_dataset(models, scaler, inputs, dl_test, return_results=return_results)
    return res

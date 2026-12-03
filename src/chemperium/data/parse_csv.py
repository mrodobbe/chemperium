"""CSV parsing and molecular data processing utilities.

Provides functions for parsing molecular data from CSV files, converting
XYZ coordinate strings to RDKit molecules, and preparing data for training.
"""

from rdkit import Chem
from rdkit.Chem import AllChem, rdDetermineBonds
from rdkit.Chem.rdchem import Mol
import pandas as pd
import logging
from typing import Optional

logger = logging.getLogger('chemperium.parse')


def make_3d_mol(xyz: str, smiles: Optional[str] = None) -> Optional[Mol]:
    """
    Build a 3D RDKit molecule from an XYZ block.

    Atoms and coordinates are taken from the XYZ block, in its order. Bonds are found from the
    interatomic distances. With ``smiles``, bond orders and aromaticity are then taken from the
    SMILES where it can be matched onto those bonds; the atoms do not have to follow the SMILES.

    Args:
        xyz (str): XYZ block: number of atoms, a comment line, then one ``symbol x y z`` line per atom.
        smiles (str, optional): SMILES of the same molecule, used as a template for the bond orders.
            Without it, or when it does not match the bonds found in the geometry (as for some
            radicals), every bond is a single bond.

    Returns:
        Optional[Mol]: The molecule with one conformer, or ``None`` if the block cannot be read.

    Example:
        >>> from chemperium.data.parse_csv import make_3d_mol
        >>> xyz_str = '''5
        ... methane
        ... C 0.0 0.0 0.0
        ... H 0.63 0.63 0.63
        ... H -0.63 -0.63 0.63
        ... H -0.63 0.63 -0.63
        ... H 0.63 -0.63 -0.63'''
        >>> mol = make_3d_mol(xyz_str, "C")
        >>> print(mol.GetNumAtoms(), mol.GetNumBonds())
        5 4
    """
    try:
        mol = Chem.MolFromXYZBlock(xyz)
        if mol is None:
            raise ValueError("RDKit could not parse the XYZ block")
        # Connectivity only: this does not enforce valences, so it also works for radicals.
        rwmol = Chem.RWMol(mol)
        rdDetermineBonds.DetermineConnectivity(rwmol)
        mol = rwmol.GetMol()
        if smiles:
            template = Chem.MolFromSmiles(smiles)
            if template is not None:
                try:
                    mol = AllChem.AssignBondOrdersFromTemplate(template, mol)
                except Exception:
                    pass
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            mol.UpdatePropertyCache(strict=False)
            Chem.FastFindRings(mol)
        return mol
    except KeyboardInterrupt:
        raise
    except Exception as e:
        logger.error(f"Failed to parse 3D molecule from XYZ: {str(e)}")
        return None


NO_GEOMETRY_MESSAGE = (
    "XYZ coordinates not provided! A 3D model needs an xyz, molblock or mol2block column. "
    "For SMILES-only data use --2d (include_3d=False), or --ff (ff_3d=True) to generate geometries."
)


def df_from_csv(fname: str,
                include_3d: bool,
                ff_3d: bool = False,
                smiles_column: str = "isosmiles") -> pd.DataFrame:
    """
    Loads chemical data from a CSV file into a DataFrame with RDKit molecules.

    This function reads a CSV file containing molecular data and processes it into
    a DataFrame suitable for Chemperium. It handles different formats of SMILES
    column names and can process 3D molecular information from various formats
    (XYZ, MOL, MOL2).

    Args:
        fname (str): Path to the CSV file containing molecular data.
        include_3d (bool): Whether to include 3D molecular information.
            If True, the function will look for 3D coordinates in "xyz",
            "molblock", or "mol2block" columns.
        ff_3d (bool, optional): Whether to generate 3D coordinates using force fields.
            If True, 3D coordinates will be generated even if not provided.
            Default is False.
        smiles_column (str, optional): Name of the CSV column containing SMILES strings.
            This column is checked first before falling back to "smiles", "SMILES",
            or "isosmiles". Default is "isosmiles".

    Returns:
        pd.DataFrame: DataFrame containing the molecular data with RDKit molecule objects
            in the "RDMol" column.

    Raises:
        KeyError: If no SMILES column is found in the CSV file, or if 3D coordinates
            are requested but not provided.

    Note:
        - The function looks for SMILES in the specified smiles_column first, then
          falls back to "smiles", "SMILES", or "isosmiles"
        - If include_3d is True, the function expects one of "xyz", "molblock", or "mol2block" columns
        - Molecules that cannot be parsed are removed from the DataFrame with a warning
        - If include_3d is False, an empty "xyz" column is added

    Example:
        >>> from chemperium.data.parse_csv import df_from_csv
        >>> # Load 2D data (SMILES only)
        >>> df_2d = df_from_csv("molecules_2d.csv", include_3d=False)
        >>> # Load 3D data
        >>> df_3d = df_from_csv("molecules_3d.csv", include_3d=True)
        >>> print(f"Loaded {len(df_3d)} molecules with 3D coordinates")
    """
    df = pd.read_csv(fname).reset_index(drop=True)
    smiles_keys = [smiles_column, "smiles", "SMILES", "isosmiles"]
    smiles_key = None

    for key in smiles_keys:
        if key in list(df.keys()):
            smiles_key = key
            break
    if smiles_key is None:
        raise KeyError(f"No column with SMILES detected in the DataFrame. Looked for: {smiles_keys}")

    if include_3d and not ff_3d:
        if "xyz" not in list(df.keys()) \
                and not ff_3d and "molblock" not in list(df.keys()) and "mol2block" not in list(df.keys()):
            raise KeyError(NO_GEOMETRY_MESSAGE)
        if "RDMol" not in df.keys():
            # object dtype: pandas 3 makes a string column of "" and refuses a molecule in it
            df["RDMol"] = pd.Series([None] * len(df), index=df.index, dtype=object)
        if "mol2block" in list(df.keys()):
            for i in df.index:
                mol = Chem.MolFromMol2Block(df["mol2block"][i], removeHs=False)
                if mol is None and "molblock" in list(df.keys()):
                    mol = Chem.MolFromMolBlock(df["molblock"][i], removeHs=False)
                if mol is None and "xyz" in list(df.keys()):
                    mol = make_3d_mol(df["xyz"][i], df[smiles_key][i])
                if mol is None:
                    print(f"WARNING! Could not parse {df[smiles_key][i]}!")
                    df = df.drop(i)
                else:
                    df.loc[i, "RDMol"] = mol
        elif "molblock" in list(df.keys()):
            for i in df.index:
                mol = Chem.MolFromMolBlock(df["molblock"][i], removeHs=False)
                if mol is None:
                    print(f"WARNING! Could not parse {df[smiles_key][i]}!")
                    df = df.drop(i)
                else:
                    df.loc[i, "RDMol"] = mol
        elif "xyz" in list(df.keys()):
            for i in df.index:
                mol = make_3d_mol(df["xyz"][i], df[smiles_key][i])
                if mol is None:
                    print(f"WARNING! Could not parse {df[smiles_key][i]}!")
                    df = df.drop(i)
                else:
                    df.loc[i, "RDMol"] = mol
        else:
            raise KeyError(NO_GEOMETRY_MESSAGE)
    elif "xyz" not in list(df.keys()):
        df["xyz"] = ""

    return df

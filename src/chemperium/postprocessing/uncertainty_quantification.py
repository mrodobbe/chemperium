"""Uncertainty quantification and domain applicability analysis.

Provides functions for assessing prediction reliability based on
training set coverage, scaffold analysis, and ensemble uncertainty.
"""

import json
from rdkit.Chem.rdchem import Mol
from rdkit.Chem.Scaffolds.MurckoScaffold import GetScaffoldForMol
from rdkit import Chem
from typing import List


def add_reliability_score(smiles: List[str],
                          dataset: str,
                          uncertainty: List[float],
                          molecules: List[Mol]) -> List[str]:
    """
    Calculate reliability scores for predictions based on domain applicability.

    Evaluates predictions based on four criteria:
    1. Bemis-Murcko scaffold presence in training set
    2. Number of heavy atoms within training range
    3. Atom types present in training set
    4. Prediction uncertainty below threshold

    Args:
        smiles (List[str]): SMILES strings of predicted molecules.
        dataset (str): Path to dataset directory containing fact_sheet.json.
        uncertainty (List[float]): Prediction uncertainties.
        molecules (List[Mol]): RDKit molecule objects.

    Returns:
        List[str]: Reliability scores as strings (e.g., "3*" for 3/4 criteria met).

    Example:
        >>> scores = add_reliability_score(smiles_list, "./model_dir", uncertainties, mols)
        >>> print(scores[0])  # "4*" means all criteria met
    """

    with open(f"{dataset}/fact_sheet.json") as json_file:
        fact_sheet = json.load(json_file)

    scores = []

    for i in range(len(smiles)):
        smi = smiles[i]
        unc = uncertainty[i]
        mol = molecules[i]

        bm = get_scaffold(Chem.MolFromSmiles(smi))
        nh = mol.GetNumHeavyAtoms()
        atom_type = True
        for atom in mol.GetAtoms():
            sym = atom.GetSymbol()
            if sym == "H":
                continue
            if sym not in fact_sheet["atom_type"]:
                atom_type = False
                break

        score = 0
        if bm in fact_sheet["bm_scaffold"]:
            score += 1
        if nh <= fact_sheet["num_heavy"]:
            score += 1
        if atom_type:
            score += 1
        if unc < fact_sheet["uncertainty"]:
            score += 1

        scores.append(f"{score}*")

    return scores


def get_scaffold(mol: Mol) -> str:
    """
    Extract Bemis-Murcko scaffold from molecule.

    Args:
        mol (Mol): RDKit molecule object.

    Returns:
        str: SMILES string of the molecular scaffold.

    Example:
        >>> mol = Chem.MolFromSmiles("CC1=CC=C(C=C1)C(C)C")
        >>> scaffold = get_scaffold(mol)
        >>> print(scaffold)  # "c1ccccc1"
    """

    [a.SetAtomMapNum(0) for a in mol.GetAtoms()]
    scaffold = GetScaffoldForMol(mol)
    smi = Chem.MolToSmiles(scaffold)

    return smi

"""Chemical feature calculations and encoding utilities.

Provides functions for computing atomic properties, periodic table lookups,
one-hot encoding, and various molecular descriptors for featurization.
"""

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.rdchem import Atom, Mol, Bond
from typing import Dict, Tuple
import numpy.typing as npt


def one_hot_vector(value: int, length: int) -> npt.NDArray[np.float64]:
    """
    Create a one-hot encoded vector.

    Args:
        value (int): Index to set to 1 (must be between 0 and length-1).
        length (int): Length of the output vector.

    Returns:
        npt.NDArray[np.float64]: One-hot vector with 1 at position 'value'.

    Example:
        >>> one_hot_vector(2, 5)
        array([0., 0., 1., 0., 0.])
    """

    vector = np.zeros(length).astype(np.float64)
    vector[value] = 1

    return vector


def mendeleev(n: int) -> str:
    """
    Get chemical symbol from atomic number.

    Args:
        n (int): Atomic number (1-118).

    Returns:
        str: Chemical symbol (e.g., "H", "C", "O").

    Raises:
        ValueError: If atomic number is not supported (>118).

    Example:
        >>> mendeleev(6)
        'C'
    """

    periodic_table = {
        1: "H",
        2: "He",
        3: "Li",
        4: "Be",
        5: "B",
        6: "C",
        7: "N",
        8: "O",
        9: "F",
        10: "Ne",
        11: "Na",
        12: "Mg",
        13: "Al",
        14: "Si",
        15: "P",
        16: "S",
        17: "Cl",
        18: "Ar",
        19: "K",
        20: "Ca",
        21: "Sc",
        22: "Ti",
        23: "V",
        24: "Cr",
        25: "Mn",
        26: "Fe",
        27: "Co",
        28: "Ni",
        29: "Cu",
        30: "Zn",
        31: "Ga",
        32: "Ge",
        33: "As",
        34: "Se",
        35: "Br",
        36: "Kr",
        37: "Rb",
        38: "Sr",
        39: "Y",
        40: "Zr",
        41: "Nb",
        42: "Mo",
        43: "Tc",
        44: "Ru",
        45: "Rh",
        46: "Pd",
        47: "Ag",
        48: "Cd",
        49: "In",
        50: "Sn",
        51: "Sb",
        52: "Te",
        53: "I",
        54: "Xe",
        55: "Cs",
        56: "Ba",
        57: "La",
        58: "Ce",
        59: "Pr",
        60: "Nd",
        61: "Pm",
        62: "Sm",
        63: "Eu",
        64: "Gd",
        65: "Tb",
        66: "Dy",
        67: "Ho",
        68: "Er",
        69: "Tm",
        70: "Yb",
        71: "Lu",
        72: "Hf",
        73: "Ta",
        74: "W",
        75: "Re",
        76: "Os",
        77: "Ir",
        78: "Pt",
        79: "Au",
        80: "Hg",
        81: "Tl",
        82: "Pb",
        83: "Bi",
        84: "Po",
        85: "At",
        86: "Rn",
        87: "Fr",
        88: "Ra",
        89: "Ac",
        90: "Th",
        91: "Pa",
        92: "U",
        93: "Np",
        94: "Pu",
        95: "Am",
        96: "Cm",
        97: "Bk",
        98: "Cf",
        99: "Es",
        100: "Fm",
        101: "Md",
        102: "No",
        103: "Lr",
        104: "Rf",
        105: "Db",
        106: "Sg",
        107: "Bh",
        108: "Hs",
        109: "Mt",
        110: "Ds",
        111: "Rg",
        112: "Cn",
        113: "Nh",
        114: "Fl",
        115: "Mc",
        116: "Lv",
        117: "Ts",
        118: "Og"
    }
    atomic_symbol = periodic_table.get(n)

    if atomic_symbol is None:
        raise ValueError(f"Atom number {n} is not yet supported!")

    return atomic_symbol


def periodic_table() -> Dict[int, str]:
    """
    Get complete periodic table mapping.

    Returns:
        Dict[int, str]: Dictionary mapping atomic numbers to chemical symbols.

    Example:
        >>> pt = periodic_table()
        >>> pt[1]
        'H'
    """

    periodic_table = {
        1: "H",
        2: "He",
        3: "Li",
        4: "Be",
        5: "B",
        6: "C",
        7: "N",
        8: "O",
        9: "F",
        10: "Ne",
        11: "Na",
        12: "Mg",
        13: "Al",
        14: "Si",
        15: "P",
        16: "S",
        17: "Cl",
        18: "Ar",
        19: "K",
        20: "Ca",
        21: "Sc",
        22: "Ti",
        23: "V",
        24: "Cr",
        25: "Mn",
        26: "Fe",
        27: "Co",
        28: "Ni",
        29: "Cu",
        30: "Zn",
        31: "Ga",
        32: "Ge",
        33: "As",
        34: "Se",
        35: "Br",
        36: "Kr",
        37: "Rb",
        38: "Sr",
        39: "Y",
        40: "Zr",
        41: "Nb",
        42: "Mo",
        43: "Tc",
        44: "Ru",
        45: "Rh",
        46: "Pd",
        47: "Ag",
        48: "Cd",
        49: "In",
        50: "Sn",
        51: "Sb",
        52: "Te",
        53: "I",
        54: "Xe",
        55: "Cs",
        56: "Ba",
        57: "La",
        58: "Ce",
        59: "Pr",
        60: "Nd",
        61: "Pm",
        62: "Sm",
        63: "Eu",
        64: "Gd",
        65: "Tb",
        66: "Dy",
        67: "Ho",
        68: "Er",
        69: "Tm",
        70: "Yb",
        71: "Lu",
        72: "Hf",
        73: "Ta",
        74: "W",
        75: "Re",
        76: "Os",
        77: "Ir",
        78: "Pt",
        79: "Au",
        80: "Hg",
        81: "Tl",
        82: "Pb",
        83: "Bi",
        84: "Po",
        85: "At",
        86: "Rn",
        87: "Fr",
        88: "Ra",
        89: "Ac",
        90: "Th",
        91: "Pa",
        92: "U",
        93: "Np",
        94: "Pu",
        95: "Am",
        96: "Cm",
        97: "Bk",
        98: "Cf",
        99: "Es",
        100: "Fm",
        101: "Md",
        102: "No",
        103: "Lr",
        104: "Rf",
        105: "Db",
        106: "Sg",
        107: "Bh",
        108: "Hs",
        109: "Mt",
        110: "Ds",
        111: "Rg",
        112: "Cn",
        113: "Nh",
        114: "Fl",
        115: "Mc",
        116: "Lv",
        117: "Ts",
        118: "Og"
    }
    return periodic_table


def atomic_feature_vector(n: int) -> npt.NDArray[np.float64]:
    """
    Create one-hot encoded atomic number vector.

    Supports H, B, C, N, O, F, Si, P, S, Cl, Ge, As, Se, Br, Sb, Te, I, Au.

    Args:
        n (int): Atomic number.

    Returns:
        npt.NDArray[np.float64]: One-hot vector of length 18.

    Note:
        Returns vector of ones if atom type is not supported.

    Example:
        >>> atomic_feature_vector(6)  # Carbon
        array([0., 0., 1., 0., ...])
    """

    pos_dict = {
            1: 0,   # H
            5: 1,   # B
            6: 2,   # C
            7: 3,   # N
            8: 4,   # O
            9: 5,   # F
            11: 6,  # Na
            12: 7,  # Mg
            14: 8,  # Si
            15: 9,  # P
            16: 10, # S
            17: 11, # Cl
            19: 12, # K
            20: 13, # Ca
            26: 14, # Fe
            27: 15, # Co
            28: 16, # Ni
            29: 17, # Cu
            30: 18, # Zn
            32: 19, # Ge
            33: 20, # As
            34: 21, # Se
            35: 22, # Br
            47: 23, # Ag
            50: 24, # Sn
            51: 25, # Sb
            52: 26, # Te
            53: 27, # I
            78: 28, # Pt
            79: 29, # Au
        }

    vector_pos = pos_dict.get(n)
    len_vector = len(pos_dict)

    if vector_pos is None:
        print(f"Atom number {n} is not yet supported!")
        return np.ones(len_vector, dtype=np.float64)
    else:
        return one_hot_vector(vector_pos, len_vector)


def hybridization_vector(s: str) -> npt.NDArray[np.float64]:
    """
    Create one-hot encoded hybridization vector.

    Args:
        s (str): Hybridization type ("S", "SP", "SP2", "SP3", "SP3D", "SP3D2").

    Returns:
        npt.NDArray[np.float64]: One-hot vector of length 6.

    Note:
        Returns vector of ones for unspecified hybridization (typically H atoms).
    """

    pos_dict = {
        "S": 0,
        "SP": 1,
        "SP2": 2,
        "SP3": 3,
        "SP3D": 4,
        "SP3D2": 5
    }
    s = str(s)
    vector_pos = pos_dict.get(s)
    len_vector = len(pos_dict)

    if vector_pos is None:  # This matches UNSPECIFIED, which corresponds to hydrogen atoms
        return np.ones(len_vector, dtype=np.float64)
    else:
        return one_hot_vector(vector_pos, len_vector)


def bond_type_vector(n: float) -> npt.NDArray[np.float64]:
    """
    Create one-hot encoded bond type vector.

    Args:
        n (float): Bond type (1.0=single, 1.5=aromatic, 2.0=double, 3.0=triple).

    Returns:
        npt.NDArray[np.float64]: One-hot vector of length 4.
    """

    pos_dict = {
        1.0: 0,
        1.5: 1,
        2.0: 2,
        3.0: 3
    }
    vector_pos = pos_dict.get(n)
    len_vector = len(pos_dict)

    if vector_pos is None:
        print(f"Bond type {n} is not yet supported!")
        return np.ones(len_vector, dtype=np.float64)
    else:
        return one_hot_vector(vector_pos, len_vector)


def get_atomic_rdf(atom: Atom,
                   mol: Mol,
                   xyz: npt.NDArray[np.float64],
                   nout: int = 100,
                   smth: int = 1600,
                   max_r: float = 3.0,
                   decay_width: float = 2.0,
                   decay_pos: float = 6.0) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Calculate atomic radial distribution function.

    Computes RDF centered on a specific atom, considering distances to all
    other atoms weighted by their masses.

    Args:
        atom (Atom): Central atom for RDF calculation.
        mol (Mol): Parent molecule.
        xyz (npt.NDArray[np.float64]): Distance matrix (N x N).
        nout (int, optional): Number of radial points. Defaults to 100.
        smth (int, optional): Gaussian smoothing parameter. Defaults to 1600.
        max_r (float, optional): Maximum radius in Angstroms. Defaults to 3.0.
        decay_width (float, optional): Decay function width. Defaults to 2.0.
        decay_pos (float, optional): Decay starting position. Defaults to 6.0.

    Returns:
        Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
            - r: Radial grid points
            - g_array: RDF values at each radial point

    Example:
        >>> mol = Chem.MolFromSmiles("CCO")
        >>> AllChem.EmbedMolecule(mol)
        >>> distances = rdmolops.Get3DDistanceMatrix(mol)
        >>> atom = mol.GetAtomWithIdx(0)
        >>> r, rdf = get_atomic_rdf(atom, mol, distances)
    """

    r = np.linspace(0.8, max_r, num=nout)
    w = 1.0 - 1.0 / (1.0 + np.exp(-decay_width * (r - decay_pos)))
    atom_mass = atom.GetMass()
    atom_id = atom.GetIdx()
    g = []

    for at in mol.GetAtoms():
        nid = at.GetIdx()
        if nid == atom_id:
            continue
        n_mass = at.GetMass()
        wt = (atom_mass * n_mass) ** 0.5
        gs = np.array(w * wt * np.exp(-smth * (r - xyz[nid][atom_id]) ** 2))
        g.append(gs)

    g = np.sum(g, axis=0)
    g = np.nan_to_num(g)
    g_array = np.array(g).astype(np.float64)
    r = np.array(r).astype(np.float64)

    return r, g_array


def dict_to_vector(representation_dict):
    """
    Convert dictionary of features to flat vector.

    Args:
        representation_dict (dict): Dictionary with array values.

    Returns:
        np.ndarray: Concatenated flat vector of all dictionary values.
    """

    r = []
    for part in representation_dict:
        r = np.append(r, representation_dict[part])
    return np.asarray(r).astype(np.float32)


def num_radicals(mol: Chem.rdchem.Mol):
    """
    Count number of radical electrons in molecule.

    Args:
        mol (Chem.rdchem.Mol): RDKit molecule.

    Returns:
        int: Total number of radical electrons.
    """

    return Descriptors.NumRadicalElectrons(mol)


def carbenium_degree(mol: Chem.rdchem.Mol):
    """
    Calculate degree of carbocation (carbenium ion).

    Determines the substitution pattern (primary, secondary, tertiary)
    of positively charged carbon atoms.

    Args:
        mol (Chem.rdchem.Mol): RDKit molecule.

    Returns:
        int: Degree of carbocation (1=primary, 2=secondary, 3=tertiary),
            or None if no carbocation present.

    Example:
        >>> mol = Chem.MolFromSmiles("[CH3+]")
        >>> carbenium_degree(mol)
        0
    """

    for atom in mol.GetAtoms():
        if (atom.GetFormalCharge() == 1) and (atom.GetSymbol() == 'C'):
            degree = 0
            for neighbor in atom.GetNeighbors():
                if neighbor.GetSymbol() == 'C':
                    degree += 1
            return degree


def remove_atom_mapping(mol: Chem.rdchem.Mol):
    """
    Remove atom mapping numbers from molecule.

    Args:
        mol (Chem.rdchem.Mol): RDKit molecule with potential atom mappings.

    Returns:
        Chem.rdchem.Mol: Molecule with all atom properties cleared.
    """

    for atom in mol.GetAtoms():
        for key in atom.GetPropsAsDict():
            atom.ClearProp(key)

    return mol

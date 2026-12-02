"""Thermodynamic calculations and NASA polynomial fitting.

Provides functions for fitting heat capacity data to NASA polynomials,
calculating temperature-dependent enthalpies and entropies, and generating
Chemkin-compatible thermodynamic data files.
"""

import numpy as np
from scipy.optimize import curve_fit
from rdkit.Chem.rdchem import Mol
from typing import Union, Dict
import numpy.typing as npt


def cp_fit(temperatures: Union[npt.NDArray[np.float64], float],
           a1: float, a2: float, a3: float, a4: float, a5: float) -> Union[npt.NDArray[np.float64], float]:
    """
    Fourth-order polynomial function for heat capacity fitting.

    Args:
        temperatures: Temperature(s) in Kelvin.
        a1-a5: Polynomial coefficients.

    Returns:
        Heat capacity value(s).
    """

    return a1 + a2 * temperatures + a3 * temperatures ** 2 + a4 * temperatures ** 3 + a5 * temperatures ** 4


def enthalpy_fit(temperatures: Union[npt.NDArray[np.float64], float],
                 a1: float, a2: float, a3: float, a4: float, a5: float, a6: float) -> Union[npt.NDArray[np.float64], float]:
    """
    Integrated polynomial for enthalpy calculation from NASA coefficients.

    Args:
        temperatures: Temperature(s) in Kelvin.
        a1-a6: NASA polynomial coefficients.

    Returns:
        Enthalpy value(s).
    """

    return a1 * temperatures + (a2 / 2) * temperatures ** 2 + (a3 / 3) * temperatures ** 3 + \
        (a4 / 4) * temperatures ** 4 + (a5 / 5) * temperatures ** 5 + a6


def entropy_fit(
        temperatures: Union[npt.NDArray[np.float64], float],
        a1: float, a2: float, a3: float, a4: float, a5: float, a7: float
) -> Union[npt.NDArray[np.float64], float]:
    """
    Integrated polynomial for entropy calculation from NASA coefficients.

    Args:
        temperatures: Temperature(s) in Kelvin.
        a1-a5, a7: NASA polynomial coefficients.

    Returns:
        Entropy value(s).
    """

    return a1 * np.log(temperatures) + a2 * temperatures + (a3 / 2) * temperatures ** 2 + \
        (a4 / 3) * temperatures ** 3 + (a5 / 4) * temperatures ** 4 + a7


def get_cp_coefficients(temperatures: Union[float, npt.NDArray[np.float64]],
                        cp_values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """
    Calculate heat capacity coefficients using curve fitting.

    This function fits heat capacity data to a polynomial function of temperature
    using scipy's curve_fit method. It handles both single and multiple sets of
    heat capacity values.

    Args:
        temperatures (Union[float, npt.NDArray[np.float64]]): Temperature values in Kelvin.
        cp_values (npt.NDArray[np.float64]): Heat capacity values. Can be 1D or 2D array.

    Returns:
        npt.NDArray[np.float64]: Fitted polynomial coefficients (a1-a5).

    Example:
        >>> temps = np.array([298.15, 400, 500, 600])
        >>> cp = np.array([29.1, 31.2, 33.5, 35.1])
        >>> coeffs = get_cp_coefficients(temps, cp)
    """
    if len(cp_values.shape) > 1:
        coefficients = []
        for i in range(cp_values.shape[0]):
            popt, _ = curve_fit(cp_fit, temperatures, cp_values[i])
            coefficients.append(popt)
        coefficients_array = np.array(coefficients).T
    else:
        popt, _ = curve_fit(cp_fit, temperatures, cp_values)
        coefficients_array = np.array(popt)

    return coefficients_array


def get_nasa_coefficients(
        temperatures: Union[npt.NDArray[np.float64], float],
        h298: Union[npt.NDArray[np.float64]],
        s298: Union[npt.NDArray[np.float64]],
        cp_values: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:

    """
    Calculate NASA polynomial coefficients from thermodynamic data.

    Fits heat capacity data and adjusts integration constants to match
    known enthalpy and entropy at 298.15 K.

    Args:
        temperatures: Temperature array for Cp data.
        h298: Enthalpy of formation at 298.15 K (kcal/mol).
        s298: Entropy at 298.15 K (cal/mol·K).
        cp_values: Heat capacity values (cal/mol·K).

    Returns:
        np.ndarray: NASA coefficients [a1, a2, a3, a4, a5, a6, a7].

    Example:
        >>> temps = np.linspace(298.15, 1500, 50)
        >>> cp = np.array([...])  # Cp values
        >>> nasa = get_nasa_coefficients(temps, h298=-20.5, s298=45.2, cp_values=cp)
    """

    a1, a2, a3, a4, a5 = get_cp_coefficients(temperatures, cp_values * (4.184 / 8.314))
    a6 = h298 * (4.184 / 8.314) * 1000 - enthalpy_fit(298.15, a1, a2, a3, a4, a5, 0)
    a7 = s298 * (4.184 / 8.314) - entropy_fit(298.15, a1, a2, a3, a4, a5, 0)
    if len(cp_values.shape) > 1:
        return np.array([a1, a2, a3, a4, a5, a6, a7]).T
    else:
        return np.array([a1, a2, a3, a4, a5, a6[0], a7[0]])


def get_chemkin_file(name: str, smiles: str, method: str, mol: Mol,
                     nasa_coefficients: npt.NDArray[np.float64]) -> str:
    """
    Generate CHEMKIN-format thermodynamic data entry.

    Creates a properly formatted CHEMKIN thermo entry with NASA polynomials
    for use in combustion modeling software.

    Args:
        name (str): Species name (max 18 characters).
        smiles (str): SMILES representation.
        method (str): Computational method used.
        mol (Mol): RDKit molecule for atom counting.
        nasa_coefficients (npt.NDArray[np.float64]): NASA polynomial coefficients.

    Returns:
        str: Formatted CHEMKIN thermo entry.

    Raises:
        ValueError: If molecule has more than 4 different atom types.

    Example:
        >>> chemkin = get_chemkin_file("ETHANOL", "CCO", "G3MP2B3", mol, nasa_coeffs)
    """

    atom_dict = {}  # type: Dict[str, int]
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym in atom_dict:
            atom_dict[sym] += 1
        else:
            atom_dict[sym] = 1
    if len(atom_dict) > 4:
        raise ValueError("Chemkin format is only valid for molecules with up to 4 atom types.")
    else:
        num_types = len(atom_dict)

    chemkin = f"!\n! Filename: {name}\n! Smiles: {smiles}\n! method: {method}\n"
    chemkin += f"{name.upper(): <18}"
    chemkin += "      "
    for atom_type in atom_dict:
        chemkin += f"{atom_type: <2}{atom_dict[atom_type]: <3}"
    for i in range(4 - num_types):
        chemkin += "     "
    chemkin += "G   200.00    5000.00   1500.00    1\n"
    for i in range(5):
        formatted_coefficient = format_array(np.array(nasa_coefficients[i]))
        chemkin += formatted_coefficient
    chemkin += "    2\n"
    formatted_coefficient = format_array(np.array(nasa_coefficients[5]))
    chemkin += formatted_coefficient
    formatted_coefficient = format_array(np.array(nasa_coefficients[6]))
    chemkin += formatted_coefficient
    for i in range(3):
        formatted_coefficient = format_array(np.array(nasa_coefficients[i]))
        chemkin += formatted_coefficient
    chemkin += "    3\n"
    for i in range(3, len(nasa_coefficients)):
        formatted_coefficient = format_array(np.array(nasa_coefficients[i]))
        chemkin += formatted_coefficient
    chemkin += "                   4\n"
    return chemkin


def format_array(arr: npt.NDArray[np.float64], decimals: int = 8) -> str:
    """
    Format array for CHEMKIN output with scientific notation.

    Args:
        arr: Array to format.
        decimals (int): Number of decimal places. Defaults to 8.

    Returns:
        str: Formatted string with scientific notation.
    """

    formatted_arr = np.array2string(arr, formatter={'float_kind': lambda x: ("{: ." + str(decimals) + "e}").format(x)})
    return formatted_arr.replace('\n', ', ')

"""Utility functions for Gaussian mixture model feature extraction.

Provides helper functions for organizing geometric features into dictionaries
and computing Gaussian distributions for molecular descriptors.
"""

from collections import defaultdict
import numpy as np


def get_dict(values, value_names, min_values: int = 1):
    """Group values by their names into a dictionary.

    Creates a dictionary mapping each unique name to a list of corresponding
    values, filtering out groups with fewer than min_values entries.

    Args:
        values: List of numeric values to group.
        value_names: List of names/keys corresponding to each value.
        min_values: Minimum number of values required to keep a group.
            Defaults to 1.

    Returns:
        dict: Dictionary mapping names to lists of values, excluding
            groups with fewer than min_values entries.

    Example:
        >>> get_dict([1.5, 1.6, 2.0], ["CC", "CC", "CO"], min_values=2)
        {'CC': [1.5, 1.6]}
    """
    value_dict = defaultdict(list)
    for name, value in zip(value_names, values):
        value_dict[name].append(value)

    value_dict = dict(value_dict)

    new_value_dict = {}
    for key in value_dict:
        if len(value_dict[key]) > min_values:
            new_value_dict[key] = value_dict[key]

    return new_value_dict


def geometry_type(feature_name):
    """Determine the geometry type and unit from a feature name.

    Infers whether a feature represents a distance, angle, or dihedral angle
    based on the number of uppercase letters in its name.

    Args:
        feature_name: Feature identifier (e.g., "CC" for distance,
            "CCC" for angle, "CCCC" for dihedral).

    Returns:
        tuple: (metric, unit) where metric is "Distance", "Angle", or
            "Dihedral Angle", and unit is "Å" or "deg".

    Example:
        >>> geometry_type("CCCC")
        ('Dihedral Angle', 'deg')
    """
    type_feature = sum(1 for c in feature_name if c.isupper())
    if type_feature == 4:
        metric = "Dihedral Angle"
        unit = "deg"
    elif type_feature == 3:
        metric = "Angle"
        unit = "deg"
    else:
        metric = "Distance"
        unit = "Å"
    return metric, unit


def gauss(x, x0, sigma):
    """Compute normalized Gaussian distribution values.

    Args:
        x: Input value(s) at which to evaluate the Gaussian.
        x0: Mean (center) of the Gaussian distribution.
        sigma: Standard deviation of the Gaussian distribution.

    Returns:
        float or ndarray: Gaussian probability density at x.
    """
    return (1/(sigma*np.sqrt(2 * np.pi))) * np.exp(-(x - x0)**2 / (2 * sigma**2))

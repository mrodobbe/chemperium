"""Histogram and Gaussian Mixture Model fitting for molecular features.

Provides classes for creating histograms of geometric features and fitting
Gaussian Mixture Models for GauL-HDAD fingerprint generation.
"""

from sklearn.mixture import GaussianMixture
from chemperium.gaussian.utils import get_dict
from chemperium.postprocessing.plots import gmm_plot, histogram_plot
from chemperium.inp import InputArguments
import os
import numpy as np
import numpy.typing as npt
from typing import Union
from joblib import Parallel, delayed


def split_histograms(bond: str, bond_length: float) -> str:
    """
    Categorize bond types based on bond length ranges.

    Divides CC, CO, and CN bonds into subcategories based on their lengths
    to better capture different bonding environments (single, double, aromatic, etc.).

    Args:
        bond (str): Bond type string (e.g., "CC", "CO", "CN").
        bond_length (float): Bond length in Angstroms.

    Returns:
        str: Categorized bond type (e.g., "C1" for triple CC bond).

    Note:
        This function uses predefined ranges optimized for organic molecules.
        Other bond types are returned unchanged.

    Example:
        >>> split_histograms("CC", 1.2)
        'C1'  # Triple bond range
    """

    if bond == "CC":
        if bond_length < 1.206:
            bond = "C1"
        elif bond_length < 1.325:
            bond = "C2"
        elif bond_length < 1.365:
            bond = "C3"
        elif bond_length < 1.465:
            bond = "C5"
        elif bond_length < 1.8:
            bond = "C6"
        elif bond_length < 2.73:
            bond = "C8"
        elif bond_length < 2.95:
            bond = "C9"
        elif bond_length < 4.0:
            bond = "CX"
        else:
            bond = "CY"
    elif bond == "CO":
        if bond_length < 1.27:
            bond = "O1"
        elif bond_length < 1.40:
            bond = "O2"
        elif bond_length < 2.0:
            bond = "O3"
        elif bond_length < 2.27:
            bond = "O4"
        elif bond_length < 2.67:
            bond = "O5"
        elif bond_length < 3.9:
            bond = "O6"
        else:
            bond = "O7"
    elif bond == "CN":
        if bond_length < 1.2:
            bond = "N1"
        elif bond_length < 1.3:
            bond = "N2"
        elif bond_length < 1.4:
            bond = "N3"
        elif bond_length < 1.8:
            bond = "N4"
        else:
            bond = "N5"

    return bond


class Histograms:
    """Container for molecular geometry histograms.

    Creates and optionally visualizes histograms of geometric features
    (distances, angles, dihedrals) grouped by atom type combinations.

    Args:
        values: List of geometric feature values.
        value_names: List of feature identifiers (e.g., "CC", "CCC").
        inp: Configuration with plotting settings.

    Attributes:
        histogram_dict: Dictionary mapping feature names to value lists.
    """

    def __init__(self, values: list, value_names: list, inp: InputArguments):
        """Initialize and (optionally) plot histograms.

        Args:
            values: List of geometric feature values.
            value_names: List of feature identifiers (e.g. ``"CC"``,
                ``"CCC"``).
            inp: :class:`InputArguments` providing plot/save settings; if
                ``inp.plot_hist`` is true, histograms are written to
                ``inp.save_dir/hist`` immediately.
        """
        self.values = values
        self.value_names = value_names
        self.histogram_dict = get_dict(values, value_names, min_values=10)
        self.inp = inp
        if self.inp.plot_hist:
            self.make_histograms()

    def make_histograms(self):
        """Generate and save histogram plots for all feature types."""
        print("Plotting histograms.")
        for key in self.histogram_dict:
            histogram_plot(np.asarray(self.histogram_dict[key]).astype(np.float32), key, self.inp)
        print(f"Stored all histograms in {os.path.join(str(self.inp.save_dir), 'hist')}.")


class Gaussian:
    """Gaussian Mixture Model fitting for molecular geometry features.

    Fits GMMs to distributions of geometric features to create the GauL-HDAD
    molecular descriptor. Supports parallel processing for efficiency.

    Args:
        inp: Configuration with GMM parameters (tol, max_iter, processors).

    Attributes:
        gmm_dict: Dictionary mapping feature names to fitted GMM objects.
        tol: GMM convergence tolerance.
        max_iter: Maximum GMM iterations.
    """

    def __init__(self, inp: InputArguments):
        """Initialize the GMM fitter.

        Args:
            inp: :class:`InputArguments` providing GMM hyperparameters
                (``tol``, ``max_iter``, ``processors``) and plot/save
                settings.
        """
        self.inp = inp
        self.tol = inp.tol
        self.max_iter = inp.max_iter
        self.ll_dict = {}
        self.gmm_dict = {}
        self.n_jobs = inp.processors

    def gaussian_mixture_model(
            self,
            num_peaks: int,
            values: list,
            means_init: Union[None, npt.NDArray[np.float32]] = None
    ):
        """
        Fit a Gaussian Mixture Model to feature values.

        Args:
            num_peaks (int): Number of Gaussian components.
            values (list): Feature values to fit.
            means_init: Initial means for GMM components. Defaults to None.

        Returns:
            GaussianMixture: Fitted GMM object.
        """
        gmm = GaussianMixture(num_peaks, means_init=means_init, tol=self.tol, max_iter=self.max_iter,
                              random_state=getattr(self.inp, "seed", None))
        gmm.fit(np.array(values).reshape(-1, 1))

        return gmm

    def run_gmm(self, geometry_dict: dict, key: str):
        """
        Run GMM fitting for a specific feature type.

        Automatically determines number of peaks based on feature type:
        4 uppercase letters (dihedrals) use 5 peaks, others use 3.

        Args:
            geometry_dict (dict): Dictionary of feature values by type.
            key (str): Feature type key (e.g., "CC", "CCC", "CCCC").

        Returns:
            GaussianMixture: Fitted GMM for the specified feature.
        """
        uppercase_count = sum(1 for char in key if char.isupper())
        if uppercase_count == 4:
            num_peaks = 5
            means_init = np.array([-180, -120, 0, 120, 180]).reshape(-1, 1)
        else:
            num_peaks = 3
            means_init = None

        values = geometry_dict[key]
        gmm_results = self.gaussian_mixture_model(num_peaks, values, means_init)

        return gmm_results

    def cluster(self, geometry_dict: dict):
        """
        Fit GMMs for all feature types in the geometry dictionary.

        Runs GMM fitting in parallel if multiple processors configured.
        Results are stored in self.gmm_dict and optionally visualized.

        Args:
            geometry_dict (dict): Dictionary mapping feature types to value lists.
        """
        if self.n_jobs > 1:
            gmm_info = Parallel(n_jobs=self.n_jobs)(delayed(self.run_gmm)(geometry_dict, key)
                                                    for key in geometry_dict)
        else:
            gmm_info = [self.run_gmm(geometry_dict, key) for key in geometry_dict]

        for i, key in enumerate(geometry_dict):
            self.gmm_dict[key] = gmm_info[i]

        self.visualize(geometry_dict)
        self.save_gmm_dict()

    def visualize(self, geometry_dict: dict):
        """
        Generate GMM visualization plots if configured.

        Args:
            geometry_dict (dict): Dictionary of feature values for plotting.
        """
        if self.inp.plot_gmm:
            print("Plot gaussian mixture models.")
            for key in self.gmm_dict:
                gmm_plot(
                    self.gmm_dict[key],
                    np.asarray(geometry_dict[key]).astype(np.float32),
                    key,
                    self.inp
                )

    def save_gmm_dict(self):
        """Save fitted GMM dictionary to JSON file."""
        from chemperium.utils.safe_io import save_gmm_dict_json
        save_gmm_dict_json(self.gmm_dict, os.path.join(str(self.inp.save_dir), "gmm_dictionary.json"))

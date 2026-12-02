"""GauL-HDAD feature vector generation.

Provides classes for generating molecular feature vectors using Gaussian
Mixture Model probabilities from geometric features (distances, angles, dihedrals).
"""

import json
import numpy as np
from chemperium.gaussian.molecular_geometry import GaulMolecule
from chemperium.features.calc_features import num_radicals, carbenium_degree, one_hot_vector, dict_to_vector
from chemperium.inp import InputArguments
from importlib import resources
from typing import List
import numpy.typing as npt
from rdkit.Chem import Mol


def get_dad_dict(radius: int = 2):
    """
    Load pre-computed Distance-Angle-Dihedral topological dictionary.

    Args:
        radius (int, optional): Topological radius. Defaults to 2.

    Returns:
        dict: Dictionary mapping topological environments to indices.
    """

    with resources.path(
            "chemperium.json", f"dad_topological_dict_{radius}.json"
    ) as path:
        with open(path, "r") as f:
            dad_topological_dict = json.load(f)

    return dad_topological_dict


def get_dihedral_dict(radius: int = 2):
    """
    Load pre-computed dihedral topological dictionary.

    Args:
        radius (int, optional): Topological radius. Defaults to 2.

    Returns:
        dict: Dictionary mapping dihedral environments to indices.
    """

    with resources.path(
            "chemperium.json", f"dihedral_topological_dict_{radius}.json"
    ) as path:
        with open(path, "r") as f:
            dihedral_topological_dict = json.load(f)

    return dihedral_topological_dict


class MolFeatureVector:
    """
    Molecular feature vector generator using Gaussian Mixture Models.

    Creates fixed-length feature vectors by fitting molecular geometries
    to pre-trained GMM distributions.
    """

    def __init__(self, mol: GaulMolecule, gmm_dict: dict, inp: InputArguments):
        """Initialize and build the molecular feature vector.

        Args:
            mol: :class:`GaulMolecule` providing the geometric features.
            gmm_dict: Mapping of feature name to a fitted GMM (or the zero
                vector layout when the feature is absent).
            inp: :class:`InputArguments` controlling which optional molecular
                features (radicals, carbocations, ...) are appended.
        """
        self.mol = mol
        self.gmm_dict = gmm_dict
        self.inp = inp
        self.vector = None
        self.vector = self.construct_vector()

    def construct_vector(self):
        """
        Construct the complete molecular feature vector.

        Combines GMM probabilities for all geometric features and optionally
        adds molecular-level features like radical count.

        Returns:
            np.ndarray: Complete feature vector.
        """

        name_features = self.mol.name_all_features
        features = self.mol.all_features
        representation_dict = {}
        for key in self.gmm_dict.keys():
            type_feature = sum(1 for c in key if c.isupper())
            if type_feature == 4:
                representation_dict[key] = np.zeros(5).astype(np.float32)
            else:
                representation_dict[key] = np.zeros(3).astype(np.float32)
        self.vector = dict_to_vector(representation_dict)

        for i in range(len(features)):
            if name_features[i] in self.gmm_dict.keys():
                f = GeometricFeatureVector(name_features[i], features[i], self.gmm_dict)
                f.construct_vector()
                self.vector = np.add(self.vector, f.vector)

        self.add_molecular_features()

        return self.vector

    def add_molecular_features(self):
        """
        Add molecular-level features to the vector.

        Appends radical count and/or carbocation degree based on configuration.
        """

        if self.inp.radicals:
            self.vector = np.append(self.vector, np.array([num_radicals(self.mol.molecule)]))
        if self.inp.carbenium:
            self.vector = np.append(self.vector, one_hot_vector(carbenium_degree(self.mol.molecule), 3))

    def get_vector_length(self):
        """
        Get the length of the feature vector.

        Returns:
            int: Vector dimension.
        """

        return len(self.vector)

    def get_vector(self):
        """
        Get the computed feature vector.

        Returns:
            np.ndarray: Feature vector.
        """

        return self.vector


class GeometricFeatureVector:
    """
    Single geometric feature vector using GMM probabilities.

    Converts a single geometric measurement (distance/angle/dihedral)
    into a probability vector using pre-trained GMMs.
    """

    def __init__(self, feature: str, value: float, gmm_dict: dict):
        """Initialize a single geometric feature vector.

        Args:
            feature: Feature name (key into ``gmm_dict``).
            value: Scalar geometric measurement (distance, angle, or dihedral).
            gmm_dict: Mapping of feature name to a fitted GMM used to compute
                component-membership probabilities.
        """
        self.feature = feature
        self.gmm_dict = gmm_dict
        self.value = np.array([[value]])
        self.theta_dict = self.gmm_dict[self.feature]
        self.vector = []
        self.representation_dict = {}
        for key in gmm_dict:
            type_feature = sum(1 for c in key if c.isupper())
            if type_feature == 4:
                self.representation_dict[key] = np.zeros(5).astype(np.float32)
            else:
                self.representation_dict[key] = np.zeros(3).astype(np.float32)

    def construct_vector(self):
        """
        Construct probability vector for the geometric feature.

        Uses GMM predict_proba to convert the scalar measurement into
        a probability distribution over GMM components.
        """

        if self.feature in self.gmm_dict:
            gmm = self.gmm_dict[self.feature]
            self.representation_dict[self.feature] = gmm.predict_proba(self.value).reshape(-1).astype(np.float32)

        self.vector = dict_to_vector(self.representation_dict)


class MixtureFeatureVector:
    """
    Feature vector for chemical mixtures.

    Combines individual molecular feature vectors weighted by composition.
    """

    def __init__(self, smiles_list: list, composition: np.ndarray, representation_dict: dict):
        """Initialize and build the mixture feature vector.

        Args:
            smiles_list: SMILES strings of the mixture components.
            composition: Mole-fraction (or other normalised) weights for each
                component, in the same order as ``smiles_list``.
            representation_dict: Mapping ``smiles -> precomputed vector``.
        """
        self.smiles_list = smiles_list
        self.composition = composition
        self.representation_dict = representation_dict
        self.representation_list = [representation_dict[smiles] for smiles in smiles_list]
        self.vector = np.zeros(len(self.representation_list[0]))
        self.vector = self.construct_vector()

    def construct_vector(self):
        """
        Construct mixture feature vector.

        Performs composition-weighted average of component vectors.

        Returns:
            np.ndarray: Mixture feature vector.

        Example:
            >>> smiles = ["CCO", "CC(=O)C"]
            >>> composition = np.array([0.7, 0.3])
            >>> rep_dict = {"CCO": vec1, "CC(=O)C": vec2}
            >>> mixture = MixtureFeatureVector(smiles, composition, rep_dict)
            >>> vec = mixture.construct_vector()
        """

        for i in range(len(self.composition)):
            comp = self.composition[i]
            vec = self.representation_list[i]
            self.vector = np.add(self.vector, comp*vec)

        return self.vector


class ReactionFeatureVector:
    """
    Feature vector for chemical reactions.

    Combines reactant and product vectors with stoichiometric coefficients.
    """

    def __init__(self, smiles_list: list, stoichiometry: list, representation_dict: dict):
        """Initialize and build the reaction feature vector.

        Args:
            smiles_list: SMILES strings of reactants and products combined.
            stoichiometry: Signed stoichiometric coefficients (positive for
                products, negative for reactants) aligned with ``smiles_list``.
            representation_dict: Mapping ``smiles -> precomputed vector``.
                Missing entries fall back to a zero vector with a warning.
        """
        self.smiles_list = smiles_list
        self.stoichiometry = stoichiometry
        self.representation_dict = representation_dict
        self.representation_list = []
        for smiles in self.smiles_list:
            try:
                self.representation_list.append(representation_dict[smiles])
            except KeyError:
                random_representation = representation_dict[list(representation_dict)[0]]
                representation = np.array([0.0 for _ in random_representation])
                self.representation_list.append(representation)
                print(f"\nWARNING! Representation for {smiles} could not be obtained.\n")
        # self.representation_list = [representation_dict[smiles] for smiles in smiles_list]
        self.vector = np.zeros(len(self.representation_list[0]))
        self.vector = self.construct_vector()

    def construct_vector(self):
        """
        Construct reaction feature vector.

        Uses stoichiometry-weighted sum where products have positive
        coefficients and reactants have negative coefficients.

        Returns:
            np.ndarray: Reaction feature vector.

        Note:
            Missing molecules are replaced with zero vectors.

        Example:
            >>> smiles = ["CCO", "CC(=O)C", "C(=O)CC"]  # A + B -> C
            >>> stoich = [-1, -1, 1]
            >>> reaction = ReactionFeatureVector(smiles, stoich, rep_dict)
        """

        for i in range(len(self.stoichiometry)):
            comp = self.stoichiometry[i]
            vec = self.representation_list[i]
            self.vector = np.add(self.vector, comp*vec)

        return self.vector


class Featurizer:
    """
    Batch molecular featurizer for GauL-HDAD fingerprints.

    Processes multiple molecules to extract geometric features for
    GMM fitting and fingerprint generation.
    """

    def __init__(self, molecule_list: npt.NDArray[Mol], import_type: str, inp: InputArguments):
        """Initialize the batch featurizer and extract features eagerly.

        Args:
            molecule_list: Array of RDKit ``Mol`` objects (or SMILES, depending
                on ``import_type``).
            import_type: Source format of ``molecule_list`` — for example
                ``"smiles"`` or ``"xyz"`` — used by :class:`GaulMolecule`.
            inp: :class:`InputArguments` controlling which geometric features
                are extracted.
        """
        self.molecule_list = molecule_list
        self.all_features = []
        self.name_all_features = []
        self.import_type = import_type
        self.inp = inp
        self.molecules = []
        self.bad_molecules = []
        self.get_all_features()

    def get_all_features(self):
        """
        Extract geometric features from all molecules.

        Processes each molecule to extract distances, angles, and dihedrals
        based on configuration. Tracks failed molecules separately.

        Populates:
            - self.all_features: Combined list of all feature values
            - self.name_all_features: Combined list of all feature names
            - self.molecules: List of successfully processed GaulMolecule objects
            - self.bad_molecules: List of SMILES that failed processing
        """

        print("Collecting all molecular geometry features...")
        for molecule in self.molecule_list:
            m = GaulMolecule(molecule, self.import_type, self.inp)
            if self.inp.fingerprint == "hdad":
                m.get_all_features()
                m.get_conformer()
                if not m.bad_molecule:
                    self.all_features += m.all_features
                    self.name_all_features += m.name_all_features
                    self.molecules.append(m)
                else:
                    self.bad_molecules.append(m.get_smiles())
            else:
                if not m.bad_molecule:
                    self.molecules.append(m)
                else:
                    self.bad_molecules.append(m.get_smiles())

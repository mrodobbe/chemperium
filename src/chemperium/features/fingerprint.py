"""Molecular fingerprint calculators.

Provides fingerprint classes for generating molecular descriptors:
- RDF: Radial Distribution Function fingerprints (3D)
- Morgan: Morgan/ECFP circular fingerprints
- MACCS: MACCS structural keys
"""

from rdkit import Chem
from rdkit.Chem import Mol, Atom, rdMolTransforms, MACCSkeys, AllChem, rdFingerprintGenerator
from chemperium.features.featurize import get_molecular_features
import numpy as np
import numpy.typing as npt
from typing import Any


class RDF:
    """
    Radial Distribution Function (RDF) fingerprint calculator.

    Computes RDF-based molecular fingerprints by analyzing pairwise atomic
    distances weighted by atomic masses. Useful for capturing 3D structural
    information in a rotation-invariant manner.
    """

    def __init__(self, molecule: Mol):
        """Initialize the RDF fingerprint calculator.

        Args:
            molecule: RDKit ``Mol`` with an embedded 3D conformer.
        """
        self.molecule = molecule
        self.num_atoms = self.molecule.GetNumAtoms()
        self.conformer = self.molecule.GetConformer()
        self.distance_masses = [[]]

    def get_rdf_distances(self):
        """
        Calculate all pairwise distances and element pairs in the molecule.

        Returns:
            Tuple[List[float], List[str]]:
                - distances: List of interatomic distances
                - name_distances: List of sorted element pair strings (e.g., "CH", "CC")
        """

        distances = []
        name_distances = []

        for i in range(self.num_atoms):
            atom_1 = self.molecule.GetAtomWithIdx(i)
            element_1 = atom_1.GetSymbol()
            for j in range(i + 1, self.num_atoms):
                atom_2 = self.molecule.GetAtomWithIdx(j)
                element_2 = atom_2.GetSymbol()
                distance = rdMolTransforms.GetBondLength(self.conformer, i, j)
                name_distance = "".join(sorted([element_1, element_2]))
                distances += [distance]
                name_distances += [name_distance]
                self.distance_masses.append([atom_1.GetMass(), atom_2.GetMass()])

        self.distance_masses.pop(0)

        return distances, name_distances

    def make_fingerprint(
            self,
            nout=400,
            smth=1600,
            max_r=8,
            decay_width=2,
            decay_pos=6,
            add_mfd: bool = False
    ) -> npt.NDArray[Any]:
        """
        Generate RDF fingerprint for the molecule.

        Creates a continuous radial distribution function by placing Gaussian
        functions at each pairwise distance, weighted by atomic masses.

        Args:
            nout (int, optional): Number of points in output vector. Defaults to 400.
            smth (int, optional): Smoothing parameter (inverse width of Gaussians).
                Defaults to 1600.
            max_r (float, optional): Maximum distance to consider in Angstroms.
                Defaults to 8.
            decay_width (float, optional): Width of decay function. Defaults to 2.
            decay_pos (float, optional): Position where decay starts. Defaults to 6.
            add_mfd (bool, optional): Whether to append molecular features.
                Defaults to False.

        Returns:
            npt.NDArray[Any]: RDF fingerprint vector of length nout (or nout+13 if add_mfd=True).

        Example:
            >>> mol = Chem.MolFromSmiles("CCO")
            >>> AllChem.EmbedMolecule(mol)
            >>> rdf = RDF(mol)
            >>> fp = rdf.make_fingerprint(nout=200, add_mfd=True)
        """

        distances, name_distances = self.get_rdf_distances()
        dist = np.asarray(distances).astype(np.float64)
        mw = self.distance_masses

        r = np.linspace(0.8, max_r, num=nout)
        w = 1.0 - 1.0 / (1.0 + np.exp(-decay_width * (r - decay_pos)))
        g = []

        for i in range(len(dist)):
            wt = (mw[i][0] * mw[i][1]) ** 0.5
            gs = np.array(w * wt * np.exp(-smth * (r - dist[i]) ** 2))
            g.append(gs)
        g = np.asarray(g)
        g = np.sum(g, axis=0)

        if add_mfd:
            mfd = get_molecular_features(self.molecule, None)
            g = np.concatenate([g, mfd])

        return g


class MACCS:
    """MACCS keys fingerprint calculator."""

    def __init__(self, molecule: Mol):
        """Initialize the MACCS keys fingerprint calculator.

        Args:
            molecule: RDKit ``Mol``.
        """
        self.molecule = molecule

    def make_fingerprint(self) -> npt.NDArray[Any]:
        """
        Generate MACCS keys fingerprint.

        Returns:
            npt.NDArray[Any]: Binary fingerprint vector of length 167.

        Example:
            >>> mol = Chem.MolFromSmiles("CCO")
            >>> maccs = MACCS(mol)
            >>> fp = maccs.make_fingerprint()
        """

        # Standard MACCS keys: on the molecule without explicit hydrogen atoms
        return np.array(MACCSkeys.GenMACCSKeys(Chem.RemoveHs(self.molecule)))


class Morgan:
    """Morgan (circular) fingerprint calculator."""

    def __init__(self, molecule: Mol, radius: int = 2, bits: int = 1024):
        """Initialize the Morgan fingerprint calculator.

        Args:
            molecule: RDKit ``Mol``.
            radius: Morgan radius (ECFP\\ :sub:`2*radius`). Defaults to 2.
            bits: Size of the folded fingerprint. Defaults to 1024.
        """
        self.molecule = molecule
        self.radius = radius
        self.bits = bits

    def make_fingerprint(self) -> npt.NDArray[Any]:
        """
        Generate Morgan fingerprint.

        Returns:
            npt.NDArray[Any]: Binary fingerprint vector of specified bit length.

        Example:
            >>> mol = Chem.MolFromSmiles("CCO")
            >>> morgan = Morgan(mol, radius=2, bits=2048)
            >>> fp = morgan.make_fingerprint()
        """
        fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=self.radius, includeChirality=True, fpSize=self.bits)
        # Standard ECFP: on the molecule without explicit hydrogen atoms
        fp = fpgen.GetFingerprint(Chem.RemoveHs(self.molecule))
        fp = np.array(fp)
        return fp


class SymmetryFunctions:
    """
    Symmetry function fingerprint calculator.

    Alternative to RDF using cosine cutoff functions instead of exponential decay.
    """

    def __init__(self, molecule: Mol):
        """Initialize the symmetry-function fingerprint calculator.

        Args:
            molecule: RDKit ``Mol`` with an embedded 3D conformer.
        """
        self.molecule = molecule
        self.num_atoms = self.molecule.GetNumAtoms()
        self.conformer = self.molecule.GetConformer()
        self.distance_masses = [[]]

    def get_rdf_distances(self):
        """Calculate all pairwise distances and element pairs in the molecule.

        Returns:
            Tuple of (distances, name_distances) where ``distances`` is a list
            of interatomic distances in Angstroms and ``name_distances`` is a
            list of sorted element-pair strings (e.g. ``"CH"``, ``"CC"``).
        """

        distances = []
        name_distances = []

        for i in range(self.num_atoms):
            atom_1 = self.molecule.GetAtomWithIdx(i)
            element_1 = atom_1.GetSymbol()
            for j in range(i + 1, self.num_atoms):
                atom_2 = self.molecule.GetAtomWithIdx(j)
                element_2 = atom_2.GetSymbol()
                distance = rdMolTransforms.GetBondLength(self.conformer, i, j)
                name_distance = "".join(sorted([element_1, element_2]))
                distances += [distance]
                name_distances += [name_distance]
                self.distance_masses.append([atom_1.GetMass(), atom_2.GetMass()])

        self.distance_masses.pop(0)

        return distances, name_distances

    def make_fingerprint(self, nout=400, smth=1600, max_r=8) -> npt.NDArray[Any]:
        """
        Generate symmetry function fingerprint.

        Similar to RDF but uses cosine cutoff function for weighting.

        Args:
            nout (int, optional): Number of output points. Defaults to 400.
            smth (int, optional): Smoothing parameter. Defaults to 1600.
            max_r (float, optional): Maximum distance in Angstroms. Defaults to 8.

        Returns:
            npt.NDArray[Any]: Symmetry function fingerprint vector.
        """

        distances, name_distances = self.get_rdf_distances()
        dist = np.asarray(distances).astype(np.float64)
        mw = self.distance_masses

        r = np.linspace(0.8, max_r, num=nout)
        w = 0.5 * (1 + np.cos(np.pi * r / max_r))
        g = []

        for i in range(len(dist)):
            wt = (mw[i][0] * mw[i][1]) ** 0.5
            gs = np.array(w * wt * np.exp(-smth * (r - dist[i]) ** 2))
            g.append(gs)
        g = np.asarray(g)
        g = np.sum(g, axis=0)

        return g

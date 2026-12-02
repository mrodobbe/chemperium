"""Molecular geometry analysis for GauL-HDAD fingerprints.

Provides the GaulMolecule class for extracting geometric features
(distances, angles, dihedrals) from 3D molecular structures.
"""

from rdkit import Chem
from rdkit.Chem import Mol, rdMolTransforms, rdmolops, AllChem
from chemperium.gaussian.histogram import split_histograms
from chemperium.inp import InputArguments
from itertools import permutations


class GaulMolecule:
    """
    Molecular geometry analyzer for GauL-HDAD fingerprint generation.

    Extracts and analyzes geometric features (distances, angles, dihedrals)
    from 3D molecular structures for use in Gaussian Mixture Model fitting.
    """

    def __init__(self, molecule: Chem.rdchem.Mol, import_type: str, inp: InputArguments):
        """Initialize the molecular geometry analyzer.

        Args:
            molecule: RDKit ``Mol`` (already containing 3D coordinates or to
                be embedded later via :meth:`optimize_geometry`).
            import_type: Source format identifier (e.g. ``"smiles"`` or
                ``"xyz"``) used to decide how features are extracted.
            inp: :class:`InputArguments` selecting which geometric features
                (distances, angles, dihedrals) to include.
        """
        self.inp = inp
        self.bad_molecule = False
        self.molecule = molecule
        self.conformer = molecule
        #  self.get_conformer()
        self.import_type = import_type
        self.num_atoms = 0
        self.get_num_atoms()
        self.distance_matrix = [[]]
        self.distances = []
        self.name_distances = []
        self.angles = []
        self.name_angles = []
        self.dihedrals = []
        self.name_dihedrals = []
        self.all_features = []
        self.name_all_features = []
        self.distance_masses = [[]]
        self.include_distances = inp.distances
        self.include_angles = inp.angles
        self.include_dihedrals = inp.dihedrals

    def optimize_geometry(self):
        """
        Optimize molecular geometry using MMFF94.

        Embeds the molecule in 3D space and performs force field optimization.
        Sets self.bad_molecule=True if optimization fails.

        Returns:
            GaulMolecule: Self for method chaining.

        Note:
            Uses ETKDGv3 for initial embedding with small ring torsion corrections.
        """

        mol = Chem.AddHs(self.molecule)
        params = AllChem.ETKDGv3()
        params.useSmallRingTorsions = True
        try:
            em = AllChem.EmbedMolecule(mol, params=params)
            if em < 0:
                emr = AllChem.EmbedMolecule(mol, useRandomCoords=True)
                if emr < 0:
                    smi = Chem.MolToSmiles(self.molecule)
                    print(f"Molecule {smi} cannot be embedded.")
                    self.bad_molecule = True
        except RuntimeError:
            self.bad_molecule = True
            smi = Chem.MolToSmiles(self.molecule)
            print(f"Molecule {smi} cannot be embedded.")

        if not self.bad_molecule:
            AllChem.MMFFOptimizeMolecule(mol, maxIters=10000)
            self.molecule = mol
            self.get_conformer()
        return self

    def get_smiles(self, remove_hs=False):
        """
        Get SMILES representation of the molecule.

        Args:
            remove_hs (bool, optional): Whether to remove hydrogens. Defaults to False.

        Returns:
            str: SMILES string.
        """

        if remove_hs:
            mol = Chem.RemoveHs(self.molecule)
        else:
            mol = self.molecule
        return Chem.MolToSmiles(mol)

    def get_inchi(self):
        """
        Get InChI representation of the molecule.

        Returns:
            str: InChI string.
        """

        return Chem.MolToInchi(self.molecule)

    def get_conformer(self):
        """Store the molecule's 3D conformer for geometry calculations."""
        self.conformer = self.molecule.GetConformer()

    def get_num_atoms(self):
        """Store the total number of atoms in the molecule."""
        self.num_atoms = self.molecule.GetNumAtoms()

    def get_distance_matrix(self):
        """
        Calculate 3D distance matrix for all atom pairs.

        Populates self.distance_matrix with pairwise distances.
        """

        self.distance_matrix = rdmolops.Get3DDistanceMatrix(self.molecule)

    def get_distances(self):
        """
        Extract all pairwise distances with element labels.

        Applies split_histograms categorization to CC, CO, and CN bonds.

        Returns:
            Tuple[List[float], List[str]]:
                - distances: List of all pairwise distances
                - name_distances: List of categorized element pair strings
        """

        self.distances = []
        self.name_distances = []

        for i in range(self.num_atoms):
            atom_1 = self.molecule.GetAtomWithIdx(i)
            element_1 = atom_1.GetSymbol()
            for j in range(i+1, self.num_atoms):
                atom_2 = self.molecule.GetAtomWithIdx(j)
                element_2 = atom_2.GetSymbol()
                distance = self.distance_matrix[i][j]
                name_distance = "".join(sorted([element_1, element_2]))
                name_distance = split_histograms(name_distance, distance)
                self.distances += [distance]
                self.name_distances += [name_distance]

        return self.distances, self.name_distances

    def get_angles(self):
        """
        Extract all bond angles from molecular structure.

        Finds all connected atom triplets and calculates angles.
        Avoids duplicate angle measurements.

        Returns:
            Tuple[List[float], List[str]]:
                - angles: List of angles in degrees
                - name_angles: List of sorted element triplet strings
        """

        self.angles = []
        self.name_angles = []
        previous_angles = []

        for i in range(self.num_atoms):
            atom_1 = self.molecule.GetAtomWithIdx(i)
            element_1 = atom_1.GetSymbol()
            for j in range(self.num_atoms):
                if i == j:
                    continue
                atom_2 = self.molecule.GetAtomWithIdx(j)
                element_2 = atom_2.GetSymbol()
                for k in range(self.num_atoms):
                    if k == i or k == j:
                        continue
                    atom_3 = self.molecule.GetAtomWithIdx(k)
                    element_3 = atom_3.GetSymbol()
                    combination = [i, j, k]
                    name_angle = "".join(sorted([element_1, element_2, element_3]))
                    angle_permutations = list(permutations(combination))
                    for permutation in angle_permutations:
                        if list(permutation) in previous_angles:
                            continue

                        if self.molecule.GetBondBetweenAtoms(
                                int(permutation[0]), int(permutation[1])
                        ) is not None and self.molecule.GetBondBetweenAtoms(
                            int(permutation[1]), int(permutation[2])
                        ) is not None:
                            corner = rdMolTransforms.GetAngleDeg(
                                self.conformer,
                                int(permutation[0]),
                                int(permutation[1]),
                                int(permutation[2])
                            )
                            self.angles.append(corner)
                            self.name_angles.append(name_angle)
                            previous_angles.append(list(permutation))
                            previous_angles.append([permutation[2], permutation[1], permutation[0]])

        return self.angles, self.name_angles

    def get_dihedrals(self):
        """
        Extract all dihedral angles from molecular structure.

        Finds all connected atom quartets and calculates dihedral angles.
        Handles both linear (A-B-C-D) and branched (B-A-C-D) connectivity.

        Returns:
            Tuple[List[float], List[str]]:
                - dihedrals: List of dihedral angles in degrees
                - name_dihedrals: List of sorted element quartet strings

        Note:
            Skips H-H dihedrals and NaN values.
        """

        self.dihedrals = []
        self.name_dihedrals = []
        previous_dihedrals = []

        for i in range(self.num_atoms):
            atom_1 = self.molecule.GetAtomWithIdx(i)
            element_1 = atom_1.GetSymbol()

            for j in range(self.num_atoms):
                if i == j:
                    continue
                if self.molecule.GetBondBetweenAtoms(int(i), int(j)) is None:
                    continue

                atom_2 = self.molecule.GetAtomWithIdx(j)
                element_2 = atom_2.GetSymbol()
                if element_1 == "H" and element_2 == "H":
                    continue

                for k in range(self.num_atoms):
                    if i == k or j == k:
                        continue
                    if self.molecule.GetBondBetweenAtoms(
                            int(i), int(k)
                    ) is None and self.molecule.GetBondBetweenAtoms(
                        int(j), int(k)
                    ) is None:
                        continue
                    atom_3 = self.molecule.GetAtomWithIdx(k)
                    element_3 = atom_3.GetSymbol()

                    for p in range(self.num_atoms):
                        if i == p or j == p or k == p:
                            continue
                        if self.molecule.GetBondBetweenAtoms(
                                int(i), int(p)
                        ) is None and self.molecule.GetBondBetweenAtoms(
                            int(j), int(p)
                        ) is None and self.molecule.GetBondBetweenAtoms(
                            int(k), int(p)
                        ) is None:
                            continue
                        combination = list(sorted([i, j, k, p]))
                        if combination in previous_dihedrals:
                            continue
                        atom_4 = self.molecule.GetAtomWithIdx(p)
                        element_4 = atom_4.GetSymbol()
                        name_dihedral = "".join(sorted([element_1, element_2, element_3, element_4]))

                        dihedral_permutations = list(permutations(combination))
                        for permutation in dihedral_permutations:
                            if self.molecule.GetBondBetweenAtoms(
                                    int(permutation[0]), int(permutation[1])
                            ) is not None and self.molecule.GetBondBetweenAtoms(
                                int(permutation[1]), int(permutation[2])
                            ) is not None and self.molecule.GetBondBetweenAtoms(
                                int(permutation[2]), int(permutation[3])
                            ) is not None:
                                dihedral = rdMolTransforms.GetDihedralDeg(
                                    self.conformer,
                                    int(permutation[0]),
                                    int(permutation[1]),
                                    int(permutation[2]),
                                    int(permutation[3])
                                )
                                if not str(dihedral).__contains__('nan'):
                                    self.dihedrals.append(dihedral)
                                    self.name_dihedrals.append(name_dihedral)
                                    previous_dihedrals.append(combination)
                                    break
                            elif self.molecule.GetBondBetweenAtoms(
                                    int(permutation[0]), int(permutation[1])
                            ) is not None and self.molecule.GetBondBetweenAtoms(
                                int(permutation[0]), int(permutation[2])
                            ) is not None and self.molecule.GetBondBetweenAtoms(
                                int(permutation[0]), int(permutation[3])
                            ) is not None:
                                dihedral = rdMolTransforms.GetDihedralDeg(
                                    self.conformer,
                                    int(permutation[0]),
                                    int(permutation[1]),
                                    int(permutation[2]),
                                    int(permutation[3])
                                )
                                if not str(dihedral).__contains__('nan'):
                                    self.dihedrals.append(dihedral)
                                    self.name_dihedrals.append(name_dihedral)
                                    previous_dihedrals.append(combination)
                                    break

        return self.dihedrals, self.name_dihedrals

    def get_all_features(self):
        """
        Extract all requested geometric features from the molecule.

        Optimizes geometry if needed and extracts distances, angles,
        and/or dihedrals based on configuration settings.

        Populates:
            - self.all_features: List of all feature values
            - self.name_all_features: List of feature type labels
        """

        if self.import_type != "precalculated":
            m = self.optimize_geometry()
        else:
            m = self

        if not m.bad_molecule:
            m.get_conformer()
            m.get_num_atoms()
            m.get_distance_matrix()

            all_features = []
            name_all_features = []

            if self.include_distances:
                distances, name_distances = m.get_distances()
                all_features += distances
                name_all_features += name_distances

            if self.include_angles:
                angles, name_angles = m.get_angles()
                all_features += angles
                name_all_features += name_angles

            if self.include_dihedrals:
                dihedrals, name_dihedrals = m.get_dihedrals()
                all_features += dihedrals
                name_all_features += name_dihedrals

            self.all_features = all_features
            self.name_all_features = name_all_features

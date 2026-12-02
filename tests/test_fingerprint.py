"""
Tests for fingerprint calculators.

Tests cover:
- RDF (Radial Distribution Function) fingerprints
- Morgan (circular) fingerprints
- MACCS structural keys
- SymmetryFunctions fingerprints
"""

import pytest
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


class TestRDFFingerprint:
    """Tests for RDF fingerprint calculator."""

    @pytest.fixture
    def ethanol_mol(self):
        """Create ethanol molecule with 3D coordinates."""
        mol = Chem.MolFromSmiles("CCO")
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, randomSeed=42)
        AllChem.MMFFOptimizeMolecule(mol)
        return mol

    @pytest.fixture
    def benzene_mol(self):
        """Create benzene molecule with 3D coordinates."""
        mol = Chem.MolFromSmiles("c1ccccc1")
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, randomSeed=42)
        AllChem.MMFFOptimizeMolecule(mol)
        return mol

    def test_rdf_creation(self, ethanol_mol):
        """Test RDF object can be created."""
        from chemperium.features.fingerprint import RDF

        rdf = RDF(ethanol_mol)
        assert rdf.molecule is not None
        assert rdf.num_atoms == ethanol_mol.GetNumAtoms()
        assert rdf.conformer is not None

    def test_rdf_distances(self, ethanol_mol):
        """Test RDF distance calculation."""
        from chemperium.features.fingerprint import RDF

        rdf = RDF(ethanol_mol)
        distances, name_distances = rdf.get_rdf_distances()

        # For N atoms, we should have N*(N-1)/2 pairs
        n_atoms = ethanol_mol.GetNumAtoms()
        expected_pairs = n_atoms * (n_atoms - 1) // 2

        assert len(distances) == expected_pairs
        assert len(name_distances) == expected_pairs
        assert all(d > 0 for d in distances)

    def test_rdf_fingerprint_default(self, ethanol_mol):
        """Test RDF fingerprint with default parameters."""
        from chemperium.features.fingerprint import RDF

        rdf = RDF(ethanol_mol)
        fp = rdf.make_fingerprint()

        assert isinstance(fp, np.ndarray)
        assert fp.shape == (400,)  # default nout
        assert not np.isnan(fp).any()

    def test_rdf_fingerprint_custom_size(self, ethanol_mol):
        """Test RDF fingerprint with custom output size."""
        from chemperium.features.fingerprint import RDF

        rdf = RDF(ethanol_mol)
        fp = rdf.make_fingerprint(nout=200)

        assert fp.shape == (200,)

    def test_rdf_fingerprint_with_mfd(self, ethanol_mol):
        """Test RDF fingerprint with molecular features appended."""
        from chemperium.features.fingerprint import RDF

        rdf = RDF(ethanol_mol)
        fp_without = rdf.make_fingerprint(nout=400, add_mfd=False)
        fp_with = rdf.make_fingerprint(nout=400, add_mfd=True)

        assert fp_without.shape == (400,)
        assert fp_with.shape == (400 + 13,)  # 13 molecular features

    def test_rdf_fingerprint_different_molecules(self, ethanol_mol, benzene_mol):
        """Test that different molecules produce different RDF fingerprints."""
        from chemperium.features.fingerprint import RDF

        rdf_ethanol = RDF(ethanol_mol)
        rdf_benzene = RDF(benzene_mol)

        fp_ethanol = rdf_ethanol.make_fingerprint()
        fp_benzene = rdf_benzene.make_fingerprint()

        # Fingerprints should be different
        assert not np.allclose(fp_ethanol, fp_benzene)

    def test_rdf_fingerprint_smoothing_parameter(self, ethanol_mol):
        """Test that smoothing parameter affects fingerprint."""
        from chemperium.features.fingerprint import RDF

        rdf = RDF(ethanol_mol)
        fp_high_smooth = rdf.make_fingerprint(smth=1600)
        rdf2 = RDF(ethanol_mol)  # Create new instance as state changes
        fp_low_smooth = rdf2.make_fingerprint(smth=400)

        # Different smoothing should give different fingerprints
        assert not np.allclose(fp_high_smooth, fp_low_smooth)


class TestMorganFingerprint:
    """Tests for Morgan fingerprint calculator."""

    @pytest.fixture
    def ethanol_mol(self):
        """Create ethanol molecule."""
        return Chem.MolFromSmiles("CCO")

    @pytest.fixture
    def aspirin_mol(self):
        """Create aspirin molecule."""
        return Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")

    def test_morgan_creation(self, ethanol_mol):
        """Test Morgan fingerprint object creation."""
        from chemperium.features.fingerprint import Morgan

        morgan = Morgan(ethanol_mol)
        assert morgan.molecule is not None
        assert morgan.radius == 2  # default
        assert morgan.bits == 1024  # default

    def test_morgan_fingerprint_default(self, ethanol_mol):
        """Test Morgan fingerprint with default parameters."""
        from chemperium.features.fingerprint import Morgan

        morgan = Morgan(ethanol_mol)
        fp = morgan.make_fingerprint()

        assert isinstance(fp, np.ndarray)
        assert fp.shape == (1024,)
        assert fp.dtype == np.int32 or fp.dtype == np.int64 or fp.dtype == np.uint8
        assert set(np.unique(fp)).issubset({0, 1})  # Binary fingerprint

    def test_morgan_fingerprint_custom_bits(self, ethanol_mol):
        """Test Morgan fingerprint with custom bit size."""
        from chemperium.features.fingerprint import Morgan

        morgan = Morgan(ethanol_mol, bits=2048)
        fp = morgan.make_fingerprint()

        assert fp.shape == (2048,)

    def test_morgan_fingerprint_custom_radius(self):
        """Test Morgan fingerprint with custom radius using larger molecule."""
        from chemperium.features.fingerprint import Morgan

        # Use a larger molecule where radius matters more
        aspirin = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")

        morgan_r1 = Morgan(aspirin, radius=1)
        morgan_r3 = Morgan(aspirin, radius=3)

        fp_r1 = morgan_r1.make_fingerprint()
        fp_r3 = morgan_r3.make_fingerprint()

        # Different radii should capture different environments for larger molecules
        assert not np.array_equal(fp_r1, fp_r3)

    def test_morgan_different_molecules(self, ethanol_mol, aspirin_mol):
        """Test that different molecules produce different Morgan fingerprints."""
        from chemperium.features.fingerprint import Morgan

        fp_ethanol = Morgan(ethanol_mol).make_fingerprint()
        fp_aspirin = Morgan(aspirin_mol).make_fingerprint()

        assert not np.array_equal(fp_ethanol, fp_aspirin)

    def test_morgan_fingerprint_reproducible(self, ethanol_mol):
        """Test that Morgan fingerprint is reproducible."""
        from chemperium.features.fingerprint import Morgan

        fp1 = Morgan(ethanol_mol).make_fingerprint()
        fp2 = Morgan(ethanol_mol).make_fingerprint()

        np.testing.assert_array_equal(fp1, fp2)


class TestMACCSFingerprint:
    """Tests for MACCS keys fingerprint calculator."""

    @pytest.fixture
    def ethanol_mol(self):
        """Create ethanol molecule."""
        return Chem.MolFromSmiles("CCO")

    @pytest.fixture
    def phenol_mol(self):
        """Create phenol molecule."""
        return Chem.MolFromSmiles("Oc1ccccc1")

    def test_maccs_creation(self, ethanol_mol):
        """Test MACCS fingerprint object creation."""
        from chemperium.features.fingerprint import MACCS

        maccs = MACCS(ethanol_mol)
        assert maccs.molecule is not None

    def test_maccs_fingerprint(self, ethanol_mol):
        """Test MACCS fingerprint generation."""
        from chemperium.features.fingerprint import MACCS

        maccs = MACCS(ethanol_mol)
        fp = maccs.make_fingerprint()

        assert isinstance(fp, np.ndarray)
        assert fp.shape == (167,)  # MACCS keys are 166 bits + 1
        assert set(np.unique(fp)).issubset({0, 1})

    def test_maccs_different_molecules(self, ethanol_mol, phenol_mol):
        """Test that different molecules produce different MACCS fingerprints."""
        from chemperium.features.fingerprint import MACCS

        fp_ethanol = MACCS(ethanol_mol).make_fingerprint()
        fp_phenol = MACCS(phenol_mol).make_fingerprint()

        assert not np.array_equal(fp_ethanol, fp_phenol)

    def test_maccs_fingerprint_reproducible(self, ethanol_mol):
        """Test that MACCS fingerprint is reproducible."""
        from chemperium.features.fingerprint import MACCS

        fp1 = MACCS(ethanol_mol).make_fingerprint()
        fp2 = MACCS(ethanol_mol).make_fingerprint()

        np.testing.assert_array_equal(fp1, fp2)


class TestSymmetryFunctions:
    """Tests for SymmetryFunctions fingerprint calculator."""

    @pytest.fixture
    def ethanol_mol(self):
        """Create ethanol molecule with 3D coordinates."""
        mol = Chem.MolFromSmiles("CCO")
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, randomSeed=42)
        AllChem.MMFFOptimizeMolecule(mol)
        return mol

    def test_symmetry_functions_creation(self, ethanol_mol):
        """Test SymmetryFunctions object creation."""
        from chemperium.features.fingerprint import SymmetryFunctions

        sf = SymmetryFunctions(ethanol_mol)
        assert sf.molecule is not None
        assert sf.num_atoms == ethanol_mol.GetNumAtoms()

    def test_symmetry_functions_distances(self, ethanol_mol):
        """Test SymmetryFunctions distance calculation."""
        from chemperium.features.fingerprint import SymmetryFunctions

        sf = SymmetryFunctions(ethanol_mol)
        distances, name_distances = sf.get_rdf_distances()

        n_atoms = ethanol_mol.GetNumAtoms()
        expected_pairs = n_atoms * (n_atoms - 1) // 2

        assert len(distances) == expected_pairs
        assert len(name_distances) == expected_pairs

    def test_symmetry_functions_fingerprint(self, ethanol_mol):
        """Test SymmetryFunctions fingerprint generation."""
        from chemperium.features.fingerprint import SymmetryFunctions

        sf = SymmetryFunctions(ethanol_mol)
        fp = sf.make_fingerprint()

        assert isinstance(fp, np.ndarray)
        assert fp.shape == (400,)
        assert not np.isnan(fp).any()

    def test_symmetry_functions_vs_rdf(self, ethanol_mol):
        """Test that SymmetryFunctions differs from RDF (different weighting)."""
        from chemperium.features.fingerprint import SymmetryFunctions, RDF

        sf = SymmetryFunctions(ethanol_mol)
        rdf = RDF(ethanol_mol)

        fp_sf = sf.make_fingerprint()
        fp_rdf = rdf.make_fingerprint()

        # Should be different due to cosine vs exponential decay
        assert not np.allclose(fp_sf, fp_rdf)


class TestFingerprintEdgeCases:
    """Tests for edge cases and error handling."""

    def test_single_atom_molecule(self):
        """Test fingerprint generation for single atom molecule."""
        from chemperium.features.fingerprint import Morgan, MACCS

        mol = Chem.MolFromSmiles("[He]")

        # Morgan should work
        morgan_fp = Morgan(mol).make_fingerprint()
        assert morgan_fp.shape == (1024,)

        # MACCS should work
        maccs_fp = MACCS(mol).make_fingerprint()
        assert maccs_fp.shape == (167,)

    def test_large_molecule(self):
        """Test fingerprint generation for larger molecule."""
        from chemperium.features.fingerprint import Morgan, MACCS

        # Cholesterol
        mol = Chem.MolFromSmiles("CC(C)CCCC(C)C1CCC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C")

        morgan_fp = Morgan(mol, bits=2048).make_fingerprint()
        maccs_fp = MACCS(mol).make_fingerprint()

        assert morgan_fp.shape == (2048,)
        assert maccs_fp.shape == (167,)
        # Large molecule should have more bits set
        assert morgan_fp.sum() > 10


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

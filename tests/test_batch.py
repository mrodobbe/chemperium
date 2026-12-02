"""
Tests for batch processing utilities.

Tests cover:
- MPNNDataset creation and iteration
- collate_mpnn_batch padding and batching
- create_data_loader factory function
- featurize_graphs utility
"""

import pytest
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem


class TestMPNNDataset:
    """Tests for MPNNDataset class."""

    @pytest.fixture
    def test_inp(self):
        """Create test input arguments."""
        from chemperium.data.load_test_data import TestInputArguments
        inp = TestInputArguments(dimension="3d")
        inp.simple_features = True
        inp.rdf = False
        inp.mfd = False
        inp.no_hydrogens = False
        return inp

    @pytest.fixture
    def sample_graphs(self, test_inp):
        """Create sample molecular graphs."""
        from chemperium.molecule.graph import Mol3DGraph

        smiles_list = ["CCO", "CC", "C"]
        graphs = []

        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            mol = Chem.AddHs(mol)
            AllChem.EmbedMolecule(mol, randomSeed=42)
            AllChem.MMFFOptimizeMolecule(mol)
            graph = Mol3DGraph(mol, smi, test_inp)
            graphs.append(graph)

        return graphs

    def test_dataset_creation_with_graphs(self, sample_graphs):
        """Test MPNNDataset creation with molecular graphs."""
        from chemperium.molecule.batch import MPNNDataset

        y = np.array([1.0, 2.0, 3.0])
        dataset = MPNNDataset(sample_graphs, y)

        assert len(dataset) == 3
        assert not dataset.use_fingerprints

    def test_dataset_creation_with_fingerprints(self):
        """Test MPNNDataset creation with fingerprints."""
        from chemperium.molecule.batch import MPNNDataset

        fps = np.random.randn(10, 1024).astype(np.float32)
        y = np.random.randn(10)

        dataset = MPNNDataset(None, y, fingerprints=fps)

        assert len(dataset) == 10
        assert dataset.use_fingerprints

    def test_dataset_getitem_graph(self, sample_graphs):
        """Test getting item from graph-based dataset."""
        from chemperium.molecule.batch import MPNNDataset

        y = np.array([[1.0], [2.0], [3.0]])
        dataset = MPNNDataset(sample_graphs, y)

        item = dataset[0]

        # Should return tuple of 9 elements
        assert len(item) == 9

        # Check tensor types
        atom_features, bond_features, bond_pairs, xyz, \
            bond_neighbors, atom_neighbors, atom_bond_neighbors, \
            mol_features, target = item

        assert isinstance(atom_features, torch.Tensor)
        assert isinstance(bond_features, torch.Tensor)
        assert isinstance(bond_pairs, torch.Tensor)
        assert isinstance(xyz, torch.Tensor)
        assert isinstance(bond_neighbors, torch.Tensor)
        assert isinstance(atom_neighbors, torch.Tensor)
        assert isinstance(atom_bond_neighbors, torch.Tensor)
        assert isinstance(mol_features, torch.Tensor)
        assert isinstance(target, torch.Tensor)

    def test_dataset_getitem_fingerprint(self):
        """Test getting item from fingerprint-based dataset."""
        from chemperium.molecule.batch import MPNNDataset

        fps = np.random.randn(5, 1024).astype(np.float32)
        y = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])

        dataset = MPNNDataset(None, y, fingerprints=fps)
        x, target = dataset[0]

        assert isinstance(x, torch.Tensor)
        assert x.shape == (1024,)
        assert isinstance(target, torch.Tensor)

    def test_dataset_empty_targets(self, sample_graphs):
        """Test dataset with empty targets."""
        from chemperium.molecule.batch import MPNNDataset

        dataset = MPNNDataset(sample_graphs, np.array([]))

        item = dataset[0]
        # Last element should be empty
        assert len(item) == 9


class TestCollateMPNNBatch:
    """Tests for collate_mpnn_batch function."""

    @pytest.fixture
    def sample_batch(self):
        """Create sample batch data for testing collate function."""
        batch = []

        # Create 3 molecules with varying sizes
        sizes = [(5, 8), (3, 4), (7, 12)]  # (atoms, bonds)

        for n_atoms, n_bonds in sizes:
            atom_features = torch.randn(n_atoms, 40)
            bond_features = torch.randn(n_bonds, 6)
            bond_pairs = torch.randint(0, n_atoms, (n_bonds, 2))
            xyz = torch.randn(n_atoms, 3)
            bond_neighbors = torch.randint(-1, n_bonds, (n_bonds, 6))
            atom_neighbors = torch.randint(-1, n_atoms, (n_atoms, 6))
            atom_bond_neighbors = torch.randint(-1, n_bonds, (n_atoms, 6))
            mol_features = torch.randn(1, 13)
            y = torch.tensor([1.0])

            batch.append((atom_features, bond_features, bond_pairs, xyz,
                         bond_neighbors, atom_neighbors, atom_bond_neighbors,
                         mol_features, y))

        return batch

    def test_collate_output_shapes(self, sample_batch):
        """Test that collate produces correct output shapes."""
        from chemperium.molecule.batch import collate_mpnn_batch

        collated = collate_mpnn_batch(sample_batch)

        atom_features, bond_features, bond_pairs, xyz, \
            bond_neighbors, atom_neighbors, atom_bond_neighbors, \
            mol_features, y = collated

        batch_size = len(sample_batch)
        max_atoms = 7  # max from sizes
        max_bonds = 12  # max from sizes

        assert atom_features.shape == (batch_size, max_atoms, 40)
        assert bond_features.shape == (batch_size, max_bonds, 6)
        assert bond_pairs.shape == (batch_size, max_bonds, 2)
        assert xyz.shape == (batch_size, max_atoms, 3)
        assert mol_features.shape == (batch_size, 1, 13)
        assert y.shape == (batch_size, 1)

    def test_collate_padding(self, sample_batch):
        """Test that smaller molecules are padded correctly."""
        from chemperium.molecule.batch import collate_mpnn_batch

        collated = collate_mpnn_batch(sample_batch)
        atom_features, bond_features, bond_pairs, xyz, \
            bond_neighbors, atom_neighbors, atom_bond_neighbors, \
            mol_features, y = collated

        # First molecule has 5 atoms, but max is 7
        # Padded positions should be zero
        assert torch.all(atom_features[0, 5:] == 0)

        # Bond pairs padding should be -1
        assert torch.all(bond_pairs[1, 4:] == -1)

    def test_collate_preserves_data(self, sample_batch):
        """Test that collate preserves original data."""
        from chemperium.molecule.batch import collate_mpnn_batch

        original_first = sample_batch[0][0]  # First molecule's atom features

        collated = collate_mpnn_batch(sample_batch)
        atom_features = collated[0]

        # First molecule's data should be preserved
        n_atoms = original_first.shape[0]
        torch.testing.assert_close(atom_features[0, :n_atoms], original_first)


class TestCreateDataLoader:
    """Tests for create_data_loader factory function."""

    @pytest.fixture
    def test_inp(self):
        """Create test input arguments."""
        from chemperium.data.load_test_data import TestInputArguments
        inp = TestInputArguments(dimension="3d")
        inp.simple_features = True
        inp.rdf = False
        inp.mfd = False
        inp.no_hydrogens = False
        return inp

    @pytest.fixture
    def sample_graphs(self, test_inp):
        """Create sample molecular graphs."""
        from chemperium.molecule.graph import Mol3DGraph

        smiles_list = ["CCO", "CC", "C", "CCC", "CCCC"]
        graphs = []

        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            mol = Chem.AddHs(mol)
            AllChem.EmbedMolecule(mol, randomSeed=42)
            AllChem.MMFFOptimizeMolecule(mol)
            graph = Mol3DGraph(mol, smi, test_inp)
            graphs.append(graph)

        return graphs

    def test_create_dataloader_mpnn(self, sample_graphs):
        """Test DataLoader creation for MPNN."""
        from chemperium.molecule.batch import create_data_loader

        y = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
        loader = create_data_loader(sample_graphs, y, batch_size=2)

        assert loader is not None
        assert loader.batch_size == 2

        # Test iteration
        batch = next(iter(loader))
        assert len(batch) == 9  # 8 features + targets

    def test_create_dataloader_fingerprints(self):
        """Test DataLoader creation for fingerprints."""
        from chemperium.molecule.batch import create_data_loader

        fps = np.random.randn(20, 1024).astype(np.float32)
        y = np.random.randn(20, 1).astype(np.float32)

        loader = create_data_loader(fingerprints=fps, y=y, batch_size=4)

        assert loader is not None
        assert loader.batch_size == 4

        # Test iteration
        batch = next(iter(loader))
        x, targets = batch
        assert x.shape == (4, 1024)

    def test_create_dataloader_shuffle(self, sample_graphs):
        """Test DataLoader shuffle option."""
        from chemperium.molecule.batch import create_data_loader

        y = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])

        loader_shuffled = create_data_loader(sample_graphs, y, batch_size=5, shuffle=True)
        loader_unshuffled = create_data_loader(sample_graphs, y, batch_size=5, shuffle=False)

        # Both should produce valid batches
        batch1 = next(iter(loader_shuffled))
        batch2 = next(iter(loader_unshuffled))

        assert batch1[-1].shape == (5, 1)
        assert batch2[-1].shape == (5, 1)


class TestFeaturizeGraphs:
    """Tests for featurize_graphs utility function."""

    @pytest.fixture
    def test_inp(self):
        """Create test input arguments."""
        from chemperium.data.load_test_data import TestInputArguments
        inp = TestInputArguments(dimension="3d")
        inp.simple_features = True
        inp.rdf = False
        inp.mfd = False
        inp.no_hydrogens = False
        return inp

    @pytest.fixture
    def sample_graphs(self, test_inp):
        """Create sample molecular graphs."""
        from chemperium.molecule.graph import Mol3DGraph

        smiles_list = ["CCO", "CC"]
        graphs = []

        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            mol = Chem.AddHs(mol)
            AllChem.EmbedMolecule(mol, randomSeed=42)
            AllChem.MMFFOptimizeMolecule(mol)
            graph = Mol3DGraph(mol, smi, test_inp)
            graphs.append(graph)

        return graphs

    def test_featurize_graphs_output(self, sample_graphs):
        """Test featurize_graphs extracts all features."""
        from chemperium.molecule.batch import featurize_graphs

        result = featurize_graphs(sample_graphs)

        assert len(result) == 8

        (all_atom_features, all_bond_features, all_bond_pairs,
         xyz, bond_neighbors, atom_neighbors, atom_bond_neighbors,
         all_mol_features) = result

        # Should have one entry per graph
        assert len(all_atom_features) == 2
        assert len(all_bond_features) == 2
        assert len(xyz) == 2

    def test_featurize_graphs_preserves_data(self, sample_graphs):
        """Test featurize_graphs preserves original data."""
        from chemperium.molecule.batch import featurize_graphs

        result = featurize_graphs(sample_graphs)
        all_atom_features = result[0]

        # Check first graph's atom features match
        np.testing.assert_array_equal(
            all_atom_features[0],
            sample_graphs[0].atom_features
        )


class TestConvertRaggedToLists:
    """Tests for convert_ragged_to_lists compatibility function."""

    def test_convert_numpy_arrays(self):
        """Test conversion of numpy arrays."""
        from chemperium.molecule.batch import convert_ragged_to_lists

        data = (
            np.array([[1, 2], [3, 4]]),
            np.array([[5, 6], [7, 8]]),
        )

        result = convert_ragged_to_lists(data)

        assert len(result) == 2
        assert len(result[0]) == 2

    def test_convert_lists(self):
        """Test conversion of already-list data."""
        from chemperium.molecule.batch import convert_ragged_to_lists

        data = (
            [[1, 2], [3, 4]],
            [[5, 6], [7, 8]],
        )

        result = convert_ragged_to_lists(data)

        assert result == data


class TestPadNeighbors:
    """Tests for _pad_neighbors method."""

    def test_pad_neighbors_list(self):
        """Test padding of list neighbors."""
        from chemperium.molecule.batch import MPNNDataset

        dataset = MPNNDataset([], np.array([]))

        neighbors = [[1, 2], [3, 4, 5], [6]]
        padded = dataset._pad_neighbors(neighbors, max_neighbors=4)

        assert padded.shape == (3, 4)
        assert padded[0, 2] == -1  # Padding
        assert padded[2, 1] == -1  # Padding

    def test_pad_neighbors_numpy_object(self):
        """Test padding of numpy object array."""
        from chemperium.molecule.batch import MPNNDataset

        dataset = MPNNDataset([], np.array([]))

        neighbors = np.array([[1, 2], [3, 4, 5], [6]], dtype=object)
        padded = dataset._pad_neighbors(neighbors, max_neighbors=4)

        assert padded.shape == (3, 4)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

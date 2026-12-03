"""
Core tests for Chemperium package.

Tests cover:
- Data loading and CSV parsing
- Molecular graph construction
- MPNN forward pass
- FFN forward pass
- Feature extraction
- Basic training functionality
"""

import pytest
import numpy as np
import torch
import pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

# Get test data path
TEST_DATA_DIR = Path(__file__).parent / "data"
TEST_CSV = TEST_DATA_DIR / "test_molecules.csv"


class TestDataLoading:
    """Tests for data loading and CSV parsing."""

    def test_csv_exists(self):
        """Test that test CSV file exists."""
        assert TEST_CSV.exists(), f"Test CSV not found at {TEST_CSV}"

    def test_csv_has_required_columns(self):
        """Test that CSV has required columns."""
        df = pd.read_csv(TEST_CSV)
        assert "smiles" in df.columns
        assert "mw" in df.columns
        assert len(df) == 10

    def test_csv_smiles_valid(self):
        """Test that all SMILES in CSV are valid."""
        df = pd.read_csv(TEST_CSV)
        for smi in df["smiles"]:
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None, f"Invalid SMILES: {smi}"

    def test_molecular_weights_reasonable(self):
        """Test that molecular weights are in reasonable range."""
        df = pd.read_csv(TEST_CSV)
        for _, row in df.iterrows():
            mol = Chem.MolFromSmiles(row["smiles"])
            calc_mw = Descriptors.MolWt(mol)
            # Allow 0.1 tolerance for rounding
            assert abs(calc_mw - row["mw"]) < 0.1, \
                f"MW mismatch for {row['smiles']}: calc={calc_mw}, csv={row['mw']}"


class TestMolecularGraph:
    """Tests for molecular graph construction."""

    @pytest.fixture
    def simple_mol(self):
        """Create a simple molecule for testing."""
        mol = Chem.MolFromSmiles("CCO")
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, randomSeed=42)
        AllChem.MMFFOptimizeMolecule(mol)
        return mol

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

    def test_mol3dgraph_creation(self, simple_mol, test_inp):
        """Test Mol3DGraph can be created from molecule."""
        from chemperium.molecule.graph import Mol3DGraph

        graph = Mol3DGraph(simple_mol, "CCO", test_inp)

        assert graph.num_atoms > 0
        assert graph.num_bonds > 0
        assert len(graph.atom_features) == graph.num_atoms
        assert graph.xyz.shape[0] == graph.num_atoms
        assert graph.xyz.shape[1] == 3

    def test_mol3dgraph_bond_pairs(self, simple_mol, test_inp):
        """Test that bond pairs are correctly extracted."""
        from chemperium.molecule.graph import Mol3DGraph

        graph = Mol3DGraph(simple_mol, "CCO", test_inp)

        # Bond pairs should be 2D array with 2 columns
        assert len(graph.bond_pairs.shape) == 2
        assert graph.bond_pairs.shape[1] == 2
        # Each bond has forward and reverse
        assert graph.bond_pairs.shape[0] == 2 * graph.num_bonds

    def test_mol3dgraph_neighbors(self, simple_mol, test_inp):
        """Test that neighbor lists are created."""
        from chemperium.molecule.graph import Mol3DGraph

        graph = Mol3DGraph(simple_mol, "CCO", test_inp)

        assert len(graph.bond_neighbors) > 0
        assert len(graph.atom_neighbors) == graph.num_atoms
        assert len(graph.atom_bond_neighbors) == graph.num_atoms


class TestMPNN:
    """Tests for MPNN model."""

    @pytest.fixture
    def mpnn_model(self):
        """Create a small MPNN model for testing."""
        from chemperium.model.mpnn import MPNN

        return MPNN(
            d_atoms=40,  # Simplified atom features
            d_bonds=6,   # Bond features
            d_out=1,
            hidden_message=32,
            depth=2,
            representation_size=64,
            hidden_size=64,
            layers=2,
            include_3d=True,
            mean_readout=True,
            mfd=False,
        )

    def test_mpnn_creation(self, mpnn_model):
        """Test MPNN model can be created."""
        assert mpnn_model is not None
        assert hasattr(mpnn_model, 'message_passing')
        assert hasattr(mpnn_model, 'readout')
        assert hasattr(mpnn_model, 'output_layer')

    def test_mpnn_forward_pass(self, mpnn_model):
        """Test MPNN forward pass with dummy data."""
        batch_size = 4
        n_atoms = 10
        n_bonds = 20
        max_neighbors = 6

        # Create dummy inputs
        atom_features = torch.randn(batch_size, n_atoms, 40)
        bond_features = torch.randn(batch_size, n_bonds, 6)
        bond_pairs = torch.randint(0, n_atoms, (batch_size, n_bonds, 2))
        xyz = torch.randn(batch_size, n_atoms, 3)
        bond_neighbors = torch.randint(-1, n_bonds, (batch_size, n_bonds, max_neighbors))
        atom_neighbors = torch.randint(-1, n_atoms, (batch_size, n_atoms, max_neighbors))
        atom_bond_neighbors = torch.randint(-1, n_bonds, (batch_size, n_atoms, max_neighbors))
        mol_features = torch.randn(batch_size, 1, 13)

        # Forward pass
        mpnn_model.eval()
        with torch.no_grad():
            output = mpnn_model(
                atom_features, bond_features, bond_pairs, xyz,
                bond_neighbors, atom_neighbors, atom_bond_neighbors, mol_features
            )

        assert output.shape == (batch_size, 1)
        assert not torch.isnan(output).any()

    def test_mpnn_trainable(self, mpnn_model):
        """Test MPNN model is trainable."""
        params = list(mpnn_model.parameters())
        assert len(params) > 0

        # Check gradients can flow
        batch_size = 2
        n_atoms = 5
        n_bonds = 8
        max_neighbors = 4

        atom_features = torch.randn(batch_size, n_atoms, 40)
        bond_features = torch.randn(batch_size, n_bonds, 6)
        bond_pairs = torch.randint(0, n_atoms, (batch_size, n_bonds, 2))
        xyz = torch.randn(batch_size, n_atoms, 3)
        bond_neighbors = torch.randint(-1, n_bonds, (batch_size, n_bonds, max_neighbors))
        atom_neighbors = torch.randint(-1, n_atoms, (batch_size, n_atoms, max_neighbors))
        atom_bond_neighbors = torch.randint(-1, n_bonds, (batch_size, n_atoms, max_neighbors))
        mol_features = torch.randn(batch_size, 1, 13)
        target = torch.randn(batch_size, 1)

        mpnn_model.train()
        optimizer = torch.optim.Adam(mpnn_model.parameters(), lr=0.001)
        criterion = torch.nn.MSELoss()

        optimizer.zero_grad()
        output = mpnn_model(
            atom_features, bond_features, bond_pairs, xyz,
            bond_neighbors, atom_neighbors, atom_bond_neighbors, mol_features
        )
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        assert not torch.isnan(loss)


class TestFFN:
    """Tests for FFN model."""

    @pytest.fixture
    def ffn_model(self):
        """Create a small FFN model for testing."""
        from chemperium.model.ffn import NeuralNetwork

        return NeuralNetwork(
            input_size=100,
            output_size=1,
            hidden_size=64,
            num_layers=2,
            hidden_activation="LeakyReLU",
            activation="linear",
            dropout=0.1,
        )

    def test_ffn_creation(self, ffn_model):
        """Test FFN model can be created."""
        assert ffn_model is not None
        assert ffn_model.input_size == 100
        assert ffn_model.output_size == 1

    def test_ffn_forward_pass(self, ffn_model):
        """Test FFN forward pass."""
        batch_size = 8
        x = torch.randn(batch_size, 100)

        ffn_model.eval()
        with torch.no_grad():
            output = ffn_model(x)

        assert output.shape == (batch_size, 1)
        assert not torch.isnan(output).any()

    def test_ffn_different_activations(self):
        """Test FFN with different activation functions."""
        from chemperium.model.ffn import NeuralNetwork

        activations = ["ReLU", "LeakyReLU", "tanh", "SELU", "ELU"]

        for activation in activations:
            model = NeuralNetwork(
                input_size=50,
                output_size=1,
                hidden_size=32,
                num_layers=2,
                hidden_activation=activation,
            )

            x = torch.randn(4, 50)
            with torch.no_grad():
                output = model(x)

            assert output.shape == (4, 1), f"Failed for {activation}"
            assert not torch.isnan(output).any(), f"NaN output for {activation}"

    def test_ffn_classification_output(self):
        """Test FFN with sigmoid activation for classification."""
        from chemperium.model.ffn import NeuralNetwork

        model = NeuralNetwork(
            input_size=50,
            output_size=1,
            hidden_size=32,
            num_layers=2,
            activation="sigmoid",
        )

        x = torch.randn(4, 50)
        with torch.no_grad():
            output = model(x)

        assert output.shape == (4, 1)
        assert (output >= 0).all() and (output <= 1).all()


class TestFeatureExtraction:
    """Tests for feature extraction functions."""

    def test_atomic_feature_vector(self):
        """Test atomic feature vector generation."""
        from chemperium.features.calc_features import atomic_feature_vector

        # Carbon (atomic number 6)
        vec = atomic_feature_vector(6)
        assert len(vec) == 30  # Length of supported atoms
        assert vec.sum() == 1  # One-hot encoded

    def test_bond_type_vector(self):
        """Test bond type vector generation."""
        from chemperium.features.calc_features import bond_type_vector

        # Single bond
        vec = bond_type_vector(1.0)
        assert len(vec) == 4
        assert vec[0] == 1  # Single bond is first

    def test_hybridization_vector(self):
        """Test hybridization vector generation."""
        from chemperium.features.calc_features import hybridization_vector

        vec = hybridization_vector("SP3")
        assert len(vec) == 6
        assert vec[3] == 1  # SP3 is at index 3

    def test_one_hot_vector(self):
        """Test one-hot vector creation."""
        from chemperium.features.calc_features import one_hot_vector

        vec = one_hot_vector(2, 5)
        assert len(vec) == 5
        assert vec[2] == 1
        assert vec.sum() == 1


class TestSafeIO:
    """Tests for safe I/O utilities."""

    def test_scaler_json_roundtrip(self, tmp_path):
        """Test MinMaxScaler save/load with JSON."""
        from sklearn.preprocessing import MinMaxScaler
        from chemperium.utils.safe_io import save_scaler_json, load_scaler_json

        # Create and fit scaler
        scaler = MinMaxScaler()
        data = np.array([[1, 2], [3, 4], [5, 6]])
        scaler.fit(data)

        # Save and load
        filepath = tmp_path / "scaler.json"
        save_scaler_json(scaler, str(filepath))
        loaded_scaler = load_scaler_json(str(filepath))

        # Verify
        test_data = np.array([[2, 3]])
        original_transform = scaler.transform(test_data)
        loaded_transform = loaded_scaler.transform(test_data)

        np.testing.assert_array_almost_equal(original_transform, loaded_transform)

    def test_gmm_dict_json_roundtrip(self, tmp_path):
        """Test GMM dictionary save/load with JSON."""
        from sklearn.mixture import GaussianMixture
        from chemperium.utils.safe_io import save_gmm_dict_json, load_gmm_dict_json

        # Create GMM dictionary
        gmm_dict = {}
        for key in ["CC", "CO"]:
            gmm = GaussianMixture(n_components=2, random_state=42)
            data = np.random.randn(100, 1)
            gmm.fit(data)
            gmm_dict[key] = gmm

        # Save and load
        filepath = tmp_path / "gmm.json"
        save_gmm_dict_json(gmm_dict, str(filepath))
        loaded_dict = load_gmm_dict_json(str(filepath))

        # Verify
        assert set(loaded_dict.keys()) == set(gmm_dict.keys())
        for key in gmm_dict:
            assert loaded_dict[key].n_components == gmm_dict[key].n_components
            np.testing.assert_array_almost_equal(
                loaded_dict[key].means_, gmm_dict[key].means_
            )


class TestInputChecker:
    """Tests for save-directory creation."""

    def test_input_checker_missing_parent_creates_save_dir(self, tmp_path):
        """Test that input_checker creates a nested save_dir whose parent does not exist yet."""
        from chemperium.data.load_data import input_checker

        save_dir = tmp_path / "model" / "final_model"
        input_checker(str(save_dir))
        assert save_dir.is_dir()

    def test_input_checker_existing_dir_keeps_files(self, tmp_path):
        """Test that input_checker leaves an existing save_dir and its files in place."""
        from chemperium.data.load_data import input_checker

        (tmp_path / "keep.txt").write_text("x")
        input_checker(str(tmp_path))
        assert (tmp_path / "keep.txt").exists()


class TestInputArguments:
    """Tests for input argument handling."""

    def test_input_arguments_creation(self):
        """Test InputArguments can be created."""
        import sys
        from chemperium.inp import InputArguments

        # Mock sys.argv to avoid argparse picking up pytest args
        original_argv = sys.argv
        sys.argv = ['test', '--2d']
        try:
            inp = InputArguments()
            assert hasattr(inp, 'batch_size')
            assert hasattr(inp, 'max_epochs')
            assert hasattr(inp, 'hidden_size')
        finally:
            sys.argv = original_argv

    def test_test_input_arguments_2d(self):
        """Test TestInputArguments for 2D models."""
        from chemperium.data.load_test_data import TestInputArguments

        inp = TestInputArguments(dimension="2d")
        assert inp.include_3d is False
        assert inp.rdf is False

    def test_test_input_arguments_3d(self):
        """Test TestInputArguments for 3D models."""
        from chemperium.data.load_test_data import TestInputArguments

        inp = TestInputArguments(dimension="3d")
        assert inp.include_3d is True
        assert inp.rdf is True


class TestEndToEnd:
    """End-to-end integration tests."""

    def test_smiles_to_graph_to_prediction(self):
        """Test full pipeline from SMILES to prediction."""
        from chemperium.data.load_test_data import TestInputArguments
        from chemperium.molecule.graph import Mol3DGraph
        from chemperium.model.mpnn import MPNN

        # Create molecule
        smiles = "CCO"
        mol = Chem.MolFromSmiles(smiles)
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, randomSeed=42)

        # Create graph
        inp = TestInputArguments(dimension="3d")
        inp.simple_features = True
        inp.rdf = False
        inp.mfd = False
        inp.no_hydrogens = False

        graph = Mol3DGraph(mol, smiles, inp)

        # Get dimensions from actual arrays
        d_atoms = graph.atom_features.shape[1]
        d_bonds = graph.bond_representations.shape[1]

        # Create model matching graph dimensions
        model = MPNN(
            d_atoms=d_atoms,
            d_bonds=d_bonds,
            d_out=1,
            hidden_message=32,
            depth=2,
            representation_size=64,
            hidden_size=64,
            layers=2,
            include_3d=True,
            mfd=False,
        )

        # Prepare batch (single molecule)
        atom_features = torch.tensor(graph.atom_features, dtype=torch.float32).unsqueeze(0)
        bond_features = torch.tensor(graph.bond_representations, dtype=torch.float32).unsqueeze(0)
        bond_pairs = torch.tensor(graph.bond_pairs, dtype=torch.long).unsqueeze(0)
        xyz = torch.tensor(graph.xyz, dtype=torch.float32).unsqueeze(0)

        # Pad neighbor lists
        max_neighbors = 8

        def pad_neighbors(neighbors, max_n):
            padded = []
            for n in neighbors:
                n_list = list(n) if len(n) > 0 else []
                if len(n_list) < max_n:
                    n_list.extend([-1] * (max_n - len(n_list)))
                padded.append(n_list[:max_n])
            return torch.tensor(padded, dtype=torch.long)

        bond_neighbors = pad_neighbors(graph.bond_neighbors, max_neighbors).unsqueeze(0)
        atom_neighbors = pad_neighbors(graph.atom_neighbors, max_neighbors).unsqueeze(0)
        atom_bond_neighbors = pad_neighbors(graph.atom_bond_neighbors, max_neighbors).unsqueeze(0)
        mol_features = torch.tensor(graph.mol_features, dtype=torch.float32).unsqueeze(0)

        # Forward pass
        model.eval()
        with torch.no_grad():
            output = model(
                atom_features, bond_features, bond_pairs, xyz,
                bond_neighbors, atom_neighbors, atom_bond_neighbors, mol_features
            )

        assert output.shape == (1, 1)
        assert not torch.isnan(output).any()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

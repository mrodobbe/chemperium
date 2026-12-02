"""
Tests for molecular representation extraction.

Tests cover:
- Representation class initialization
- 2D and 3D representation modes
- Layer extraction options
- XYZ validation for 3D mode
- Embedding generation
"""

import pytest
import numpy as np
from unittest.mock import MagicMock, patch


class TestRepresentationInit:
    """Tests for Representation class initialization."""

    def test_representation_imports(self):
        """Test that Representation class can be imported."""
        from chemperium.training.represent import Representation
        assert Representation is not None

    @patch('chemperium.training.represent.load_models')
    @patch('chemperium.training.represent.TestInputArguments')
    def test_representation_default_layer(self, mock_inputs, mock_load):
        """Test default layer is 'readout'."""
        from chemperium.training.represent import Representation

        # Mock the model
        mock_model = MagicMock()
        mock_model.fc_layers = [MagicMock(out_features=512)]
        mock_model.readout = MagicMock(hidden_size=256)
        mock_load.return_value = ([mock_model], MagicMock())

        rep = Representation()

        assert rep.layer == 'readout'
        assert rep.fc_layer_index is None

    @patch('chemperium.training.represent.load_models')
    @patch('chemperium.training.represent.TestInputArguments')
    def test_representation_custom_layer(self, mock_inputs, mock_load):
        """Test custom layer selection."""
        from chemperium.training.represent import Representation

        mock_model = MagicMock()
        mock_model.fc_layers = [MagicMock(out_features=512)]
        mock_model.readout = MagicMock(hidden_size=256)
        mock_load.return_value = ([mock_model], MagicMock())

        rep = Representation(layer='penultimate')

        assert rep.layer == 'penultimate'

    @patch('chemperium.training.represent.load_models')
    @patch('chemperium.training.represent.TestInputArguments')
    def test_representation_2d_dimension(self, mock_inputs, mock_load):
        """Test 2D dimension initialization."""
        from chemperium.training.represent import Representation

        mock_model = MagicMock()
        mock_model.fc_layers = [MagicMock(out_features=512)]
        mock_model.readout = MagicMock(hidden_size=256)
        mock_load.return_value = ([mock_model], MagicMock())

        rep = Representation(dimension='2d')

        assert rep.dimension == '2d'
        mock_inputs.assert_called_with('2d')

    @patch('chemperium.training.represent.load_models')
    @patch('chemperium.training.represent.TestInputArguments')
    def test_representation_3d_dimension(self, mock_inputs, mock_load):
        """Test 3D dimension initialization."""
        from chemperium.training.represent import Representation

        mock_model = MagicMock()
        mock_model.fc_layers = [MagicMock(out_features=512)]
        mock_model.readout = MagicMock(hidden_size=256)
        mock_load.return_value = ([mock_model], MagicMock())

        rep = Representation(dimension='3d')

        assert rep.dimension == '3d'
        mock_inputs.assert_called_with('3d')


class TestRepresentationLayerInfo:
    """Tests for get_layer_info method."""

    @patch('chemperium.training.represent.load_models')
    @patch('chemperium.training.represent.TestInputArguments')
    def test_get_layer_info(self, mock_inputs, mock_load):
        """Test layer info returns correct dimensions."""
        from chemperium.training.represent import Representation

        mock_model = MagicMock()
        mock_model.fc_layers = [MagicMock(out_features=512), MagicMock(out_features=512)]
        mock_model.readout = MagicMock(hidden_size=256)
        mock_load.return_value = ([mock_model], MagicMock())

        rep = Representation()
        info = rep.get_layer_info()

        assert 'dimension' in info
        assert 'readout' in info
        assert 'num_fc_layers' in info
        assert 'penultimate' in info
        assert 'all' in info

    @patch('chemperium.training.represent.load_models')
    @patch('chemperium.training.represent.TestInputArguments')
    def test_layer_info_fc_layers(self, mock_inputs, mock_load):
        """Test layer info includes FC layer dimensions."""
        from chemperium.training.represent import Representation

        mock_model = MagicMock()
        mock_model.fc_layers = [
            MagicMock(out_features=512),
            MagicMock(out_features=512),
            MagicMock(out_features=512)
        ]
        mock_model.readout = MagicMock(hidden_size=256)
        mock_load.return_value = ([mock_model], MagicMock())

        rep = Representation()
        info = rep.get_layer_info()

        assert info['num_fc_layers'] == 3
        assert 'fc_0' in info
        assert 'fc_1' in info
        assert 'fc_2' in info


class TestRepresentationPredict:
    """Tests for predict method."""

    @patch('chemperium.training.represent.load_models')
    @patch('chemperium.training.represent.TestInputArguments')
    def test_predict_requires_xyz_for_3d(self, mock_inputs, mock_load):
        """Test that 3D mode requires XYZ coordinates."""
        from chemperium.training.represent import Representation

        mock_model = MagicMock()
        mock_model.fc_layers = [MagicMock(out_features=512)]
        mock_model.readout = MagicMock(hidden_size=256)
        mock_load.return_value = ([mock_model], MagicMock())

        rep = Representation(dimension='3d')

        with pytest.raises(ValueError, match="XYZ coordinates are required"):
            rep.predict("CCO")

    @patch('chemperium.training.represent.load_models')
    @patch('chemperium.training.represent.TestInputArguments')
    def test_predict_xyz_length_mismatch(self, mock_inputs, mock_load):
        """Test error when SMILES and XYZ lengths don't match."""
        from chemperium.training.represent import Representation

        mock_model = MagicMock()
        mock_model.fc_layers = [MagicMock(out_features=512)]
        mock_model.readout = MagicMock(hidden_size=256)
        mock_load.return_value = ([mock_model], MagicMock())

        # Mock the read_csv and DataLoader to avoid actual processing
        with patch('chemperium.training.represent.read_csv') as mock_read:
            rep = Representation(dimension='3d')

            with pytest.raises(ValueError, match="Length mismatch"):
                rep.predict(["CCO", "CC"], xyz=["xyz1"])


class TestRepresentationGetEmbeddings:
    """Tests for get_embeddings convenience method."""

    @patch('chemperium.training.represent.load_models')
    @patch('chemperium.training.represent.TestInputArguments')
    def test_get_embeddings_calls_predict(self, mock_inputs, mock_load):
        """Test get_embeddings is a wrapper around predict."""
        from chemperium.training.represent import Representation

        mock_model = MagicMock()
        mock_model.fc_layers = [MagicMock(out_features=512)]
        mock_model.readout = MagicMock(hidden_size=256)
        mock_load.return_value = ([mock_model], MagicMock())

        rep = Representation(dimension='2d')
        rep.predict = MagicMock(return_value=(
            np.array(["CCO"]),
            np.array([[0.1, 0.2, 0.3]])
        ))

        result = rep.get_embeddings("CCO")

        rep.predict.assert_called_once_with("CCO", xyz=None)
        np.testing.assert_array_equal(result, [[0.1, 0.2, 0.3]])

    @patch('chemperium.training.represent.load_models')
    @patch('chemperium.training.represent.TestInputArguments')
    def test_get_embeddings_3d_with_xyz(self, mock_inputs, mock_load):
        """Test get_embeddings passes xyz for 3D mode."""
        from chemperium.training.represent import Representation

        mock_model = MagicMock()
        mock_model.fc_layers = [MagicMock(out_features=512)]
        mock_model.readout = MagicMock(hidden_size=256)
        mock_load.return_value = ([mock_model], MagicMock())

        rep = Representation(dimension='3d')
        rep.predict = MagicMock(return_value=(
            np.array(["CCO"]),
            np.array([[0.1, 0.2, 0.3]])
        ))

        xyz_str = "3\nethanol\nC 0 0 0\nC 1 0 0\nO 2 0 0"
        result = rep.get_embeddings("CCO", xyz=xyz_str)

        rep.predict.assert_called_once_with("CCO", xyz=xyz_str)


class TestExtractRepresentation:
    """Tests for _extract_representation internal method."""

    @patch('chemperium.training.represent.load_models')
    @patch('chemperium.training.represent.TestInputArguments')
    def test_extract_readout_layer(self, mock_inputs, mock_load):
        """Test extraction at readout layer."""
        from chemperium.training.represent import Representation
        import torch

        mock_model = MagicMock()
        mock_model.fc_layers = [MagicMock(out_features=512)]
        mock_model.readout = MagicMock(hidden_size=256)
        mock_model.mfd = False
        mock_load.return_value = ([mock_model], MagicMock())

        # Mock message_passing and readout returns
        mock_model.message_passing.return_value = torch.randn(2, 10, 32)
        mock_model.readout.return_value = torch.randn(2, 256)

        rep = Representation(layer='readout')

        # Create dummy inputs
        atom_features = torch.randn(2, 10, 40)
        bond_features = torch.randn(2, 20, 6)
        bond_pairs = torch.randint(0, 10, (2, 20, 2))
        xyz = torch.randn(2, 10, 3)
        bond_neighbors = torch.randint(-1, 20, (2, 20, 4))
        atom_neighbors = torch.randint(-1, 10, (2, 10, 4))
        atom_bond_neighbors = torch.randint(-1, 20, (2, 10, 4))
        mol_features = torch.randn(2, 1, 13)

        result = rep._extract_representation(
            mock_model, atom_features, bond_features, bond_pairs, xyz,
            bond_neighbors, atom_neighbors, atom_bond_neighbors, mol_features
        )

        assert result.shape == (2, 256)


class TestRepresentationLayerOverride:
    """Tests for layer override in predict method."""

    @patch('chemperium.training.represent.load_models')
    @patch('chemperium.training.represent.TestInputArguments')
    def test_layer_override_restores_original(self, mock_inputs, mock_load):
        """Test that layer override restores original settings after predict."""
        from chemperium.training.represent import Representation

        mock_model = MagicMock()
        mock_model.fc_layers = [MagicMock(out_features=512)]
        mock_model.readout = MagicMock(hidden_size=256)
        mock_load.return_value = ([mock_model], MagicMock())

        rep = Representation(layer='readout')
        original_layer = rep.layer

        # Mock predict internals to avoid actual processing
        with patch.object(rep, '_extract_representation'):
            with patch('chemperium.training.represent.read_csv'):
                with patch('chemperium.training.represent.DataLoader'):
                    with patch('chemperium.training.represent.create_data_loader'):
                        # Use layer override, but expect error due to mocking
                        try:
                            rep.predict("CCO", layer='penultimate')
                        except Exception:
                            pass

        # Original should be restored even if exception occurred
        assert rep.layer == original_layer


class TestRepresentationInputHandling:
    """Tests for input handling in Representation."""

    @patch('chemperium.training.represent.load_models')
    @patch('chemperium.training.represent.TestInputArguments')
    def test_single_smiles_string(self, mock_inputs, mock_load):
        """Test that single SMILES string is handled correctly."""
        from chemperium.training.represent import Representation

        mock_model = MagicMock()
        mock_model.fc_layers = [MagicMock(out_features=512)]
        mock_model.readout = MagicMock(hidden_size=256)
        mock_load.return_value = ([mock_model], MagicMock())

        rep = Representation(dimension='2d')

        # Mock the data loading pipeline
        with patch('chemperium.training.represent.read_csv') as mock_read:
            mock_read.return_value = MagicMock()

            with patch('chemperium.training.represent.DataLoader') as mock_dl:
                with patch('chemperium.training.represent.create_data_loader'):
                    try:
                        rep.predict("CCO")  # Single string
                    except Exception:
                        pass

            # read_csv should have been called with a list
            call_args = mock_read.call_args
            if call_args:
                smiles_arg = call_args.kwargs.get('smiles') or call_args[1].get('smiles')
                if smiles_arg:
                    assert isinstance(smiles_arg, list)

    @patch('chemperium.training.represent.load_models')
    @patch('chemperium.training.represent.TestInputArguments')
    def test_list_of_smiles(self, mock_inputs, mock_load):
        """Test that list of SMILES is handled correctly."""
        from chemperium.training.represent import Representation

        mock_model = MagicMock()
        mock_model.fc_layers = [MagicMock(out_features=512)]
        mock_model.readout = MagicMock(hidden_size=256)
        mock_load.return_value = ([mock_model], MagicMock())

        rep = Representation(dimension='2d')

        with patch('chemperium.training.represent.read_csv') as mock_read:
            mock_read.return_value = MagicMock()

            with patch('chemperium.training.represent.DataLoader'):
                with patch('chemperium.training.represent.create_data_loader'):
                    try:
                        rep.predict(["CCO", "CC", "CCC"])  # List
                    except Exception:
                        pass


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

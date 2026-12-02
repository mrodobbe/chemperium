"""
Integration tests for training modules.

Tests the full training pipeline with a small artificial dataset
using molecular weight as an easy-to-predict property.
"""

import pytest
import numpy as np
import pandas as pd
import tempfile
import shutil
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors


# Test molecules with their molecular weights
TEST_MOLECULES = [
    ("C", 16.04),           # Methane
    ("CC", 30.07),          # Ethane
    ("CCC", 44.10),         # Propane
    ("CCCC", 58.12),        # Butane
    ("CCCCC", 72.15),       # Pentane
    ("CCCCCC", 86.18),      # Hexane
    ("CCO", 46.07),         # Ethanol
    ("CCCO", 60.10),        # Propanol
    ("CC(C)C", 58.12),      # Isobutane
    ("c1ccccc1", 78.11),    # Benzene
    ("Cc1ccccc1", 92.14),   # Toluene
    ("CCc1ccccc1", 106.17), # Ethylbenzene
]


@pytest.fixture(scope="module")
def test_data_dir():
    """Create a temporary directory with test data."""
    tmpdir = tempfile.mkdtemp()

    # Create training CSV
    df = pd.DataFrame({
        'smiles': [mol[0] for mol in TEST_MOLECULES],
        'mw': [mol[1] for mol in TEST_MOLECULES]
    })
    csv_path = Path(tmpdir) / "train_data.csv"
    df.to_csv(csv_path, index=False)

    # Create test CSV (subset)
    df_test = df.iloc[:4].copy()
    test_csv_path = Path(tmpdir) / "test_data.csv"
    df_test.to_csv(test_csv_path, index=False)

    yield tmpdir

    # Cleanup
    shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.fixture(scope="module")
def output_dir():
    """Create a temporary output directory."""
    tmpdir = tempfile.mkdtemp()
    yield tmpdir
    shutil.rmtree(tmpdir, ignore_errors=True)


class TestTrainFunction:
    """Integration tests for the train() function."""

    def test_train_mpnn_2d_minimal(self, test_data_dir, output_dir):
        """Test training a minimal 2D MPNN model."""
        import chemperium as cp

        csv_path = str(Path(test_data_dir) / "train_data.csv")
        save_dir = str(Path(output_dir) / "train_2d")

        # Train with minimal settings using correct API
        # Note: mode_2d only works with CLI, so we set include_3d=False directly
        # Also set mfd=False and topology=True to avoid 3D feature computation
        cp.train(
            input_file=csv_path,
            prop="mw",
            save_dir=save_dir,
            input_args={
                "max_epochs": 5,
                "batch_size": 4,
                "depth": 2,
                "hidden_size": 32,
                "num_layers": 1,
                "representation_size": 16,
                "hidden_message": 16,
                "patience": 3,
                "include_3d": False,
                "simple_features": True,
                "mean_readout": True,
                "mfd": False,
                "rdf": False,
                "topology": True,
            }
        )

        # Check output files exist
        save_path = Path(save_dir)
        assert save_path.exists()

    def test_train_ffn_morgan(self, test_data_dir, output_dir):
        """Test training FFN with Morgan fingerprints."""
        import chemperium as cp

        csv_path = str(Path(test_data_dir) / "train_data.csv")
        save_dir = str(Path(output_dir) / "train_morgan")

        cp.train(
            input_file=csv_path,
            prop="mw",
            save_dir=save_dir,
            input_args={
                "max_epochs": 5,
                "batch_size": 4,
                "hidden_size": 32,
                "num_layers": 1,
                "patience": 3,
                "fingerprint": "morgan",
                "include_3d": False,
            }
        )

        save_path = Path(save_dir)
        assert save_path.exists()


class TestTrainAndPredict:
    """Integration tests for train + predict workflow."""

    def test_train_and_predict(self, test_data_dir):
        """Train a model and make predictions."""
        import chemperium as cp

        tmpdir = tempfile.mkdtemp()
        csv_path = str(Path(test_data_dir) / "train_data.csv")
        save_dir = str(Path(tmpdir) / "model")

        try:
            # Train
            cp.train(
                input_file=csv_path,
                prop="mw",
                save_dir=save_dir,
                input_args={
                    "max_epochs": 10,
                    "batch_size": 4,
                    "depth": 2,
                    "hidden_size": 32,
                    "num_layers": 1,
                    "representation_size": 16,
                    "hidden_message": 16,
                    "patience": 5,
                    "include_3d": False,
                    "simple_features": True,
                    "mean_readout": True,
                    "store_models": True,
                    "mfd": False,
                    "rdf": False,
                    "topology": True,
                }
            )

            # Predict
            test_smiles = ["C", "CC", "CCC"]
            results = cp.test(
                smiles=test_smiles,
                prop="mw",
                save_dir=save_dir,
                return_results=True,
                input_args={
                    "include_3d": False,
                    "simple_features": True,
                    "mfd": False,
                    "rdf": False,
                }
            )

            assert results is not None
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestEvaluateModule:
    """Integration tests for evaluate.py module."""

    def test_compute_classification_metrics_binary(self):
        """Test binary classification metric computation."""
        from chemperium.training.evaluate import compute_classification_metrics

        y_true = np.array([0, 1, 1, 0, 1, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 0, 0, 0, 1, 1])
        y_proba = np.array([0.1, 0.9, 0.8, 0.2, 0.4, 0.3, 0.7, 0.85])

        metrics = compute_classification_metrics(y_true, y_pred, y_proba, 'binary')

        assert 'accuracy' in metrics
        assert 'f1' in metrics
        assert 'auc_roc' in metrics

    def test_compute_regression_metrics_manual(self):
        """Test regression metrics calculation."""
        from sklearn.metrics import mean_absolute_error, r2_score

        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.0, 2.9, 4.2, 4.8])

        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        r2 = r2_score(y_true, y_pred)

        assert mae < 0.2  # Should be small
        assert rmse < 0.2
        assert r2 > 0.9   # Should be high


class TestRunModule:
    """Integration tests for run.py module."""

    def test_loss_functions(self):
        """Test loss function selection."""
        from chemperium.training.run import get_loss_function_by_task
        import torch.nn as nn

        loss_reg = get_loss_function_by_task('regression')
        loss_bin = get_loss_function_by_task('binary')
        loss_multi = get_loss_function_by_task('multiclass')

        assert isinstance(loss_reg, nn.MSELoss)
        assert isinstance(loss_bin, nn.BCELoss)
        assert isinstance(loss_multi, nn.CrossEntropyLoss)

    def test_output_activation(self):
        """Test output activation selection."""
        from chemperium.training.run import get_output_activation_by_task

        assert get_output_activation_by_task('regression') == 'linear'
        assert get_output_activation_by_task('binary') == 'sigmoid'
        assert get_output_activation_by_task('multiclass') == 'linear'

    def test_output_dimension(self):
        """Test output dimension calculation."""
        from chemperium.training.run import get_output_dimension

        # Regression
        y_reg = np.array([1.0, 2.0, 3.0])
        assert get_output_dimension('regression', y_reg) == 1

        # Binary
        y_bin = np.array([0, 1, 0, 1])
        assert get_output_dimension('binary', y_bin) == 1

        # Multiclass
        y_multi = np.array([0, 1, 2, 0, 1])
        assert get_output_dimension('multiclass', y_multi) == 3


class TestDataLoaderIntegration:
    """Integration tests for data loading pipeline."""

    def test_dataloader_from_csv(self, test_data_dir):
        """Test creating DataLoader from CSV file."""
        from chemperium.data.load_data import DataLoader as ChemDataLoader
        from chemperium.data.load_test_data import TestInputArguments

        csv_path = str(Path(test_data_dir) / "train_data.csv")

        inp = TestInputArguments(dimension="2d")
        inp.property = ["mw"]
        inp.input_file = csv_path  # Correct attribute name
        inp.simple_features = True
        inp.no_hydrogens = False

        dl = ChemDataLoader(input_pars=inp, transfer=False, test=False)

        assert dl is not None
        assert len(dl.smiles) > 0
        assert len(dl.graphs) > 0

    def test_batch_creation(self, test_data_dir):
        """Test batch creation from molecular graphs."""
        from chemperium.data.load_data import DataLoader as ChemDataLoader
        from chemperium.data.load_test_data import TestInputArguments
        from chemperium.molecule.batch import create_data_loader

        csv_path = str(Path(test_data_dir) / "train_data.csv")

        inp = TestInputArguments(dimension="2d")
        inp.property = ["mw"]
        inp.input_file = csv_path
        inp.simple_features = True
        inp.no_hydrogens = False

        dl = ChemDataLoader(input_pars=inp, transfer=False, test=False)

        # Create PyTorch DataLoader
        y = np.array([[m[1]] for m in TEST_MOLECULES[:len(dl.graphs)]])
        torch_loader = create_data_loader(dl.graphs, y, batch_size=4, shuffle=False)

        # Get one batch
        batch = next(iter(torch_loader))

        assert len(batch) == 9  # 8 features + targets
        assert batch[0].shape[0] == 4  # batch size


class TestModelForwardPass:
    """Integration tests for model forward passes with real data."""

    def test_mpnn_forward_with_real_molecules(self, test_data_dir):
        """Test MPNN forward pass with real molecular data."""
        import torch
        from chemperium.data.load_data import DataLoader as ChemDataLoader
        from chemperium.data.load_test_data import TestInputArguments
        from chemperium.molecule.batch import create_data_loader
        from chemperium.model.mpnn import MPNN

        csv_path = str(Path(test_data_dir) / "train_data.csv")

        inp = TestInputArguments(dimension="2d")
        inp.property = ["mw"]
        inp.input_file = csv_path
        inp.simple_features = True
        inp.no_hydrogens = False

        dl = ChemDataLoader(input_pars=inp, transfer=False, test=False)

        # Get feature dimensions from first graph
        d_atoms = dl.graphs[0].atom_features.shape[1]
        d_bonds = dl.graphs[0].bond_representations.shape[1]

        # Create model
        model = MPNN(
            d_atoms=d_atoms,
            d_bonds=d_bonds,
            d_out=1,
            hidden_message=16,
            depth=2,
            representation_size=16,
            hidden_size=32,
            layers=1,
            include_3d=False,
            mean_readout=True,
            mfd=False,
        )

        # Create data loader
        y = np.array([[m[1]] for m in TEST_MOLECULES[:len(dl.graphs)]])
        torch_loader = create_data_loader(dl.graphs, y, batch_size=4, shuffle=False)

        # Forward pass
        model.eval()
        batch = next(iter(torch_loader))

        atom_features, bond_features, bond_pairs, xyz, \
            bond_neighbors, atom_neighbors, atom_bond_neighbors, \
            mol_features, targets = batch

        with torch.no_grad():
            output = model(
                atom_features, bond_features, bond_pairs, xyz,
                bond_neighbors, atom_neighbors, atom_bond_neighbors, mol_features
            )

        assert output.shape == (4, 1)
        assert not torch.isnan(output).any()

    def test_ffn_forward_with_fingerprints(self, test_data_dir):
        """Test FFN forward pass with Morgan fingerprints."""
        import torch
        from chemperium.features.fingerprint import Morgan
        from chemperium.model.ffn import NeuralNetwork
        from rdkit import Chem

        # Generate fingerprints
        smiles_list = [mol[0] for mol in TEST_MOLECULES]
        fps = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            morgan = Morgan(mol, radius=2, bits=1024)
            fps.append(morgan.make_fingerprint())

        fps = np.array(fps, dtype=np.float32)

        # Create model
        model = NeuralNetwork(
            input_size=1024,
            output_size=1,
            hidden_size=32,
            num_layers=2,
            hidden_activation="LeakyReLU",
        )

        # Forward pass
        model.eval()
        x = torch.tensor(fps[:4])

        with torch.no_grad():
            output = model(x)

        assert output.shape == (4, 1)
        assert not torch.isnan(output).any()


class TestTrainingLoop:
    """Integration tests for actual training loops."""

    def test_single_training_epoch(self, test_data_dir):
        """Test a single training epoch."""
        import torch
        import torch.nn as nn
        from chemperium.data.load_data import DataLoader as ChemDataLoader
        from chemperium.data.load_test_data import TestInputArguments
        from chemperium.molecule.batch import create_data_loader
        from chemperium.model.mpnn import MPNN

        csv_path = str(Path(test_data_dir) / "train_data.csv")

        inp = TestInputArguments(dimension="2d")
        inp.property = ["mw"]
        inp.input_file = csv_path
        inp.simple_features = True
        inp.no_hydrogens = False

        dl = ChemDataLoader(input_pars=inp, transfer=False, test=False)

        d_atoms = dl.graphs[0].atom_features.shape[1]
        d_bonds = dl.graphs[0].bond_representations.shape[1]

        model = MPNN(
            d_atoms=d_atoms,
            d_bonds=d_bonds,
            d_out=1,
            hidden_message=16,
            depth=2,
            representation_size=16,
            hidden_size=32,
            layers=1,
            include_3d=False,
            mean_readout=True,
            mfd=False,
        )

        y = np.array([[m[1]] for m in TEST_MOLECULES[:len(dl.graphs)]])
        torch_loader = create_data_loader(dl.graphs, y, batch_size=4, shuffle=True)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()

        # Train one epoch
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for batch in torch_loader:
            atom_features, bond_features, bond_pairs, xyz, \
                bond_neighbors, atom_neighbors, atom_bond_neighbors, \
                mol_features, targets = batch

            optimizer.zero_grad()
            output = model(
                atom_features, bond_features, bond_pairs, xyz,
                bond_neighbors, atom_neighbors, atom_bond_neighbors, mol_features
            )

            loss = criterion(output, targets)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        assert avg_loss > 0  # Loss should be positive
        assert not np.isnan(avg_loss)

    def test_training_reduces_loss(self, test_data_dir):
        """Test that training actually reduces loss over epochs."""
        import torch
        import torch.nn as nn
        from chemperium.data.load_data import DataLoader as ChemDataLoader
        from chemperium.data.load_test_data import TestInputArguments
        from chemperium.molecule.batch import create_data_loader
        from chemperium.model.mpnn import MPNN

        csv_path = str(Path(test_data_dir) / "train_data.csv")

        inp = TestInputArguments(dimension="2d")
        inp.property = ["mw"]
        inp.input_file = csv_path
        inp.simple_features = True
        inp.no_hydrogens = False

        dl = ChemDataLoader(input_pars=inp, transfer=False, test=False)

        d_atoms = dl.graphs[0].atom_features.shape[1]
        d_bonds = dl.graphs[0].bond_representations.shape[1]

        model = MPNN(
            d_atoms=d_atoms,
            d_bonds=d_bonds,
            d_out=1,
            hidden_message=32,
            depth=3,
            representation_size=32,
            hidden_size=64,
            layers=2,
            include_3d=False,
            mean_readout=True,
            mfd=False,
        )

        y = np.array([[m[1]] for m in TEST_MOLECULES[:len(dl.graphs)]])
        torch_loader = create_data_loader(dl.graphs, y, batch_size=4, shuffle=True)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()

        losses = []

        # Train multiple epochs
        for epoch in range(10):
            model.train()
            epoch_loss = 0.0
            n_batches = 0

            for batch in torch_loader:
                atom_features, bond_features, bond_pairs, xyz, \
                    bond_neighbors, atom_neighbors, atom_bond_neighbors, \
                    mol_features, targets = batch

                optimizer.zero_grad()
                output = model(
                    atom_features, bond_features, bond_pairs, xyz,
                    bond_neighbors, atom_neighbors, atom_bond_neighbors, mol_features
                )

                loss = criterion(output, targets)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            losses.append(epoch_loss / n_batches)

        # Loss should generally decrease
        # Check that final loss is less than initial loss
        assert losses[-1] < losses[0], f"Loss did not decrease: {losses[0]} -> {losses[-1]}"


class TestHPOModule:
    """Integration tests for hyperparameter optimization."""

    def test_hpo_minimal_trials(self, test_data_dir, output_dir):
        """Test HPO with minimal number of trials."""
        import chemperium as cp

        csv_path = str(Path(test_data_dir) / "train_data.csv")
        save_dir = str(Path(output_dir) / "hpo_test")

        # Run HPO with very few trials using correct API
        study = cp.optimize(
            input_file=csv_path,
            prop="mw",
            save_dir=save_dir,
            task_type="regression",
            input_args={
                "n_trials": 2,
                "n_folds": 2,
                "max_epochs": 3,
                "batch_size": 4,
                "include_3d": False,
                "simple_features": True,
                "mean_readout": True,
            }
        )

        assert study is not None
        assert len(study.trials) == 2

        # Best params should exist
        assert study.best_params is not None


class TestClassificationTraining:
    """Integration tests for classification tasks."""

    def test_binary_classification_training(self, test_data_dir, output_dir):
        """Test binary classification training."""
        import chemperium as cp

        # Create binary classification data
        tmpdir = tempfile.mkdtemp()
        df = pd.DataFrame({
            'smiles': [mol[0] for mol in TEST_MOLECULES],
            'is_large': [1 if mol[1] > 50 else 0 for mol in TEST_MOLECULES]
        })
        csv_path = Path(tmpdir) / "binary_data.csv"
        df.to_csv(csv_path, index=False)

        save_dir = str(Path(output_dir) / "binary_clf")

        try:
            cp.train(
                input_file=str(csv_path),
                prop="is_large",
                save_dir=save_dir,
                input_args={
                    "max_epochs": 5,
                    "batch_size": 4,
                    "depth": 2,
                    "hidden_size": 32,
                    "num_layers": 1,
                    "representation_size": 16,
                    "hidden_message": 16,
                    "patience": 3,
                    "include_3d": False,
                    "simple_features": True,
                    "mean_readout": True,
                    "mfd": False,
                    "rdf": False,
                    "topology": True,
                    "activation": "sigmoid",
                    "task_type": "binary",
                }
            )

            save_path = Path(save_dir)
            assert save_path.exists()
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestEarlyStopping:
    """Tests for early stopping functionality."""

    def test_early_stopping_initialization(self):
        """Test EarlyStopping class initialization."""
        from chemperium.training.run import EarlyStopping

        es = EarlyStopping(patience=5)
        assert es.patience == 5
        assert es.counter == 0
        assert es.best_score is None
        assert es.early_stop is False

    def test_early_stopping_improvement(self):
        """Test early stopping with improving scores."""
        import torch.nn as nn
        from chemperium.training.run import EarlyStopping

        es = EarlyStopping(patience=3)
        # Create a dummy model for the call
        dummy_model = nn.Linear(10, 1)

        # Improving losses (lower is better)
        es(100.0, dummy_model)
        assert not es.early_stop
        es(90.0, dummy_model)
        assert not es.early_stop
        es(80.0, dummy_model)
        assert not es.early_stop

    def test_early_stopping_triggers(self):
        """Test that early stopping triggers after patience exceeded."""
        import torch.nn as nn
        from chemperium.training.run import EarlyStopping

        es = EarlyStopping(patience=3)
        dummy_model = nn.Linear(10, 1)

        es(100.0, dummy_model)  # Best so far
        es(110.0, dummy_model)  # Worse, counter=1
        es(120.0, dummy_model)  # Worse, counter=2
        es(130.0, dummy_model)  # Worse, counter=3

        assert es.early_stop

    def test_early_stopping_restores_best_weights(self):
        """Test that load_best_model restores the best epoch's weights, not the last epoch's."""
        import torch
        import torch.nn as nn
        from chemperium.training.run import EarlyStopping

        es = EarlyStopping(patience=3)
        model = nn.Linear(10, 1)

        es(100.0, model)  # Best so far, checkpoint saved
        best_weight = model.weight.detach().clone()

        with torch.no_grad():
            model.weight.add_(1.0)  # In-place update, as optimizer.step() does
        es(110.0, model)  # Worse, no new checkpoint

        es.load_best_model(model)
        assert torch.equal(model.weight, best_weight)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

"""
Tests for multiclass and multilabel classification support.

Tests cover:
- Helper functions (get_loss_function_by_task, get_output_activation_by_task, get_output_dimension)
- Training epoch functions with different task types
- Evaluation functions with different task types
- TestInputArguments defaults
"""

import pytest
import numpy as np
import torch
import torch.nn as nn
from unittest.mock import MagicMock, patch
import pandas as pd

# Import the functions to test
from chemperium.training.run import (
    get_loss_function_by_task,
    get_output_activation_by_task,
    get_output_dimension,
    MaskedMSELoss,
    MaskedBCELoss,
)
from chemperium.training.evaluate import compute_classification_metrics
from chemperium.data.load_test_data import TestInputArguments


class TestGetLossFunctionByTask:
    """Tests for get_loss_function_by_task helper function."""

    def test_binary_loss(self):
        """Test binary classification returns BCELoss."""
        loss_fn = get_loss_function_by_task('binary', masked=False)
        assert isinstance(loss_fn, nn.BCELoss)

    def test_binary_loss_masked(self):
        """Test binary classification with masking returns MaskedBCELoss."""
        loss_fn = get_loss_function_by_task('binary', masked=True)
        assert isinstance(loss_fn, MaskedBCELoss)

    def test_multiclass_loss(self):
        """Test multiclass classification returns CrossEntropyLoss."""
        loss_fn = get_loss_function_by_task('multiclass', masked=False)
        assert isinstance(loss_fn, nn.CrossEntropyLoss)

    def test_multiclass_loss_masked_ignored(self):
        """Test multiclass with masked=True still returns CrossEntropyLoss (no masked version)."""
        loss_fn = get_loss_function_by_task('multiclass', masked=True)
        assert isinstance(loss_fn, nn.CrossEntropyLoss)

    def test_multilabel_loss(self):
        """Multilabel loss equals BCEWithLogitsLoss when no label is missing."""
        loss_fn = get_loss_function_by_task('multilabel', masked=False)
        torch.manual_seed(0)
        y_pred = torch.randn(6, 3)
        y_true = torch.randint(0, 2, (6, 3)).float()
        assert torch.allclose(loss_fn(y_pred, y_true), nn.BCEWithLogitsLoss()(y_pred, y_true))

    def test_regression_loss(self):
        """Test regression returns MSELoss."""
        loss_fn = get_loss_function_by_task('regression', masked=False)
        assert isinstance(loss_fn, nn.MSELoss)

    def test_regression_loss_masked(self):
        """Test regression with masking returns MaskedMSELoss."""
        loss_fn = get_loss_function_by_task('regression', masked=True)
        assert isinstance(loss_fn, MaskedMSELoss)

    def test_unknown_task_type_raises(self):
        """Test unknown task type raises ValueError."""
        with pytest.raises(ValueError, match="Unknown task type"):
            get_loss_function_by_task('unknown_task')


class TestGetOutputActivationByTask:
    """Tests for get_output_activation_by_task helper function."""

    def test_binary_activation(self):
        """Test binary classification returns sigmoid."""
        activation = get_output_activation_by_task('binary')
        assert activation == 'sigmoid'

    def test_multiclass_activation(self):
        """Test multiclass classification returns linear."""
        activation = get_output_activation_by_task('multiclass')
        assert activation == 'linear'

    def test_multilabel_activation(self):
        """Test multilabel classification returns linear."""
        activation = get_output_activation_by_task('multilabel')
        assert activation == 'linear'

    def test_regression_activation(self):
        """Test regression returns linear."""
        activation = get_output_activation_by_task('regression')
        assert activation == 'linear'

    def test_unknown_task_type_raises(self):
        """Test unknown task type raises ValueError."""
        with pytest.raises(ValueError, match="Unknown task type"):
            get_output_activation_by_task('unknown_task')


class TestGetOutputDimension:
    """Tests for get_output_dimension helper function."""

    def test_binary_dimension(self):
        """Test binary classification always returns 1."""
        y = np.array([0, 1, 0, 1, 1])
        dim = get_output_dimension('binary', y)
        assert dim == 1

    def test_multiclass_dimension_from_data(self):
        """Test multiclass infers num_classes from data."""
        y = np.array([0, 1, 2, 3, 2, 1, 0])
        dim = get_output_dimension('multiclass', y)
        assert dim == 4  # 4 unique classes

    def test_multiclass_dimension_explicit(self):
        """Test multiclass uses explicit num_classes if provided."""
        y = np.array([0, 1, 2])
        dim = get_output_dimension('multiclass', y, num_classes=5)
        assert dim == 5

    def test_multilabel_dimension_2d(self):
        """Test multilabel returns number of labels from 2D array."""
        y = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0]])
        dim = get_output_dimension('multilabel', y)
        assert dim == 3

    def test_multilabel_dimension_1d(self):
        """Test multilabel with 1D array returns 1."""
        y = np.array([1, 0, 1])
        dim = get_output_dimension('multilabel', y)
        assert dim == 1

    def test_regression_dimension_1d(self):
        """Test regression with 1D array returns 1."""
        y = np.array([1.5, 2.3, 3.1])
        dim = get_output_dimension('regression', y)
        assert dim == 1

    def test_regression_dimension_2d(self):
        """Test regression with 2D array returns number of outputs."""
        y = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        dim = get_output_dimension('regression', y)
        assert dim == 2


class TestLossFunctionForwardPass:
    """Tests that loss functions work correctly with appropriate inputs."""

    def test_binary_loss_forward(self):
        """Test BCELoss forward pass."""
        loss_fn = get_loss_function_by_task('binary')
        y_pred = torch.sigmoid(torch.randn(10, 1))
        y_true = torch.randint(0, 2, (10, 1)).float()
        loss = loss_fn(y_pred, y_true)
        assert loss.shape == torch.Size([])
        assert not torch.isnan(loss)

    def test_multiclass_loss_forward(self):
        """Test CrossEntropyLoss forward pass with proper shapes."""
        loss_fn = get_loss_function_by_task('multiclass')
        y_pred = torch.randn(10, 5)  # 10 samples, 5 classes
        y_true = torch.randint(0, 5, (10,))  # class indices
        loss = loss_fn(y_pred, y_true)
        assert loss.shape == torch.Size([])
        assert not torch.isnan(loss)

    def test_multilabel_loss_forward(self):
        """Test BCEWithLogitsLoss forward pass."""
        loss_fn = get_loss_function_by_task('multilabel')
        y_pred = torch.randn(10, 3)  # 10 samples, 3 labels
        y_true = torch.randint(0, 2, (10, 3)).float()
        loss = loss_fn(y_pred, y_true)
        assert loss.shape == torch.Size([])
        assert not torch.isnan(loss)

    def test_regression_loss_forward(self):
        """Test MSELoss forward pass."""
        loss_fn = get_loss_function_by_task('regression')
        y_pred = torch.randn(10, 1)
        y_true = torch.randn(10, 1)
        loss = loss_fn(y_pred, y_true)
        assert loss.shape == torch.Size([])
        assert not torch.isnan(loss)

    def test_masked_mse_loss_forward(self):
        """Test MaskedMSELoss ignores NaN values."""
        loss_fn = get_loss_function_by_task('regression', masked=True)
        y_pred = torch.tensor([[1.0], [2.0], [3.0]])
        y_true = torch.tensor([[1.0], [float('nan')], [3.0]])
        loss = loss_fn(y_pred, y_true)
        # Loss should only consider non-NaN values
        assert not torch.isnan(loss)
        # Should be 0 since predictions match true values for non-NaN entries
        assert loss.item() == pytest.approx(0.0)


class TestComputeClassificationMetrics:
    """Tests for compute_classification_metrics function."""

    def test_binary_metrics(self):
        """Test binary classification metrics computation."""
        y_true = np.array([0, 1, 1, 0, 1, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 0, 0, 0, 1, 1])
        y_pred_proba = np.array([0.1, 0.9, 0.8, 0.2, 0.4, 0.3, 0.7, 0.85])

        metrics = compute_classification_metrics(y_true, y_pred, y_pred_proba, 'binary')

        assert 'accuracy' in metrics
        assert 'f1' in metrics
        assert 'auc_roc' in metrics
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['f1'] <= 1

    def test_multiclass_metrics(self):
        """Test multiclass classification metrics computation."""
        y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1])
        y_pred = np.array([0, 1, 2, 0, 2, 2, 1, 1])
        # Probabilities for 3 classes
        y_pred_proba = np.array([
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.7, 0.2, 0.1],
            [0.1, 0.3, 0.6],
            [0.1, 0.1, 0.8],
            [0.3, 0.5, 0.2],
            [0.2, 0.7, 0.1],
        ])

        metrics = compute_classification_metrics(y_true, y_pred, y_pred_proba, 'multiclass', num_classes=3)

        assert 'accuracy' in metrics
        assert 'f1_macro' in metrics
        assert 'auc_roc' in metrics
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['f1_macro'] <= 1

    def test_multilabel_metrics(self):
        """Test multilabel classification metrics computation."""
        y_true = np.array([
            [1, 0, 1],
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 1],
        ])
        y_pred = np.array([
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 0],
            [0, 0, 0],
        ])
        y_pred_proba = np.array([
            [0.9, 0.2, 0.8],
            [0.1, 0.9, 0.6],
            [0.8, 0.7, 0.3],
            [0.2, 0.3, 0.4],
        ])

        metrics = compute_classification_metrics(y_true, y_pred, y_pred_proba, 'multilabel')

        assert 'f1_micro' in metrics
        assert 'f1_macro' in metrics
        assert 'exact_match' in metrics
        assert 0 <= metrics['f1_micro'] <= 1
        assert 0 <= metrics['f1_macro'] <= 1
        assert 0 <= metrics['exact_match'] <= 1


class TestTestInputArguments:
    """Tests for TestInputArguments class defaults."""

    def test_default_task_type(self):
        """Test that task_type defaults to 'regression'."""
        inp = TestInputArguments()
        assert hasattr(inp, 'task_type')
        assert inp.task_type == 'regression'

    def test_default_num_classes(self):
        """Test that num_classes defaults to None."""
        inp = TestInputArguments()
        assert hasattr(inp, 'num_classes')
        assert inp.num_classes is None

    def test_2d_dimension_settings(self):
        """Test settings when initialized with '2d' dimension."""
        inp = TestInputArguments(dimension='2d')
        assert inp.task_type == 'regression'
        assert inp.num_classes is None
        assert inp.include_3d is False

    def test_3d_dimension_settings(self):
        """Test settings when initialized with '3d' dimension."""
        inp = TestInputArguments(dimension='3d')
        assert inp.task_type == 'regression'
        assert inp.num_classes is None
        assert inp.include_3d is True


class TestTrainEpochTaskTypes:
    """Integration tests for train_epoch with different task types."""

    @pytest.fixture
    def simple_ffn_model(self):
        """Create a simple FFN model for testing."""
        return nn.Sequential(
            nn.Linear(10, 5),
            nn.ReLU(),
            nn.Linear(5, 1),
            nn.Sigmoid()
        )

    @pytest.fixture
    def multiclass_ffn_model(self):
        """Create a simple FFN model for multiclass."""
        return nn.Sequential(
            nn.Linear(10, 5),
            nn.ReLU(),
            nn.Linear(5, 3),  # 3 classes
        )

    @pytest.fixture
    def multilabel_ffn_model(self):
        """Create a simple FFN model for multilabel."""
        return nn.Sequential(
            nn.Linear(10, 5),
            nn.ReLU(),
            nn.Linear(5, 3),  # 3 labels
        )

    def test_binary_training_step(self, simple_ffn_model):
        """Test a single binary classification training step."""
        model = simple_ffn_model
        optimizer = torch.optim.Adam(model.parameters())
        criterion = get_loss_function_by_task('binary')

        X = torch.randn(8, 10)
        y = torch.randint(0, 2, (8, 1)).float()

        model.train()
        optimizer.zero_grad()
        y_pred = model(X)
        loss = criterion(y_pred, y)
        loss.backward()
        optimizer.step()

        assert not torch.isnan(loss)

    def test_multiclass_training_step(self, multiclass_ffn_model):
        """Test a single multiclass classification training step."""
        model = multiclass_ffn_model
        optimizer = torch.optim.Adam(model.parameters())
        criterion = get_loss_function_by_task('multiclass')

        X = torch.randn(8, 10)
        y = torch.randint(0, 3, (8,))  # Class indices

        model.train()
        optimizer.zero_grad()
        y_pred = model(X)
        loss = criterion(y_pred, y)
        loss.backward()
        optimizer.step()

        assert not torch.isnan(loss)

    def test_multilabel_training_step(self, multilabel_ffn_model):
        """Test a single multilabel classification training step."""
        model = multilabel_ffn_model
        optimizer = torch.optim.Adam(model.parameters())
        criterion = get_loss_function_by_task('multilabel')

        X = torch.randn(8, 10)
        y = torch.randint(0, 2, (8, 3)).float()  # 3 binary labels

        model.train()
        optimizer.zero_grad()
        y_pred = model(X)
        loss = criterion(y_pred, y)
        loss.backward()
        optimizer.step()

        assert not torch.isnan(loss)


class TestEvaluationPostProcessing:
    """Tests for evaluation post-processing (softmax, sigmoid, thresholding)."""

    def test_multiclass_softmax_argmax(self):
        """Test multiclass prediction post-processing."""
        # Raw logits from model
        logits = torch.tensor([
            [2.0, 0.5, -1.0],
            [-0.5, 1.5, 0.3],
            [0.1, 0.2, 2.5],
        ])

        proba = torch.nn.functional.softmax(logits, dim=1).numpy()
        y_pred = np.argmax(proba, axis=1)

        assert y_pred.shape == (3,)
        assert y_pred[0] == 0  # First sample: class 0 has highest logit
        assert y_pred[1] == 1  # Second sample: class 1 has highest logit
        assert y_pred[2] == 2  # Third sample: class 2 has highest logit

        # Probabilities should sum to 1
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_multilabel_sigmoid_threshold(self):
        """Test multilabel prediction post-processing."""
        # Raw logits from model
        logits = np.array([
            [2.0, -2.0, 0.0],
            [-1.0, 1.0, 0.5],
        ])

        proba = 1 / (1 + np.exp(-logits))  # sigmoid
        y_pred = (proba >= 0.5).astype(int)

        assert y_pred.shape == (2, 3)
        assert y_pred[0, 0] == 1  # High logit -> prob > 0.5
        assert y_pred[0, 1] == 0  # Low logit -> prob < 0.5
        assert y_pred[0, 2] == 1  # Zero logit -> prob = 0.5

    def test_binary_threshold(self):
        """Test binary prediction thresholding."""
        proba = np.array([0.1, 0.4, 0.5, 0.6, 0.9])
        y_pred = (proba > 0.5).astype(int)

        expected = np.array([0, 0, 0, 1, 1])
        np.testing.assert_array_equal(y_pred, expected)


class TestBackwardCompatibility:
    """Tests to ensure backward compatibility with existing code."""

    def test_task_type_default_regression(self):
        """Test that missing task_type defaults to regression behavior."""
        inp = MagicMock()
        inp.task_type = None  # Not set
        inp.activation = 'linear'

        # Simulate the inference logic from evaluate.py
        task_type = getattr(inp, 'task_type', None)
        if task_type is None:
            if inp.activation == 'sigmoid':
                task_type = 'binary'
            elif inp.activation == 'softmax':
                task_type = 'multiclass'
            else:
                task_type = 'regression'

        assert task_type == 'regression'

    def test_task_type_infer_binary(self):
        """Test that sigmoid activation infers binary task."""
        inp = MagicMock()
        del inp.task_type  # Simulate old inp without task_type
        inp.activation = 'sigmoid'

        task_type = getattr(inp, 'task_type', None)
        if task_type is None:
            if inp.activation == 'sigmoid':
                task_type = 'binary'
            elif inp.activation == 'softmax':
                task_type = 'multiclass'
            else:
                task_type = 'regression'

        assert task_type == 'binary'

    def test_task_type_infer_multiclass(self):
        """Test that softmax activation infers multiclass task."""
        inp = MagicMock()
        del inp.task_type
        inp.activation = 'softmax'

        task_type = getattr(inp, 'task_type', None)
        if task_type is None:
            if inp.activation == 'sigmoid':
                task_type = 'binary'
            elif inp.activation == 'softmax':
                task_type = 'multiclass'
            else:
                task_type = 'regression'

        assert task_type == 'multiclass'


class TestEndToEndScenarios:
    """End-to-end tests simulating real usage scenarios."""

    def test_multiclass_full_pipeline(self):
        """Test multiclass from data to metrics."""
        # Simulate data
        n_samples = 100
        n_features = 10
        n_classes = 5

        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, n_classes, n_samples)

        # Get output dimension
        output_dim = get_output_dimension('multiclass', y, n_classes)
        assert output_dim == n_classes

        # Get loss function
        criterion = get_loss_function_by_task('multiclass')

        # Get activation
        activation = get_output_activation_by_task('multiclass')
        assert activation == 'linear'

        # Create model
        model = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim)
        )

        # Training step
        model.train()
        optimizer = torch.optim.Adam(model.parameters())

        X_tensor = torch.FloatTensor(X[:32])
        y_tensor = torch.LongTensor(y[:32])

        optimizer.zero_grad()
        logits = model(X_tensor)
        loss = criterion(logits, y_tensor)
        loss.backward()
        optimizer.step()

        # Evaluation
        model.eval()
        with torch.no_grad():
            logits = model(torch.FloatTensor(X))
            proba = torch.nn.functional.softmax(logits, dim=1).numpy()
            y_pred = np.argmax(proba, axis=1)

        # Compute metrics
        metrics = compute_classification_metrics(y, y_pred, proba, 'multiclass', n_classes)
        assert 'accuracy' in metrics
        assert 'f1_macro' in metrics

    def test_multilabel_full_pipeline(self):
        """Test multilabel from data to metrics."""
        # Simulate data
        n_samples = 100
        n_features = 10
        n_labels = 4

        X = np.random.randn(n_samples, n_features)
        y = np.random.randint(0, 2, (n_samples, n_labels))

        # Get output dimension
        output_dim = get_output_dimension('multilabel', y)
        assert output_dim == n_labels

        # Get loss function
        criterion = get_loss_function_by_task('multilabel')

        # Get activation
        activation = get_output_activation_by_task('multilabel')
        assert activation == 'linear'

        # Create model
        model = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim)
        )

        # Training step
        model.train()
        optimizer = torch.optim.Adam(model.parameters())

        X_tensor = torch.FloatTensor(X[:32])
        y_tensor = torch.FloatTensor(y[:32])

        optimizer.zero_grad()
        logits = model(X_tensor)
        loss = criterion(logits, y_tensor)
        loss.backward()
        optimizer.step()

        # Evaluation
        model.eval()
        with torch.no_grad():
            logits = model(torch.FloatTensor(X)).numpy()
            proba = 1 / (1 + np.exp(-logits))
            y_pred = (proba >= 0.5).astype(int)

        # Compute metrics
        metrics = compute_classification_metrics(y, y_pred, proba, 'multilabel')
        assert 'f1_micro' in metrics
        assert 'f1_macro' in metrics
        assert 'exact_match' in metrics


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

"""
Tests for CLI convenience flags.

Tests cover:
- --2d convenience flag
- --3d convenience flag
- Flag interactions with other arguments
"""

import pytest
import sys
from unittest.mock import patch


class TestConvenienceFlags2D:
    """Tests for --2d convenience flag."""

    def test_2d_flag_sets_include_3d_false(self):
        """Test --2d sets include_3d to False."""
        from chemperium.inp import InputArguments

        with patch.object(sys, 'argv', ['test', '--2d']):
            inp = InputArguments()

        assert inp.include_3d is False

    def test_2d_flag_sets_simple_features(self):
        """Test --2d sets simple_features to True."""
        from chemperium.inp import InputArguments

        with patch.object(sys, 'argv', ['test', '--2d']):
            inp = InputArguments()

        assert inp.simple_features is True

    def test_2d_flag_sets_mean_readout(self):
        """Test --2d sets mean_readout to True."""
        from chemperium.inp import InputArguments

        with patch.object(sys, 'argv', ['test', '--2d']):
            inp = InputArguments()

        assert inp.mean_readout is True


class TestConvenienceFlags3D:
    """Tests for --3d convenience flag."""

    def test_3d_flag_sets_include_3d_true(self):
        """Test --3d sets include_3d to True."""
        from chemperium.inp import InputArguments

        with patch.object(sys, 'argv', ['test', '--3d']):
            inp = InputArguments()

        assert inp.include_3d is True

    def test_3d_flag_sets_rdf(self):
        """Test --3d sets rdf to True."""
        from chemperium.inp import InputArguments

        with patch.object(sys, 'argv', ['test', '--3d']):
            inp = InputArguments()

        assert inp.rdf is True

    def test_3d_flag_sets_mfd(self):
        """Test --3d sets mfd to True."""
        from chemperium.inp import InputArguments

        with patch.object(sys, 'argv', ['test', '--3d']):
            inp = InputArguments()

        assert inp.mfd is True

    def test_3d_flag_sets_mean_readout(self):
        """Test --3d sets mean_readout to True."""
        from chemperium.inp import InputArguments

        with patch.object(sys, 'argv', ['test', '--3d']):
            inp = InputArguments()

        assert inp.mean_readout is True


class TestFlagInteractions:
    """Tests for flag interactions."""

    def test_no_model_flags_is_an_error(self):
        """Training an MPNN without --2d, --3d, --simple or --rdf would use empty atom features."""
        from chemperium.inp import InputArguments

        with patch.object(sys, 'argv', ['test']):
            with pytest.raises(ValueError, match="--2d"):
                InputArguments()

    def test_no_model_flags_allowed_outside_mpnn_training(self):
        """Fingerprint training and test mode do not need the graph feature flags."""
        from chemperium.inp import InputArguments

        with patch.object(sys, 'argv', ['test', '--fingerprint', 'morgan']):
            assert InputArguments().fingerprint == "morgan"
        with patch.object(sys, 'argv', ['test']):
            assert InputArguments(training_type="test").training_type == "test"

    def test_test_data_switches_on_external_test(self):
        """--test_data is enough for chemperium-train to predict the external test set."""
        from chemperium.inp import InputArguments

        with patch.object(sys, 'argv', ['test', '--2d', '--test_data', 'ext.csv']):
            assert InputArguments().test is True
        with patch.object(sys, 'argv', ['test', '--2d']):
            assert InputArguments().test is False

    def test_2d_flag_alone(self):
        """Test that --2d flag applies all expected settings."""
        from chemperium.inp import InputArguments

        with patch.object(sys, 'argv', ['test', '--2d']):
            inp = InputArguments()

        # --2d should set these
        assert inp.include_3d is False
        assert inp.simple_features is True
        assert inp.mean_readout is True

    def test_3d_flag_alone(self):
        """Test that --3d flag applies all expected settings."""
        from chemperium.inp import InputArguments

        with patch.object(sys, 'argv', ['test', '--3d']):
            inp = InputArguments()

        # --3d should set these
        assert inp.include_3d is True
        assert inp.rdf is True
        assert inp.mfd is True
        assert inp.mean_readout is True

    def test_2d_flag_with_other_args(self):
        """Test --2d flag combined with other arguments."""
        from chemperium.inp import InputArguments

        with patch.object(sys, 'argv', ['test', '--2d', '--epochs', '100', '--batch', '32']):
            inp = InputArguments()

        assert inp.include_3d is False
        assert inp.max_epochs == 100
        assert inp.batch_size == 32

    def test_3d_flag_with_other_args(self):
        """Test --3d flag combined with other arguments."""
        from chemperium.inp import InputArguments

        with patch.object(sys, 'argv', ['test', '--3d', '--epochs', '200', '--depth', '4']):
            inp = InputArguments()

        assert inp.include_3d is True
        assert inp.rdf is True
        assert inp.max_epochs == 200
        assert inp.depth == 4


class TestFlagHelp:
    """Tests for flag help text."""

    def test_2d_flag_in_parser(self):
        """Test --2d flag is registered in ArgParser."""
        from chemperium.inp import ArgParser

        ap = ArgParser()

        # Check parser has the argument
        actions = {a.dest: a for a in ap.parser._actions}
        assert 'mode_2d' in actions

    def test_3d_flag_in_parser(self):
        """Test --3d flag is registered in ArgParser."""
        from chemperium.inp import ArgParser

        ap = ArgParser()

        actions = {a.dest: a for a in ap.parser._actions}
        assert 'mode_3d' in actions


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

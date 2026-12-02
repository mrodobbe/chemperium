"""Tests for the unified predictor auto-detection and dispatch."""

import json
import os
import tempfile

import pytest

from chemperium.training.unified_predict import detect_model_type


class TestDetectModelType:
    """Tests for detect_model_type()."""

    def test_distillation_detected(self, tmp_path):
        (tmp_path / "distill_config.json").write_text("{}")
        assert detect_model_type(str(tmp_path)) == "distillation"

    def test_fusion_detected_by_subdirs(self, tmp_path):
        (tmp_path / "mpnn_model").mkdir()
        (tmp_path / "distill_model").mkdir()
        assert detect_model_type(str(tmp_path)) == "fusion"

    def test_fusion_detected_by_model_type(self, tmp_path):
        config = {"model_type": "Fusion_concat", "input_args": {}}
        (tmp_path / "model_config.json").write_text(json.dumps(config))
        assert detect_model_type(str(tmp_path)) == "fusion"

    def test_fusion_detected_by_fusion_type_key(self, tmp_path):
        config = {"model_type": "SomeModel", "fusion_type": "cross_attention",
                  "input_args": {}}
        (tmp_path / "model_config.json").write_text(json.dumps(config))
        assert detect_model_type(str(tmp_path)) == "fusion"

    def test_standard_mpnn_detected(self, tmp_path):
        config = {"model_type": "MPNN", "input_args": {}}
        (tmp_path / "model_config.json").write_text(json.dumps(config))
        assert detect_model_type(str(tmp_path)) == "standard"

    def test_standard_ffn_detected(self, tmp_path):
        config = {"model_type": "NeuralNetwork", "input_args": {}}
        (tmp_path / "model_config.json").write_text(json.dumps(config))
        assert detect_model_type(str(tmp_path)) == "standard"

    def test_standard_empty_model_type(self, tmp_path):
        config = {"model_type": "", "input_args": {}}
        (tmp_path / "model_config.json").write_text(json.dumps(config))
        assert detect_model_type(str(tmp_path)) == "standard"

    def test_standard_null_model_type(self, tmp_path):
        config = {"model_type": None, "input_args": {}}
        (tmp_path / "model_config.json").write_text(json.dumps(config))
        assert detect_model_type(str(tmp_path)) == "standard"

    def test_no_config_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Cannot detect model type"):
            detect_model_type(str(tmp_path))

    def test_embedding_ffn_detected(self, tmp_path):
        config = {"model_type": "EmbeddingFFN", "input_args": {}}
        (tmp_path / "model_config.json").write_text(json.dumps(config))
        assert detect_model_type(str(tmp_path)) == "embedding"

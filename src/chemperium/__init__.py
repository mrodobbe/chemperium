"""Chemperium: Deep learning toolkit for molecular property prediction.

This package provides message-passing neural networks (MPNN) and feed-forward
networks for predicting molecular properties from SMILES or 3D structures.

Main API:
    train: Train models on molecular data
    test: Evaluate models on external datasets
    optimize: Run hyperparameter optimization
    distill: Train distillation MPNN to predict text embeddings
    distill_hpo: HPO for distillation MPNN architecture
    DistilledPredictor: Predict text embeddings from SMILES (no LLM needed)
    Predictor: Unified predictor — auto-detects architecture, loads once, predicts many
    predict: One-shot unified prediction (convenience wrapper)
    detect_model_type: Auto-detect model architecture from config files
    Thermo: Predict thermochemical properties (H298, S298, Cp)
    Liquid: General property predictor for any pretrained model
    Representation: Unified extractor of learned representations \u2014 auto-detects
        architecture and pulls intermediate activations from any model type
        (standard MPNN/FFN, distillation, fusion, embedding)
    UnifiedRepresentation: Explicit name for the unified extractor (same class)
    extract_representation: One-shot convenience wrapper

CLI Commands (after pip install):
    chemperium-train: Train models from command line
    chemperium-test: Test models from command line
    chemperium-hpo: Run hyperparameter optimization from command line
    chemperium-predict: Unified prediction from any saved model
    chemperium-representation: Unified representation extraction from any saved model
    chemperium-distill: Train distillation models from command line
    chemperium-distill-hpo: HPO for distillation from command line
"""

from .__about__ import __version__
from .training.predict import Thermo, Liquid
from .training.unified_represent import (
    UnifiedRepresentation,
    UnifiedRepresentation as Representation,
    extract_representation,
)
from .training.train import train
from .training.test import test
from .training.hpo import run_hpo as optimize
from .training.distill import run_distillation_training as distill
from .training.distill import run_distillation_hpo as distill_hpo
from .training.distill_predict import DistilledPredictor
from .training.run import predict_fusion
from .training.unified_predict import Predictor, predict, detect_model_type

__all__ = [
    "__version__",
    "train",
    "test",
    "optimize",
    "distill",
    "distill_hpo",
    "predict_fusion",
    "DistilledPredictor",
    "Thermo",
    "Liquid",
    "Representation",
    "UnifiedRepresentation",
    "extract_representation",
    "Predictor",
    "predict",
    "detect_model_type",
]

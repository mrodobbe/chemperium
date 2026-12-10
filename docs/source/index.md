# chemperium

*Portmanteau of the Latin words Chemia and Imperium: "a chemical empire".*

chemperium is a deep-learning toolkit for molecular property prediction, built on PyTorch and RDKit. It trains
message-passing neural networks (MPNNs) on 2D molecular graphs or 3D geometries, feed-forward networks on
fingerprints, and ensembles of either. Hyperparameter optimisation runs through Optuna.

- 2D and 3D MPNNs, the latter with distance-weighted message passing
- feed-forward networks on Morgan, MACCS, RDF or GauL-HDAD fingerprints
- regression and binary, multiclass and multilabel classification
- ensembles with uncertainty estimates, transfer learning and fine-tuning from pretrained weights
- hyperparameter optimisation with cross-validation
- one predictor class that loads any saved chemperium model, and extraction of learned representations
- a Python API and command-line tools

```{toctree}
:maxdepth: 2
:caption: User guide

concepts
installation
quickstart
data
models
training
prediction
transfer
hpo
text
```

```{toctree}
:maxdepth: 2
:caption: Settings

options
losses
cli
```

```{toctree}
:maxdepth: 2
:caption: Trained models

biodeg/index
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
changelog
citation
```

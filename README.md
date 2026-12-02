[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

# Chemperium
*Portmanteau of the Latin words Chemia and Imperium: "a chemical empire"*

Chemperium is a deep-learning toolkit for molecular property prediction, built on PyTorch and RDKit.
It trains message-passing neural networks (MPNNs) on 2D molecular graphs or 3D geometries, feed-forward networks
on fingerprints, and ensembles of either, with hyperparameter optimisation through Optuna.

## Features

- **3D MPNNs** with distance-weighted message passing, and **2D MPNNs** for topology-only predictions
- **Fingerprint-based FFNs** (Morgan, MACCS, RDF, GauL-HDAD)
- **Task types**: regression, and binary, multiclass and multilabel classification
- **Ensembles** with uncertainty estimates, **transfer learning** and fine-tuning from pretrained weights
- **Hyperparameter optimisation** with Optuna and cross-validation
- **Text-informed models**: distillation of text embeddings into an MPNN, and fusion of graph and text embeddings
- **One predictor** for any saved chemperium model, and extraction of learned representations
- **Python API and command-line tools**

Chemperium is the framework: it holds the architectures and the training and prediction code. Trained models are
published in separate packages built on it, such as
[chemperium-biodeg](https://github.com/mrodobbe/chemperium-biodeg) for ready biodegradability
(see [Trained Models and Datasets](#trained-models-and-datasets)).

Documentation: <https://chemperium.readthedocs.io>

## Table of Contents
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Python API](#python-api)
  - [Training Models](#training-models)
  - [Predicting](#predicting)
  - [Hyperparameter Optimization](#hyperparameter-optimization)
  - [Distillation and Fusion with Text Embeddings](#distillation-and-fusion-with-text-embeddings)
  - [Molecular Representations](#molecular-representations)
- [Command-Line Interface](#command-line-interface)
- [Configuration Options](#configuration-options)
- [Trained Models and Datasets](#trained-models-and-datasets)
- [Reference](#reference)
- [Contributing and Licence](#contributing-and-licence)

## Installation

Chemperium requires Python 3.10 or newer and NumPy 2. PyTorch, RDKit, scikit-learn, SciPy and Optuna are
installed with it.

```bash
# Create a virtual environment (recommended)
conda create -n chemperium python=3.12
conda activate chemperium

# Optional: CPU-only PyTorch, much smaller than the default CUDA build
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install chemperium
```

To install the development version from a clone:

```bash
git clone https://github.com/mrodobbe/chemperium.git
cd chemperium
pip install -e .
```

Optional extras: `plot` (matplotlib, for `chemperium.postprocessing.plots`), `llm` (sentence-transformers, for
text embeddings), `wandb` (experiment logging), `test` and `doc`. For example: `pip install "chemperium[plot]"`.

## Quick Start

```python
import chemperium as cp

# Train a 2D MPNN ensemble of 5 models from SMILES
cp.train("data.csv", "logP", "./model_output/",
         {"include_3d": False, "simple_features": True, "rdf": False, "mfd": False,
          "outer_folds": 5, "store_models": True})

# Predict with the saved model
predictor = cp.Predictor("./model_output/")
predictor.predict(["CCO", "CC(=O)O"])["dataframe"]

# Hyperparameter optimisation (2D MPNN by default)
study = cp.optimize("data.csv", "logP", "./hpo_output/", task_type="regression")
```

## Python API

### Training Models

`chemperium.train()` trains an MPNN or fingerprint-based model. **Its default is a 3D MPNN**, which needs the
geometry of each molecule in an `xyz`, `molblock` or `mol2block` column. For SMILES-only data, switch 3D off as
in the Quick Start.

**Set `store_models` (`--store_models` on the command line) to save the trained weights.** Without it, training
writes only the predictions and logs, and the model cannot be loaded for prediction later.

```python
import chemperium as cp

# 3D MPNN (default), molecules.csv has an xyz column
cp.train("molecules.csv", "logP", "./output/", {"store_models": True})

# Custom configuration: two properties, 5-model ensemble
config = {
    "max_epochs": 500,
    "batch_size": 64,
    "depth": 5,              # message-passing iterations
    "hidden_size": 256,      # FFN hidden layer size
    "hidden_message": 64,    # message-passing hidden size
    "num_layers": 4,         # FFN layers
    "dropout": 0.1,
    "outer_folds": 5,        # number of ensemble models (> 1 trains an ensemble)
    "store_models": True,    # save the weights
}
cp.train("molecules.csv", ["logP", "logS"], "./output/", config)

# Fingerprint-based model: Morgan and MACCS need no geometry, so switch 3D off
cp.train("molecules.csv", "activity", "./output/",
         {"fingerprint": "morgan", "include_3d": False, "max_epochs": 300, "store_models": True})
```

The keys of the configuration dictionary are attribute names, which differ from some command-line flags (for
example `max_epochs` for `--epochs`, `batch_size` for `--batch`, `outer_folds` for `--folds`).
**An unknown key is ignored without an error**, so check the spelling. See
[Configuration Options](#configuration-options).

**Input CSV format.** A SMILES column (`isosmiles`, `smiles` or `SMILES`) and one column per property:
```csv
smiles,logP,logS
CCO,-0.31,-0.74
CC(=O)O,-0.17,-0.48
```

**Task types.** Set `task_type` to `regression` (the default in Python), `binary`, `multiclass` (also set
`num_classes`) or `multilabel`. A binary ensemble with one property also writes its out-of-fold predictions and
the MCC-optimal threshold (`oof_predictions.csv`, `oof_threshold.json`).

**Transfer learning.** Set `transfer_file` and `transfer_property` to pretrain on a large dataset and then retrain
on the small one. On the command line, `--init_dir DIR` starts training from the weights of a pretrained model.

### Predicting

`chemperium.Predictor` detects the architecture of a saved model, loads it once and predicts many times:

```python
import chemperium as cp

predictor = cp.Predictor("./model/")
result = predictor.predict(["CCO", "CC(=O)O", "c1ccccc1"])

result["dataframe"]      # smiles, logP_prediction, logP_uncertainty
result["predictions"]    # NumPy array (ensemble mean)
result["uncertainty"]    # NumPy array (ensemble standard deviation)

# 3D models also need coordinates
result = predictor.predict(smiles, xyz=xyz_blocks)
```

`chemperium.test()` is the older interface. It needs the same configuration as was used for training:

```python
results = cp.test(["CCO", "CC(=O)O"], "logP", "./model/", return_results=True)
```

Molecules that cannot be featurised are left out of the results, and each one is reported as a warning through
Python's `logging` (logger `chemperium.data`) with the reason. Graph models skip molecules with 120 or more bonds
after hydrogens are added.

### Hyperparameter Optimization

`chemperium.optimize()` runs an Optuna search with k-fold cross-validation. It prints the training command for the
best trial. Its default model is a 2D MPNN.

```python
import chemperium as cp

# Regression with a 3D MPNN
study = cp.optimize(
    "molecules.csv",
    "logP",
    "./hpo_results/",
    task_type="regression",
    input_args={
        "n_trials": 100,
        "n_folds": 5,
        "include_3d": True,
        "mean_readout": True,
    }
)
print(f"Best value: {study.best_value:.4f}")
print(f"Best params: {study.best_params}")

# Binary classification (2D MPNN)
study = cp.optimize(
    "molecules.csv",
    "active",
    "./hpo_binary/",
    task_type="binary",
    input_args={"n_trials": 50, "optimize_metric": "auc_roc"}
)

# Fingerprint-based optimization
study = cp.optimize(
    "molecules.csv",
    "active",
    "./hpo_morgan/",
    task_type="binary",
    input_args={"fingerprint": "morgan", "n_trials": 50}
)
```

HPO settings: `n_trials` (default 100), `n_folds` (5), `optimize_metric` (chosen from the task type), `max_epochs`
(700), `patience` (75), `seed` (210995).

### Distillation and Fusion with Text Embeddings

Chemperium can use a text description of each molecule next to its graph. The descriptions are a column of the
input CSV (`--description_column`, default `llm_description`). Chemperium does not write them. Encoding them needs
the `llm` extra (sentence-transformers).

- **Distillation** trains an MPNN to predict the text embedding of a molecule from its graph, so that no
  description is needed at prediction time.
- **Fusion** trains a model on the learned representation of a pretrained MPNN together with a text embedding,
  joined by concatenation or by cross-attention.

```bash
# Distil the text embeddings into a 2D MPNN ensemble
chemperium-distill --distill --data train.csv --property logP --save_dir ./distill \
    --text_encoder_model all-MiniLM-L6-v2 --description_column llm_description \
    --2d --ensemble --folds 10
```

```python
import chemperium as cp

embeddings = cp.DistilledPredictor("./distill").predict(["CCO", "c1ccccc1"])   # one row per molecule
```

Fusion is a mode of `chemperium-train` (`--fusion`, with `--fusion_type concat` or `cross_attention`). It takes
the pretrained MPNN from `--embedding_dir` and its hyperparameters from an HPO run in `--hpo_dir`. The text
embeddings come from a distilled model (`--distill_model_dir`), from a file (`--text_embedding_file`), or are
encoded from the description column. A distilled model can also be the starting point of a property model
(`--init_dir`). `cp.Predictor` loads distilled and fusion models like any other.

### Molecular Representations

Extract learned representations, the activations of a named layer, from any saved model:

```python
import chemperium as cp

rep = cp.Representation("./model/")
rep.get_layer_info()                               # available layers and their sizes
embeddings = rep.get_embeddings(["CCO", "CC(=O)O"], layer="readout")
```

## Command-Line Interface

| Command | Does |
|---|---|
| `chemperium-train` | train a model or ensemble |
| `chemperium-test` | predict an external test set with a trained model |
| `chemperium-hpo` | hyperparameter optimisation (with `--hpo`) |
| `chemperium-predict` | predict with any saved model |
| `chemperium-representation` | extract learned representations |
| `chemperium-oof` | recompute out-of-fold predictions and thresholds of an ensemble |
| `chemperium-distill`, `chemperium-distill-hpo` | train, or optimise, an MPNN that predicts text embeddings |

The command line also defaults to 3D. Add `--2d` for SMILES-only data.

### Training

```bash
# 2D MPNN, regression
chemperium-train --data molecules.csv --property logP --save_dir ./output \
    --2d --task_type regression --store_models --epochs 500 --batch 64 --depth 5 --hidden_size 256

# 3D MPNN with RDF and MFD features
chemperium-train --data molecules.csv --property logP --save_dir ./output \
    --3d --task_type regression --store_models --cutoff 2.1

# Fingerprint model (Morgan and MACCS need no geometry: add --2d)
chemperium-train --data molecules.csv --property logP --save_dir ./output \
    --fingerprint morgan --2d --task_type regression --store_models

# Ensemble of 5 models
chemperium-train --data molecules.csv --property logP --save_dir ./output \
    --2d --task_type regression --store_models --ensemble --folds 5
```

`--task_type` defaults to `binary` on the command line, so set it for regression. `--store_models` saves the
weights, which `chemperium-predict` and `chemperium-test` need.

### Predicting

```bash
chemperium-predict --model_dir ./output --smiles CCO "CC(=O)O"
chemperium-predict --model_dir ./output --smiles_file test_molecules.csv --output predictions.csv

# older interface: pass the same --property and feature flags as for training
chemperium-test --save_dir ./output --test_data test_molecules.csv --property logP --2d
```

### Hyperparameter Optimization

```bash
# Binary classification, 2D MPNN
chemperium-hpo --hpo --data molecules.csv --property active \
    --save_dir ./hpo --task_type binary --2d --n_trials 100

# Regression with 3D MPNN
chemperium-hpo --hpo --data molecules.csv --property logP \
    --save_dir ./hpo --task_type regression --3d

# Fingerprint-based
chemperium-hpo --hpo --data molecules.csv --property active \
    --save_dir ./hpo --task_type binary --fingerprint morgan --2d

# View all options
chemperium-hpo --help
```

## Configuration Options

Key parameters. The Python API (`train`, `test`) and the command line have different defaults for some of them.

| Category | Command line | Python key | Description | Default (CLI) | Default (Python) |
|----------|--------------|------------|-------------|---------------|------------------|
| **Architecture** | `--depth` | `depth` | Message-passing iterations | 6 | 5 |
| | `--hidden_message` | `hidden_message` | Message hidden dimension | 512 | 64 |
| | `--hidden_size` | `hidden_size` | FFN hidden dimension | 500 | 256 |
| | `--num_layers` | `num_layers` | FFN layers | 5 | 5 |
| | `--representation_size` | `representation_size` | Molecular embedding size | 256 | 256 |
| **Training** | `--epochs` | `max_epochs` | Maximum training epochs | 700 | 700 |
| | `--batch` | `batch_size` | Batch size | 128 | 64 |
| | `--init_lr` | `init_lr` | Initial learning rate | 1e-4 | 1e-3 |
| | `--patience` | `patience` | Early-stopping patience | 75 | 50 |
| | `--task_type` | `task_type` | regression, binary, multiclass, multilabel | binary | regression |
| **Regularization** | `--dropout` | `dropout` | Dropout rate | 0.0 | 0.0 |
| | `--l2` | `l2` | L2 regularization | 0.0 | 0.0 |
| **Features** | `--2d` / `--3d` | `include_3d` | Use 3D geometry | 3D | 3D |
| | `--rdf` | `rdf` | Radial distribution features | off | on |
| | `--mfd` | `mfd` | Molecular feature descriptors | off | on |
| | `--fingerprint` | `fingerprint` | morgan, maccs, rdf or hdad | none (MPNN) | none (MPNN) |
| **Ensemble** | `--ensemble --folds N` | `outer_folds` | Number of ensemble models | 1 | 1 |
| **Output** | `--store_models` | `store_models` | Save the trained weights | off | off |

`chemperium-train --help` lists every option.

## Trained Models and Datasets

Chemperium does not ship trained models. They are published in separate packages that depend on chemperium and
give a ready-to-use predictor for one application:

| Package | Predicts |
|---|---|
| [chemperium-biodeg](https://github.com/mrodobbe/chemperium-biodeg) | OECD 301D ready biodegradability |

The training datasets of the 2024 paper are in the [Zenodo repository](https://www.doi.org/10.5281/zenodo.11409710).
The trained models in that record were saved with an earlier, Keras-based version of chemperium (`.keras` files).
Chemperium 1.x loads PyTorch weights only (`.safetensors` or `.pt`) and cannot read them. `chemperium.Thermo` and
`chemperium.Liquid`, the wrappers for the thermochemistry and liquid-phase models, are still in the API, but they
need PyTorch versions of those models.

## Reference

When using Chemperium, please cite:

Dobbelaere, M.R., Lengyel, I., Stevens, C.V. et al. Geometric deep learning for molecular property predictions with chemical accuracy across chemical space. *J Cheminform* **16**, 99 (2024). https://doi.org/10.1186/s13321-024-00895-0

```bibtex
@ARTICLE{Dobbelaere2024,
  title     = "Geometric deep learning for molecular property predictions
               with chemical accuracy across chemical space",
  author    = "Dobbelaere, Maarten R. and Lengyel, Istvan and
               Stevens, Christian V. and Van Geem, Kevin M.",
  journal   = "Journal of Cheminformatics",
  volume    = 16,
  number    = 99,
  year      = 2024,
  doi       = "10.1186/s13321-024-00895-0"
}
```

## Contributing and Licence

Bug reports and questions go to the [issue tracker](https://github.com/mrodobbe/chemperium/issues). See
[CONTRIBUTING.md](https://github.com/mrodobbe/chemperium/blob/master/CONTRIBUTING.md) for the development setup
and [CHANGELOG.md](https://github.com/mrodobbe/chemperium/blob/master/CHANGELOG.md) for what changed in each
version. Chemperium is released under the [MIT licence](https://github.com/mrodobbe/chemperium/blob/master/LICENSE).

## Acknowledgments

Developed with support from:
- Research Fund of Flanders (FWO-Vlaanderen, grant 1S45522N)
- European Research Council (ERC grant 818607)
- European Union's Horizon Programme (grant 101057816, [TransPharm](https://transforming-pharma.eu/))

<img src="https://raw.githubusercontent.com/mrodobbe/chemperium/master/misc/fwo.png" alt="fwo" height="50"/> <br> <br>
<img src="https://raw.githubusercontent.com/mrodobbe/chemperium/master/misc/transpharm.png" alt="transpharm" height="100"/>
<img src="https://raw.githubusercontent.com/mrodobbe/chemperium/master/misc/eu.png" alt="EU" height="50"/>

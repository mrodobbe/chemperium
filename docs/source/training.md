# Training

{doc}`quickstart` trains a first regression model. This page covers the other task types, ensembles, external
test sets and the files that training writes. The examples use a 2D model; every option works the same way for
the other {doc}`model types <models>`.

In the Python examples, `two_d` stands for the settings of a 2D model:

```python
import chemperium as cp

two_d = {"include_3d": False, "simple_features": True, "rdf": False, "mfd": False}
```

## Regression

One property:

::::{tab-set}
:::{tab-item} Command line
```bash
chemperium-train --data esol.csv --property logS --save_dir ./esol_model --2d --task_type regression --store_models
```
:::
:::{tab-item} Python
```python
cp.train("esol.csv", "logS", "./esol_model/", {**two_d, "store_models": True})
```
:::
::::

Several properties in one model. The network gets one output per property and learns them together, which helps
when the properties are related. If not every molecule has a value for every property, leave those cells empty
and add `--masked`:

::::{tab-set}
:::{tab-item} Command line
```bash
chemperium-train --data molecules.csv --property logP,logS --save_dir ./multi_model --2d --task_type regression --masked --store_models
```
:::
:::{tab-item} Python
```python
cp.train("molecules.csv", ["logP", "logS"], "./multi_model/", {**two_d, "masked": True, "store_models": True})
```
:::
::::

## Binary classification

The property column holds 0 or 1. The example uses BBBP, a table of about 2,000 molecules labelled by whether
they cross the blood–brain barrier:

```python
import pandas as pd

url = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv"
pd.read_csv(url)[["smiles", "p_np"]].to_csv("bbbp.csv", index=False)
```

::::{tab-set}
:::{tab-item} Command line
```bash
chemperium-train --data bbbp.csv --property p_np --save_dir ./bbbp_model --2d --task_type binary --store_models
```
:::
:::{tab-item} Python
```python
cp.train("bbbp.csv", "p_np", "./bbbp_model/", {**two_d, "task_type": "binary", "store_models": True})
```
:::
::::

The model predicts the probability of class 1. Rare classes are weighted up automatically ({doc}`losses`).
Training prints the accuracy, the F1 score and the area under the ROC curve for the test set, with a threshold of
0.5. A few SMILES in this table cannot be read by RDKit; they are skipped and listed in the log.

## Multiclass classification

The property column holds a class number from 0 to C−1:

::::{tab-set}
:::{tab-item} Command line
```bash
chemperium-train --data molecules.csv --property level --save_dir ./level_model --2d --task_type multiclass --num_classes 3 --store_models
```
:::
:::{tab-item} Python
```python
cp.train("molecules.csv", "level", "./level_model/",
         {**two_d, "task_type": "multiclass", "num_classes": 3, "store_models": True})
```
:::
::::

Predictions contain the most probable class and the probability of every class.

## Multilabel classification

Several yes/no columns, learned by one model. The example uses three assays of Tox21. Many molecules were not
measured in every assay; those cells are empty and are left out automatically:

```python
import pandas as pd

url = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz"
pd.read_csv(url)[["smiles", "NR-AR", "NR-AhR", "SR-ARE"]].to_csv("tox21.csv", index=False)
```

::::{tab-set}
:::{tab-item} Command line
```bash
chemperium-train --data tox21.csv --property NR-AR,NR-AhR,SR-ARE --save_dir ./tox_model --2d --task_type multilabel --store_models
```
:::
:::{tab-item} Python
```python
cp.train("tox21.csv", ["NR-AR", "NR-AhR", "SR-ARE"], "./tox_model/",
         {**two_d, "task_type": "multilabel", "store_models": True})
```
:::
::::

## Ensembles

An ensemble of N models is trained on N different splits of the data. Predictions are the mean of the members
and the uncertainty is their standard deviation.

::::{tab-set}
:::{tab-item} Command line
```bash
chemperium-train --data bbbp.csv --property p_np --save_dir ./bbbp_ensemble --2d --task_type binary --store_models --ensemble --folds 10
```
:::
:::{tab-item} Python
```python
cp.train("bbbp.csv", "p_np", "./bbbp_ensemble/",
         {**two_d, "task_type": "binary", "outer_folds": 10, "store_models": True})
```
:::
::::

How the data is used: 10% is set aside as the test set. The rest is cut into N parts. Member *i* uses part *i*
as its validation set, for early stopping, and trains on the other parts. With N = 10, each member trains on 81%
of the data. On the command line, `--folds` must be at least 2 and goes together with `--ensemble`.

For an ensemble, judge the model on `test_preds.csv`. The molecules in `validation_preds.csv` were training data
for most members, so that file looks better than the model is.

**Decision threshold.** A binary ensemble with one property also writes `oof_predictions.csv` and
`oof_threshold.json`. For each molecule, the *out-of-fold* prediction is the one of the member that did not train
on it. The threshold file holds the probability cut-off that maximises the Matthews correlation coefficient on
these predictions. It is a better choice than 0.5 when the classes are imbalanced. `chemperium-oof --save_dir
./bbbp_ensemble --metric f1` recomputes it with another metric.

## Checking on an external test set

To predict a second file after training, for example molecules from another source:

::::{tab-set}
:::{tab-item} Command line
```bash
chemperium-train --data esol.csv --property logS --save_dir ./esol_model --2d --task_type regression --store_models --test_data other_molecules.csv
```
:::
:::{tab-item} Python
```python
cp.train("esol.csv", "logS", "./esol_model/", {**two_d, "store_models": True, "test_file": "other_molecules.csv"})
```
:::
::::

The predictions are written to `external_test_preds.csv` (`external_test_ensemble_preds.csv` for an ensemble).
The file needs a header and a SMILES column, and for a 3D model a geometry column.

To train on all your data without an internal test set, set the split to `--ratio 0.9 0.1 0`
(`"ratio": (0.9, 0.1, 0.0)`).

## Output files

| File | Written | Content |
|---|---|---|
| `model_config.json` | always | every setting and the architecture |
| `validation_preds.csv` | always | predictions and true values of the validation set |
| `test_preds.csv` | when the test fraction is not 0 | predictions and true values of the test set |
| `model.safetensors`, `model.json` | with `store_models`, single model | the weights |
| `model_<i>.safetensors`, `model_<i>.json` | with `store_models`, ensemble | the weights of member *i* |
| `scaler.json` | with `store_models`, when targets are scaled | the scaling of the targets |
| `oof_predictions.csv`, `oof_threshold.json` | binary ensemble, one property | out-of-fold predictions and threshold |
| `external_test_preds.csv` | with an external test file | its predictions |
| `gmm_dictionary.json` | GauL-HDAD | the fitted Gaussian mixtures |
| `train_<date>_<time>.log` | command line | the log, with the loss of every epoch |

Columns of the prediction files, for a property `p`:

| Task | Columns |
|---|---|
| regression | `smiles`, `p_true`, `p_prediction`, `p_error` |
| binary | `smiles`, `p_true`, `p_prediction` (probability of class 1) |
| multiclass | `smiles`, `p_true`, `p_prediction` (class), `p_proba_class_0`, `p_proba_class_1`, ... |
| multilabel | `smiles`, and per label `p_true`, `p_prediction` (0 or 1), `p_proba` |
| ensembles | the same, plus `p_sd`, the standard deviation over the members |

The metrics are printed and written to the log; they are not saved in a separate file.

## Reproducibility

`--seed` (`seed`) fixes the split and the initial weights. Two runs with the same seed, data, settings and
hardware give the same split. Results on a GPU can still differ in the last digits.

## Logging to Weights & Biases

Add `--wandb --wandb_project my-project` (`"wandb": True, "wandb_project": "my-project"`) to follow the loss
curves online. It needs `pip install "chemperium[wandb]"`.

## Next

- {doc}`options` explains every setting, {doc}`losses` the loss functions.
- {doc}`hpo` searches for good settings automatically.
- {doc}`prediction` uses the trained model.

# Quick start

This page goes from a public dataset to a trained model and predictions, first on the command line and then in
Python. It takes about ten minutes on a laptop. New to the subject? Read {doc}`concepts` first.

## 1. Get a dataset

The example uses ESOL, a table of 1,128 molecules with their measured solubility in water (log of mol/L). This
script downloads it and keeps the two columns that are needed:

```python
import pandas as pd

url = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv"
df = pd.read_csv(url)
df = df.rename(columns={"measured log solubility in mols per litre": "logS"})[["smiles", "logS"]]
df["smiles"] = df["smiles"].str.strip()
df.to_csv("esol.csv", index=False)
```

`esol.csv` now looks like this:

```text
smiles,logS
OCC3OC(OCC2OC(OC(C#N)c1ccccc1)C(O)C(O)C2O)C(O)C(O)C3O,-0.77
Cc1occc1C(=O)Nc2ccccc2,-3.3
```

Your own data needs the same form: a SMILES column and one column per property. See {doc}`data`.

## 2. Train a model

::::{tab-set}
:::{tab-item} Command line
```bash
chemperium-train --data esol.csv --property logS --save_dir ./esol_model --2d --task_type regression --store_models
```
:::
:::{tab-item} Python
```python
import chemperium as cp

two_d = {"include_3d": False, "simple_features": True, "rdf": False, "mfd": False}
cp.train("esol.csv", "logS", "./esol_model/", {**two_d, "store_models": True})
```
:::
::::

What the options mean:

| Option | Meaning |
|---|---|
| `--data esol.csv` | the training table |
| `--property logS` | the column to learn |
| `--save_dir ./esol_model` | the folder for the model and the results |
| `--2d` | a 2D model: it needs SMILES only. In Python, the `two_d` settings do the same |
| `--task_type regression` | the property is a number. In Python this is the default |
| `--store_models` | save the trained weights, so that the model can be used afterwards |

```{important}
Always give `--2d` or `--3d` on the command line, and `--task_type`. In Python, {func}`chemperium.train` builds a
**3D** model unless you pass the `two_d` settings, and a 3D model needs a geometry for every molecule.
Without `--store_models` (`"store_models": True`), only predictions are written and the model itself is lost.
```

During training, one line per epoch shows the loss on the training and validation sets. Training stops by itself
when the validation loss no longer improves (at most 700 epochs). On a laptop without a GPU, one epoch of this
dataset takes about 20 seconds. For a first try, add `--epochs 30` (`"max_epochs": 30`).

At the end, three numbers are printed for the test set and again for the validation set: `MAE`, `RMSE` and `R2`.
MAE is the mean absolute error and RMSE the root-mean-square error, both in the units of the property. R² is 1
for perfect predictions and 0 for a model that always predicts the average.

## 3. Look at the results

The folder `esol_model` contains:

| File | Content |
|---|---|
| `test_preds.csv` | predictions for the test set, next to the true values. This is the honest check of the model |
| `validation_preds.csv` | the same for the validation set |
| `model.safetensors` | the trained weights |
| `model_config.json` | all settings of this training |
| `scaler.json` | how the property was scaled |
| `train_<date>_<time>.log` | the log (command line only) |

Open `test_preds.csv` in a spreadsheet, or plot it:

```python
import pandas as pd

df = pd.read_csv("esol_model/test_preds.csv")
df.plot.scatter("logS_true", "logS_prediction")
```

## 4. Predict new molecules

::::{tab-set}
:::{tab-item} Command line
```bash
chemperium-predict --model_dir ./esol_model --smiles CCO c1ccccc1 "CC(=O)Oc1ccccc1C(=O)O"
```

The predictions are written to `esol_model/predictions.csv`. For many molecules, put them in a CSV file:

```bash
chemperium-predict --model_dir ./esol_model --smiles_file new_molecules.csv --smiles_column smiles --output predictions.csv
```
:::
:::{tab-item} Python
```python
import chemperium as cp

predictor = cp.Predictor("./esol_model/")
result = predictor.predict(["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O"])
print(result["dataframe"])     # columns: smiles, logS_prediction
```
:::
::::

## 5. Make it better

**Train an ensemble.** Five models instead of one give a more accurate prediction and an uncertainty for every
molecule:

::::{tab-set}
:::{tab-item} Command line
```bash
chemperium-train --data esol.csv --property logS --save_dir ./esol_ensemble --2d --task_type regression --store_models --ensemble --folds 5
```
:::
:::{tab-item} Python
```python
cp.train("esol.csv", "logS", "./esol_ensemble/", {**two_d, "outer_folds": 5, "store_models": True})
```
:::
::::

**Tune the hyperparameters.** {doc}`hpo` searches for the best network size and learning rate.

**Compare with a baseline.** A Morgan fingerprint model trains in seconds and shows whether the MPNN is worth
its training time:

```bash
chemperium-train --data esol.csv --property logS --save_dir ./esol_morgan --fingerprint morgan --2d --task_type regression --store_models
```

## Where to go next

| I want to ... | Page |
|---|---|
| use my own data, or 3D geometries | {doc}`data` |
| choose between 2D, 3D, fingerprints and GauL-HDAD | {doc}`models` |
| predict classes instead of numbers, or several properties | {doc}`training` |
| reuse a model for a small dataset | {doc}`transfer` |
| understand and change the settings | {doc}`options`, {doc}`losses` |

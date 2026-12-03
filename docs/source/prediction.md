# Prediction and representations

## Predict with a saved model

A model folder written with `store_models` holds everything that prediction needs. {class}`chemperium.Predictor`
reads the settings in the folder, works out what kind of model it is (2D or 3D MPNN, fingerprint model,
ensemble, ...) and loads the weights once. You do not repeat any training option.

::::{tab-set}
:::{tab-item} Python
```python
import chemperium as cp

predictor = cp.Predictor("./esol_model/")
result = predictor.predict(["CCO", "c1ccccc1"])

result["dataframe"]       # pandas DataFrame: smiles, logS_prediction (and logS_uncertainty for an ensemble)
result["predictions"]     # NumPy array of the predictions
result["uncertainty"]     # NumPy array of the ensemble standard deviation, None for a single model
result["smiles"]          # the molecules that were predicted
```

Keep the `predictor` object and call `predict` as often as needed; the model is loaded only once. For a single
call, `cp.predict("./esol_model/", ["CCO"])` does both steps.
:::
:::{tab-item} Command line
```bash
# A few molecules
chemperium-predict --model_dir ./esol_model --smiles CCO c1ccccc1

# A CSV file with a header and a SMILES column
chemperium-predict --model_dir ./esol_model --smiles_file molecules.csv --smiles_column smiles --output predictions.csv
```

Without `--output`, the result is written to `predictions.csv` in the model folder. Without `--smiles_column`,
the first column of the file is read. Put SMILES that contain brackets or other special characters in quotes.
:::
::::

### What the prediction is

| Task | `<property>_prediction` |
|---|---|
| regression | the property, in the units of the training data |
| binary | the probability of class 1. Apply your own threshold, for example the one in `oof_threshold.json` |
| multiclass | the most probable class. `<property>_proba_class_<c>` holds the probability of each class |
| multilabel | the probability of each label |

For an ensemble, the prediction is the mean of the members, and `<property>_uncertainty` is their standard
deviation. A high uncertainty is a warning that the molecule may lie outside what the model has learned. It is
not a guaranteed error bar.

```python
import json

result = cp.Predictor("./bbbp_ensemble/").predict(["CCO", "c1ccccc1"])
threshold = json.load(open("./bbbp_ensemble/oof_threshold.json"))["optimal_threshold_oof"]
classes = (result["predictions"] >= threshold).astype(int)
```

### 3D models

A model trained on supplied geometries needs a geometry for each molecule, as XYZ text (see {doc}`data`):

```python
predictor = cp.Predictor("./esol_3d/")
result = predictor.predict(smiles_list, xyz=xyz_list)
```

A model trained with `--ff` (`ff_3d`) generates the geometries itself, so SMILES are enough, also on the command
line. `chemperium-predict` has no option for geometries; use Python for models trained on supplied ones.

### Molecules that are left out

Molecules that cannot be converted are skipped: SMILES that RDKit cannot read, molecules with 120 or more bonds
for a 2D MPNN, and molecules for which no geometry could be generated. Compare `result["smiles"]` with your input
to find them. Each one is reported, with the reason, as a warning of the `chemperium.data` logger.

### Older interfaces

{func}`chemperium.test` and `chemperium-test` predict with a model trained by {func}`~chemperium.train` and
write `external_test_preds.csv` into the model folder. `chemperium-test` reads a file without a header, with the
SMILES in the first column. New code should use {class}`~chemperium.Predictor`.

## Learned representations

An MPNN turns each molecule into a vector before it predicts the property. That vector is a description of the
molecule that the model has learned, and it can be used elsewhere: as input for another model, to measure how
similar molecules are, or to draw a map of a dataset.

{class}`chemperium.Representation` returns the output of a layer of a saved model:

::::{tab-set}
:::{tab-item} Python
```python
import chemperium as cp

rep = cp.Representation("./esol_model/")
rep.get_layer_info()
# {'readout': 256, 'fc_0': 500, 'fc_1': 500, 'fc_2': 500, 'fc_3': 500, 'fc_4': 500,
#  'penultimate': 500, 'all': 2756}

smiles, vectors = rep.predict(["CCO", "c1ccccc1"], layer="readout")
vectors.shape      # (2, 256)
```
:::
:::{tab-item} Command line
```bash
# Which layers does the model have?
chemperium-representation --model_dir ./esol_model --list_layers

# Save the vectors of a file of molecules
chemperium-representation --model_dir ./esol_model --smiles_file molecules.csv --smiles_column smiles --layer readout --output vectors.npz
```

The `.npz` file holds the arrays `smiles` and `embeddings`; read it with `numpy.load("vectors.npz",
allow_pickle=True)`. `--format csv` writes a table with one column per dimension instead.
:::
::::

The layers of an MPNN:

| Layer | What it is |
|---|---|
| `readout` | the molecular vector after message passing, of length `representation_size`. The most general description |
| `fc_0`, `fc_1`, ... | the output of each feed-forward layer. Later layers are closer to the trained property |
| `penultimate` | the last feed-forward layer, just before the prediction |
| `all` | `readout` and all feed-forward layers joined |

For a 3D model, create the object with `dimension="3d"` and pass `xyz=` to `predict`. If the model is an
ensemble, its first member is used. Fingerprint models have no learned representation to extract.

### Example: a scikit-learn model on learned vectors

```python
import pandas as pd
import chemperium as cp
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score

df = pd.read_csv("freesolv.csv")
rep = cp.Representation("./lipo_model/")
smiles, X = rep.predict(df["smiles"].tolist(), layer="readout")

y = df.set_index("smiles").loc[smiles, "dGhyd"]     # molecules that could not be converted are not in `smiles`
scores = cross_val_score(RandomForestRegressor(), X, y, scoring="neg_root_mean_squared_error", cv=5)
print(-scores.mean())
```

chemperium can also train a neural network on these vectors itself; see {doc}`transfer`.

## Trained models

chemperium does not ship trained models. They are published in separate packages that depend on chemperium, such
as [chemperium-biodeg](https://github.com/mrodobbe/chemperium-biodeg) for OECD 301D ready biodegradability.

{class}`~chemperium.Thermo` (gas-phase thermochemistry: enthalpy, entropy, heat capacity, Gibbs energy, NASA
polynomials) and {class}`~chemperium.Liquid` (boiling point, critical properties, logP, logS) are wrappers that
load such a model from a local directory:

```python
bp = cp.Liquid("bp", "2d", "./bp_model/")
bp.predict(["CCO", "c1ccccc1"])
```

They need PyTorch weights (`.safetensors` or `.pt`). The training data of the 2024 paper are on
[Zenodo](https://www.doi.org/10.5281/zenodo.11409710). The trained models in that record were saved with an earlier,
Keras-based version of chemperium (`.keras` files) and cannot be loaded by chemperium 1.x.

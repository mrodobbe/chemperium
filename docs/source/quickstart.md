# Quick start

## Input data

Training data is a CSV file with one row per molecule. It needs a SMILES column, named `isosmiles`, `smiles` or `SMILES`,
and one column per target property:

```text
smiles,logP,logS
CCO,-0.31,-0.74
CC(=O)O,-0.17,-0.48
```

3D models also need the geometry of each molecule, in an `xyz`, `molblock` or `mol2block` column.

## Train, predict, optimise

```python
import chemperium as cp

# 2D MPNN, 5-member ensemble
cp.train("molecules.csv", "logP", "./logp_model/",
         {"include_3d": False, "simple_features": True, "rdf": False, "mfd": False,
          "outer_folds": 5, "store_models": True})

# Predict with any saved chemperium model
predictor = cp.Predictor("./logp_model/")
result = predictor.predict(["CCO", "c1ccccc1"])
result["dataframe"]          # SMILES, prediction and ensemble uncertainty per property

# Hyperparameter optimisation with cross-validation
study = cp.optimize("molecules.csv", "logP", "./logp_hpo/", task_type="regression",
                    input_args={"n_trials": 50})
study.best_params
```

The same steps from the command line:

```bash
chemperium-train --data molecules.csv --property logP --save_dir ./logp_model --2d --task_type regression --store_models --ensemble --folds 5
chemperium-predict --model_dir ./logp_model --smiles CCO c1ccccc1
chemperium-hpo --hpo --data molecules.csv --property logP --save_dir ./logp_hpo --task_type regression --2d
```

```{important}
{func}`chemperium.train` and {func}`chemperium.test` default to a **3D** model (`include_3d=True`, with RDF and MFD
features). `chemperium-train` and `chemperium-hpo` also use the 3D geometry (RDF and MFD only with `--3d`) unless you
pass `--2d` or `--topology`.
{func}`chemperium.optimize` defaults to a 2D MPNN. For SMILES-only data, switch 3D off as in the examples above.
```

```{important}
Training saves the model weights only with `store_models=True` (`--store_models`). Without it, the model cannot be
loaded for prediction afterwards.
```

The keys of `input_args` are the attribute names of the configuration object, which differ from the command-line
flags in a few places. See {ref}`option-names`.

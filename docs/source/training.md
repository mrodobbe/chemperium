# Training

## Saving the model

Set `store_models=True` (`--store_models`) to write the weights (`model_<i>.safetensors`) next to
`model_config.json` and the scaler. Without it, training writes only predictions and logs, and
{class}`~chemperium.Predictor` cannot load the result.

## Model types

| Model | Python (`input_args`) | Command line |
|---|---|---|
| 3D MPNN | default of {func}`~chemperium.train`: `include_3d=True`, `rdf=True`, `mfd=True` | `--3d` |
| 2D MPNN | `include_3d=False`, `simple_features=True`, `rdf=False`, `mfd=False` | `--2d` |
| Fingerprint FFN | `fingerprint="morgan"` (or `"maccs"`, `"rdf"`, `"hdad"`). Morgan and MACCS need no geometry: also set `include_3d=False` | `--fingerprint morgan --2d` |

### GauL-HDAD

`fingerprint="hdad"` describes a molecule by its interatomic distances, bond angles and dihedral angles, each
expressed as membership of Gaussian mixtures fitted on the training set.

- **Geometry:** it is read from an `xyz`, `molblock` or `mol2block` column (`include_3d=True`, `--3d`), or generated
  from the SMILES with a force field (`ff_3d=True`, `--ff`).
- **Channels:** `distances`, `angles` and `dihedrals` select what is used. On the command line all three are used
  unless at least one of `--distances`, `--angles` and `--dihedrals` is given.
- **Mixtures:** they are written to `gmm_dictionary.json` in `save_dir` and belong to the model. Prediction reads
  them from there and fails if the file is missing. `gmm_file` (`--gmm_file`) trains with existing mixtures instead
  of fitting new ones.
- **Prediction:** {class}`~chemperium.Predictor` needs `xyz` for a model trained on supplied geometries. A model
  trained with `ff_3d` generates the geometry in the same way when `xyz` is left out.
- **Plots:** `plot_hist` and `plot_gmm` write figures to `save_dir/hist` and `save_dir/gmm`. They are off by default
  and need matplotlib (`pip install 'chemperium[plot]'`).

## Task types

`task_type` is `regression`, `binary`, `multiclass` or `multilabel`. The default is `regression` in
{func}`~chemperium.train` and `binary` on the command line (`--task_type`), so set it explicitly. Binary models end in
a sigmoid. Regression, multiclass and multilabel models have a linear output, and for classification the loss applies
the softmax or sigmoid. Multiclass needs `num_classes`.

## Ensembles

`outer_folds=N` (`--ensemble --folds N`) trains N models, each on a different train/validation split. Predictions
are the ensemble mean, and the uncertainty is the standard deviation across members. A binary ensemble with one
property also writes out-of-fold predictions (`oof_predictions.csv`) and `oof_threshold.json`, which holds the
threshold that maximises MCC on those predictions. `chemperium-oof` recomputes both files for ensembles trained
with older versions, and can use another metric.

## Transfer learning and fine-tuning

- **Transfer learning:** train on a large dataset, then retrain on a small one. Use `transfer_file` and
  `transfer_property` in Python, or `--transfer --transfer_data FILE` on the command line.
- **Fine-tuning from pretrained weights:** `--init_dir DIR` starts each MPNN from a pretrained chemperium model
  or a distilled student. All weights except the output layer are copied. With an ensemble, member *i* starts from
  `model_{i mod n}`. `--init_freeze mpnn` keeps message passing and readout frozen.

## Hyperparameter optimisation

{func}`chemperium.optimize` (`chemperium-hpo --hpo`) runs an Optuna search with *k*-fold cross-validation and
prints the training command for the best trial.

| Setting | Default |
|---|---|
| `n_trials` | 100 |
| `n_folds` | 5 |
| `optimize_metric` | chosen from the task type |
| `max_epochs`, `patience` | 700, 75 |
| `seed` | 210995 |

```python
study = cp.optimize("molecules.csv", "active", "./hpo/", task_type="binary",
                    input_args={"n_trials": 50, "optimize_metric": "auc_roc"})
```

(option-names)=
## Option names

`input_args` keys are attributes of the configuration object. Most match the command-line flag, but these do not:

| Command line | Python key |
|---|---|
| `--data` | `input_file` |
| `--transfer_data` | `transfer_file` |
| `--test_data` | `test_file` |
| `--epochs` | `max_epochs` |
| `--batch` | `batch_size` |
| `--folds` | `outer_folds` |
| `--clip` | `clipvalue` |
| `--decay` | `decay_rate` |
| `--ff` | `ff_3d` |
| `--simple` | `simple_features` |
| `--topology` | `include_3d=False` |
| `--no_scaler` | `scaler=False` |
| `--no_bias` | `bias=False` |

An unknown key is stored without an error and has no effect, so check the spelling.

## Python defaults

The defaults that {func}`~chemperium.train` and {func}`~chemperium.test` start from. The command-line defaults are
listed in {doc}`cli` and are not all the same.

```{config-defaults} chemperium.data.load_test_data:TestInputArguments
:exclude: dir gmm_file
```

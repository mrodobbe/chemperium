# Hyperparameter optimisation

The size of the network, the learning rate and the amount of regularisation influence how good a model becomes.
Hyperparameter optimisation tries many combinations, measures each one by cross-validation, and reports the
best. chemperium uses [Optuna](https://optuna.org) for the search.

## Run a search

::::{tab-set}
:::{tab-item} Command line
```bash
chemperium-hpo --hpo --data esol.csv --property logS --save_dir ./esol_hpo --2d --task_type regression --n_trials 50
```

The `--hpo` flag is required.
:::
:::{tab-item} Python
```python
import chemperium as cp

study = cp.optimize("esol.csv", "logS", "./esol_hpo/", task_type="regression",
                    input_args={"n_trials": 50})
print(study.best_params)
```

{func}`chemperium.optimize` searches a 2D MPNN unless `input_args` says otherwise, and its `task_type` argument
defaults to `binary`.
:::
::::

A search trains `n_trials` × `n_folds` models, so it takes much longer than one training. To keep it short,
limit the epochs per model (`--epochs 100 --patience 15`), and start with 20 to 30 trials.

## How it works

1. **Folds.** The data is split into `n_folds` parts (default 5). For classification, each part gets the same
   share of every class. The same split is used for all trials.
2. **Trial.** A set of hyperparameters is chosen. A model is trained `n_folds` times, each time validated on a
   different part, and the metric is averaged.
3. **Choosing the next trial.** The first `n_startup_trials` (default 10) are random. After that, Optuna's TPE
   sampler proposes values that are likely to do well, based on the trials so far.
4. **Pruning.** A trial whose first folds are clearly worse than the median of earlier trials is stopped early.

All of the data takes part in the cross-validation; no test set is set aside. Keep a separate file for a final
check if you need one.

## What is searched

| Hyperparameter | Values | Models |
|---|---|---|
| `num_layers` | 2 to 7 | all |
| `hidden_size` | 16, 32, 64, 128, 256, 512, 768, 1024 | all |
| `hidden_activation` | LeakyReLU, ReLU, ELU, swish, and GELU (MPNN) or SELU (fingerprint) | all |
| `dropout` | 0 to 0.4 in steps of 0.05 | all |
| `l2` | 1e-8 to 1e-3, logarithmic | all |
| `init_lr` | 1e-5 to 5e-3, logarithmic | all |
| `decay` | 0.90 to 0.99 | all |
| `batch_size` | 2, 4, 8, 16, 32, 64, 128, 256 | all |
| `depth` | 3 to 8 | MPNN |
| `hidden_message` | 16 to 1024 (as `hidden_size`) | MPNN |
| `representation_size` | 16, 32, 64, 128, 256, 384, 512 | MPNN |
| `message_activation` | ReLU, LeakyReLU, ELU | MPNN |
| `monotonic_weight` | 0.01 to 10, logarithmic | with `--monotonic` |

Batch normalisation is not searched and stays off. The model type itself (2D or 3D, which fingerprint) is not
searched either: it is what you pass, as in training.

## The metric

| Task type | Default metric | Other choices for `--optimize_metric` |
|---|---|---|
| `regression` | `rmse` | `mae`, `r2` |
| `binary` | `auc_roc` | `accuracy`, `f1`, `mcc`, `precision`, `recall`, `sensitivity`, `specificity`; with `_opt` added (for example `mcc_opt`), the metric at the best threshold instead of 0.5 |
| `multiclass` | `accuracy` | `f1_macro`, `f1_weighted`, `precision_macro`, `recall_macro`, `auc_roc` |
| `multilabel` | `f1_macro` | `f1_micro`, `f1_weighted`, `precision_micro`, `precision_macro`, `recall_micro`, `recall_macro`, `exact_match`, `auc_roc_macro` |

```bash
chemperium-hpo --hpo --data bbbp.csv --property p_np --save_dir ./bbbp_hpo --2d --task_type binary --optimize_metric mcc
```

For regression, the errors are computed on the scaled targets (0 to 1), so the reported RMSE is not in the units
of your property. It is still the right number for comparing trials.

## The results

| File in `save_dir` | Content |
|---|---|
| `chemperium_hpo_best_params.json` | the best hyperparameters, the model type and the cross-validation metrics. For binary tasks also a decision threshold |
| `chemperium_hpo_all_trials.csv` | every trial with its hyperparameters and score |
| `chemperium_hpo_param_importance.json` | which hyperparameters mattered most (10 or more completed trials) |
| `calibrator.json` | binary tasks: a calibration of the predicted probabilities |
| `hpo_chemperium_hpo_<date>_<time>.log` | the log |

`chemperium_hpo` is the study name; change it with `--study_name`.

## Train with the best hyperparameters

Point training to the search folder with `--hpo_dir`. The hyperparameters in the table above are taken from
it. The model type and the task type are not: repeat those flags.

::::{tab-set}
:::{tab-item} Command line
```bash
chemperium-train --data esol.csv --property logS --save_dir ./esol_tuned --2d --task_type regression --store_models --hpo_dir ./esol_hpo --ensemble --folds 5
```
:::
:::{tab-item} Python
```python
two_d = {"include_3d": False, "simple_features": True, "rdf": False, "mfd": False}
cp.train("esol.csv", "logS", "./esol_tuned/",
         {**two_d, "store_models": True, "hpo_dir": "./esol_hpo/", "outer_folds": 5})
```
:::
::::

At the end of a search, the complete `chemperium-train` command with the best values written out is printed as
well. Keep one search per folder: if a folder holds the results of several studies, it is not defined which one
`--hpo_dir` reads.

## Other models

The search works for every model type. Pass the same flags as for training:

```bash
# 3D MPNN with generated geometries
chemperium-hpo --hpo --data esol.csv --property logS --save_dir ./hpo_3d --3d --ff --task_type regression

# Morgan fingerprint model
chemperium-hpo --hpo --data esol.csv --property logS --save_dir ./hpo_morgan --fingerprint morgan --2d --task_type regression

# Feed-forward network on the representation of a saved model, see the transfer learning page
chemperium-hpo --hpo --data freesolv.csv --property dGhyd --save_dir ./hpo_emb --embedding --embedding_dir ./lipo_model --2d --task_type regression
```

In Python, add the model settings to `input_args`, for example `{"fingerprint": "morgan"}`.

## Long searches

- **Continue later.** With `--resume_study`, the study is stored in `<save_dir>/<study_name>.db`. Running the
  same command again continues the study instead of starting a new one.
- **Parallel trials.** `--n_jobs 4` runs four trials at the same time. On one GPU this rarely helps.
- **Reproducibility.** `--seed` fixes the folds and the sampler.

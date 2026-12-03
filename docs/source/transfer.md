# Transfer learning, fine-tuning and learned representations

A small dataset is often not enough to train an MPNN from scratch. A model that was trained on a larger dataset
has already learned to recognise chemical structure, and that knowledge can be reused. chemperium has three
ways to do this.

| Method | What is reused | What is trained on the small dataset | Use it when |
|---|---|---|---|
| Fine-tuning (`--init_dir`) | all weights of a saved model, except the output layer | everything, or only the feed-forward layers | you have a saved model. The most flexible option |
| Transfer learning (`--transfer`) | a model trained in the same command | the feed-forward layers | you have both datasets and want one command |
| Learned representations (`--embedding`) | the molecular vector of a saved model, as a fixed input | a new, small feed-forward network | the small dataset is very small, or you want to compare layers |

The examples use two public datasets: lipophilicity (4,200 molecules, logD) as the large one and FreeSolv (642
molecules, hydration free energy) as the small one.

```python
import pandas as pd

base = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/"
pd.read_csv(base + "Lipophilicity.csv").rename(columns={"exp": "logD"})[["smiles", "logD"]].to_csv("lipo.csv", index=False)
pd.read_csv(base + "SAMPL.csv").rename(columns={"expt": "dGhyd"})[["smiles", "dGhyd"]].to_csv("freesolv.csv", index=False)
```

All three methods start from a trained model of the large dataset:

```bash
chemperium-train --data lipo.csv --property logD --save_dir ./lipo_model --2d --task_type regression --store_models
```

## Fine-tuning from a saved model

`--init_dir` builds a network with the architecture of the saved model, copies its weights, and gives it a new
output layer for the new property. Training then continues on the new data.

```bash
chemperium-train --data freesolv.csv --property dGhyd --save_dir ./freesolv_finetuned --2d --task_type regression --store_models --init_dir ./lipo_model
```

- **The architecture comes from the saved model.** `--depth`, `--hidden_size` and the other size options are
  ignored. Use the same model type (`--2d` or `--3d`) as the saved model, so that the atom and bond features
  match.
- **The task may differ.** The output layer is new, so a regression model can be the start of a classification
  model with a different number of properties.
- **What is trained.** By default all weights. `--init_freeze mpnn` keeps message passing and readout fixed and
  trains only the feed-forward layers, which is safer for very small datasets.
- **Early stopping** uses `--transfer_patience` (default 30) instead of `--patience`.
- **Ensembles.** With `--ensemble --folds N`, member *i* starts from member *i* of the saved model. If the saved
  model has fewer members, they are reused in turn.

```bash
chemperium-train --data freesolv.csv --property dGhyd --save_dir ./freesolv_frozen --2d --task_type regression --store_models --init_dir ./lipo_model --init_freeze mpnn
```

`--init_dir` is a command-line option and works for MPNN models. A lower learning rate than for training from
scratch (for example `--init_lr 1e-5`) changes the copied weights more gently.

## Transfer learning in one command

`--transfer` trains on the large dataset and continues on the small one in a single run.

::::{tab-set}
:::{tab-item} Command line
```bash
chemperium-train --data lipo.csv --property logD --save_dir ./freesolv_transfer --2d --task_type regression --store_models --transfer --transfer_data freesolv.csv --transfer_property dGhyd
```
:::
:::{tab-item} Python
```python
import chemperium as cp

two_d = {"include_3d": False, "simple_features": True, "rdf": False, "mfd": False}
cp.train("lipo.csv", "logD", "./freesolv_transfer/",
         {**two_d, "store_models": True, "transfer_file": "freesolv.csv", "transfer_property": ["dGhyd"]})
```
:::
::::

What happens:

1. A model is trained on `--data` and `--property`, as in normal training.
2. Message passing and readout are frozen. For a fingerprint model, everything except the output layer is frozen.
3. Training continues on `--transfer_data` and `--transfer_property`, with `--transfer_patience`.

Points to know:

- **The same number of properties.** The output layer is kept, so both steps must predict the same number of
  properties, and the same task type.
- **One folder.** Both steps write to `--save_dir`. The files of the second step replace those of the first, so
  the folder ends up holding the model for the small dataset.
- **Python only:** `"locked_transfer": False` trains all weights in the second step.

To keep the large model, or to change the task, use fine-tuning with `--init_dir` instead.

## Learned representations as input

A trained MPNN turns every molecule into a vector. `--embedding` computes that vector with a saved model and
trains a new feed-forward network on it. The saved model is not changed.

This takes two commands, because the size of the new network is chosen by a hyperparameter search first:

```bash
# 1. Search for the feed-forward network (fast: the vectors are computed once)
chemperium-hpo --hpo --data freesolv.csv --property dGhyd --save_dir ./freesolv_emb_hpo --embedding --embedding_dir ./lipo_model --2d --task_type regression --n_trials 30

# 2. Train with the best settings
chemperium-train --data freesolv.csv --property dGhyd --save_dir ./freesolv_emb --embedding --embedding_dir ./lipo_model --hpo_dir ./freesolv_emb_hpo --task_type regression --store_models
```

- `--embedding_layer` chooses the vector: `readout` (the molecular vector, the default), `penultimate` (the last
  hidden layer of the saved model) or `all` (all layers joined).
- `--hpo_dir` is required. The task type and the network size are read from it.
- The search needs `--2d`, so that it does not look for a geometry column in the data file.
- If the saved model is an ensemble, its first member computes the vectors.
- Add `--ensemble --folds N` to train an ensemble of feed-forward networks.

Prediction works as for any model. The new model remembers where the saved MPNN is, so keep that folder in
place:

```bash
chemperium-predict --model_dir ./freesolv_emb --smiles CCO c1ccccc1
```

To use the vectors in your own software instead, for example with scikit-learn, extract them as described in
{doc}`prediction`.

## Which one?

Try fine-tuning with all weights first. If the small dataset has fewer than about a hundred molecules, or
fine-tuning overfits (the validation loss rises after a few epochs), freeze the MPNN with `--init_freeze mpnn` or
use learned representations. Always compare with a model trained from scratch on the small dataset: reuse helps
most when the two properties are related.

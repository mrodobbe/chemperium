# Text embeddings: distillation and fusion

chemperium can use a text description of each molecule next to its graph. This is an advanced feature; the
models on the other pages do not need it.

The descriptions are a column of the input CSV (`--description_column`, default `llm_description`). chemperium
does not write them. Turning text into vectors needs the `llm` extra: `pip install "chemperium[llm]"`.

- **Distillation** trains an MPNN to predict the text embedding of a molecule from its graph, so that no
  description is needed at prediction time.
- **Fusion** trains a model on the learned representation of a pretrained MPNN together with a text embedding,
  joined by concatenation or by cross-attention.

## Distillation

```bash
# Distil the text embeddings into a 2D MPNN ensemble
chemperium-distill --distill --data train.csv --property logP --save_dir ./distill \
    --text_encoder_model all-MiniLM-L6-v2 --description_column llm_description \
    --2d --ensemble --folds 10
```

The loss is the mean squared error between the predicted and the true embedding, plus `--cosine_weight`
(default 0.1) times one minus their cosine similarity. `chemperium-distill-hpo --hpo` searches the architecture of
the distilled MPNN, and `--distill_hpo_dir` passes the result to `chemperium-distill`.

```python
import chemperium as cp

embeddings = cp.DistilledPredictor("./distill").predict(["CCO", "c1ccccc1"])   # one row per molecule
```

A distilled model can be the starting point of a property model: pass its folder to `--init_dir`
({doc}`transfer`).

## Fusion

Fusion is a mode of `chemperium-train` (`--fusion`, with `--fusion_type concat` or `cross_attention`). It takes
the pretrained MPNN from `--embedding_dir` and its hyperparameters from a hyperparameter search in `--hpo_dir`.
The text embeddings come from a distilled model (`--distill_model_dir`), from a file (`--text_embedding_file`),
or are encoded from the description column.

{class}`chemperium.Predictor` loads distilled and fusion models like any other model.

# Command line

| Command | Does |
|---|---|
| `chemperium-train` | train a model or ensemble |
| `chemperium-test` | predict an external test set with a trained model |
| `chemperium-hpo` | hyperparameter optimisation (add `--hpo`) |
| `chemperium-predict` | predict with any saved model |
| `chemperium-representation` | extract learned representations |
| `chemperium-oof` | recompute out-of-fold predictions and thresholds of an ensemble |
| `chemperium-distill`, `chemperium-distill-hpo` | train, or optimise, an MPNN that predicts text embeddings from SMILES |

The help texts below are generated from the installed version.

## Training, testing, optimisation, distillation

`chemperium-train`, `chemperium-test`, `chemperium-hpo`, `chemperium-distill` and `chemperium-distill-hpo` share
one set of options.

```{cli-help} chemperium.inp:ArgParser
:prog: chemperium-train
:parser: parser
```

## chemperium-predict

```{cli-help} chemperium.cli:predict_cli
:prog: chemperium-predict
```

## chemperium-representation

```{cli-help} chemperium.cli:representation_cli
:prog: chemperium-representation
```

## chemperium-oof

```{cli-help} chemperium.cli:oof_cli
:prog: chemperium-oof
```

# Concepts

This page explains the ideas behind chemperium for readers who have not used molecular property prediction
software before. If you know what a message-passing neural network and a validation set are, go straight to
{doc}`quickstart`.

## What the software does

You have a table of molecules for which a property was measured or calculated: a solubility, a boiling point, or
a yes/no label such as "toxic". chemperium fits a **model** to that table. The model can then estimate the
property of molecules that are not in the table.

There are three steps, and every workflow in this documentation is built from them:

1. **Train**: fit a model to your data and save it in a folder.
2. **Predict**: load the folder and ask for the property of new molecules.
3. **Check**: compare predictions with known values that the model has not seen.

## How a molecule is written down

A molecule is given as a **SMILES** string, a line of text that lists the atoms and bonds: `CCO` is ethanol,
`c1ccccc1` is benzene. Most chemical databases and drawing programs export SMILES. chemperium reads them with
[RDKit](https://www.rdkit.org).

A SMILES string describes which atoms are bonded, not where they are in space. Some properties depend on the
three-dimensional shape of the molecule. For those you can add a **geometry**: the x, y, z coordinates of every
atom, for example from a quantum-chemical calculation. chemperium can also generate an approximate geometry from
the SMILES with a force field.

## 2D and 3D models

| | 2D model (`--2d`) | 3D model (`--3d`) |
|---|---|---|
| Input | SMILES only | SMILES and a geometry |
| What the model sees | atoms and bonds | atoms, bonds and interatomic distances |
| Use it when | you only have SMILES, or the property depends mainly on the bonding pattern | you have reliable geometries and the property depends on shape or conformation |

If you are unsure, start with a 2D model. It needs the least input and is the fastest to train.

## Two ways to turn a molecule into numbers

A neural network works on numbers, so the molecule has to be converted first. chemperium offers two routes.

**Learned representation (MPNN).** A *message-passing neural network* treats the molecule as a graph: atoms are
nodes and bonds are edges. Each bond starts with a description of itself and of the atom it leaves from. In every
round, a bond collects the information of the bonds that lead into it, so that after a few rounds each bond
"knows" its wider surroundings. chemperium uses the directed variant (D-MPNN), in which information travels along
bonds in a given direction. At the end, the information is combined into one vector for the whole molecule, and a
small feed-forward network turns that vector into the prediction. The network learns by itself which structural
patterns matter for your property.

**Fixed representation (fingerprint).** A *fingerprint* is a vector computed by a fixed recipe, for example one
that records which substructures occur in the molecule. A feed-forward network then learns the property from that
vector. Fingerprint models train in seconds and are a good baseline. chemperium has Morgan (ECFP) and MACCS
fingerprints, which need only SMILES, and two geometry-based ones: a radial distribution function and GauL-HDAD.

{doc}`models` describes all model types and when to choose which.

## Kinds of property

The **task type** tells chemperium what kind of value to predict:

| Task type | The property is | Example |
|---|---|---|
| `regression` | a number | solubility, boiling point |
| `binary` | yes or no (1 or 0) | toxic or not |
| `multiclass` | one of several classes (0, 1, 2, ...) | low, medium or high |
| `multilabel` | several yes/no labels per molecule | active in assay A, in assay B, ... |

One model can predict several properties at once: give several columns.

## Training, validation and test sets

A model that has memorised its training data looks perfect on those data and can still be wrong on new
molecules. To measure how good the model really is, chemperium splits your table in three parts:

- the **training set** (80% by default) is used to fit the model;
- the **validation set** (10%) is used during training to decide when to stop;
- the **test set** (10%) is not used at all during training. The error on this set is the estimate of how well the
  model will do on new molecules.

Training goes through the training set many times; one pass is an **epoch**. After each epoch the error on the
validation set is computed. When it has not improved for a number of epochs (the **patience**), training stops and
the model from the best epoch is kept. This is called *early stopping*.

## Ensembles and uncertainty

Instead of one model you can train several, each on a different part of the data. This is an **ensemble**. The
prediction is the average of the members, and their spread (the standard deviation) is reported as the
**uncertainty**. A large spread means the members disagree, which often happens for molecules unlike those in the
training data. An ensemble is usually more accurate than a single model and takes proportionally longer to train.

## Hyperparameters

Settings that you choose before training, such as the size of the network or the learning rate, are called
**hyperparameters**. The defaults are a reasonable start. *Hyperparameter optimisation* tries many combinations
automatically and reports the best one; see {doc}`hpo`.

## Reusing a model for another property

A model trained on a large dataset has learned general chemistry that can help with a small dataset for another
property. chemperium supports this in three ways, described in {doc}`transfer`:

- **transfer learning** and **fine-tuning**: continue training a trained model on the new data;
- **learned representations**: use the vector that a trained model computes for each molecule as the input of a
  new, small model.

## Where to go next

- {doc}`installation`, then {doc}`quickstart` for a complete example from data to prediction.
- {doc}`data` for the format of the input table.
- {doc}`options` for every setting, and {doc}`losses` for what is minimised during training.

# Loss functions

Training adjusts the weights of the network so that a number, the **loss**, becomes as small as possible. The
loss measures how far the predictions are from the known values. chemperium chooses it from the task type
(`task_type`, `--task_type`). You do not select a loss function yourself; the options on this page change how it
is weighted and what is added to it.

| Task type | Network output | Loss |
|---|---|---|
| `regression` | one number per property | mean squared error |
| `binary` | a probability (sigmoid) | class-weighted binary cross-entropy |
| `multiclass` | one score per class | softmax cross-entropy |
| `multilabel` | one score per label | binary cross-entropy per label, class-weighted |

In the formulas, $N$ is the number of molecules in a batch, $y$ a known value and $\hat{y}$ a prediction.

## Regression: mean squared error

$$
L = \frac{1}{N\,P} \sum_{i=1}^{N} \sum_{p=1}^{P} \left(\hat{y}_{ip} - y_{ip}\right)^2
$$

$P$ is the number of properties. The targets are scaled before training (see below), so the loss values in the
log are in scaled units, not in the units of your property. The metrics at the end of training (MAE, RMSE, R²)
are in the original units.

**Target scaling.** With the default `scaler=True`, each property column is scaled linearly to the range 0 to 1
(its minimum becomes 0, its maximum 1). This makes properties with different units comparable in a multi-property
model, and it keeps the loss in a range that suits the default learning rate. Predictions are converted back
automatically. `--no_scaler` (`scaler=False`) switches the scaling off. The minimum and maximum are taken from all
rows of the input file, including the validation and test rows.

**Missing values.** If some molecules lack a value for some properties, leave the cell empty and add `--masked`
(`masked=True`). The loss is then the mean over the values that are present:

$$
L = \frac{1}{|M|} \sum_{(i,p) \in M} \left(\hat{y}_{ip} - y_{ip}\right)^2
$$

where $M$ is the set of (molecule, property) pairs with a known value. Without `--masked`, a batch that contains
an empty cell gives an undefined loss and is skipped.

## Binary classification: class-weighted cross-entropy

The network ends in a sigmoid, so $\hat{y}$ is the predicted probability of class 1. The loss is

$$
L = -\frac{1}{N} \sum_{i=1}^{N} w_i \left[\, y_i \log \hat{y}_i + (1 - y_i) \log (1 - \hat{y}_i) \,\right],
\qquad
w_i = \begin{cases} w_{+} & \text{if } y_i = 1 \\ 1 & \text{if } y_i = 0 \end{cases}
$$

with

$$
w_{+} = \frac{\text{number of negatives in the training set}}{\text{number of positives in the training set}} .
$$

The weight compensates for class imbalance. With 900 negatives and 100 positives, $w_{+} = 9$: an error on a
positive counts nine times as much, so that both classes contribute equally to the loss. If the classes are
balanced, $w_{+} = 1$ and the loss is the ordinary cross-entropy. The weight is always applied and is computed
separately for each ensemble member from its own training set.

Molecules with a missing label (empty cell) are left out of the loss and of the weight.

The predicted probability is turned into a class with a threshold of 0.5 for the metrics that are printed. An
ensemble also stores the threshold that maximises the Matthews correlation coefficient on its out-of-fold
predictions (`oof_threshold.json`, see {doc}`training`).

## Multiclass classification: softmax cross-entropy

The network gives one score $z_{ic}$ per class $c$. The scores are turned into probabilities with the softmax,
and the loss is the negative log-probability of the correct class:

$$
L = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{\exp(z_{i,y_i})}{\sum_{c=1}^{C} \exp(z_{ic})}
$$

The classes are not weighted. The label column must hold the integers 0, 1, ..., $C-1$. Give the number of
classes with `--num_classes` (`num_classes`); without it, the number of distinct labels in the data is used.
Multiclass labels are never scaled.

## Multilabel classification: cross-entropy per label

Each molecule has $K$ yes/no labels, one per property column. The network gives one score $z_{ik}$ per label,
and the sigmoid $\sigma$ turns it into a probability. The loss is the binary cross-entropy averaged over all
labels:

$$
L = -\frac{1}{|M|} \sum_{(i,k) \in M}
\left[\, w_k \, y_{ik} \log \sigma(z_{ik}) + (1 - y_{ik}) \log\left(1 - \sigma(z_{ik})\right) \right]
$$

- $M$ is the set of labels that are present. Empty cells are left out, so datasets in which not every molecule
  was measured in every assay can be used as they are.
- $w_k$ is the weight of the positives of label $k$: the number of negatives divided by the number of positives of
  that label in the training set, limited to the range 1 to 50. `--no_class_weight` (`no_class_weight=True`) sets
  all $w_k$ to 1.

For the printed metrics, a label is predicted as 1 when its probability is at least 0.5.

## Terms added to the loss

### L2 regularisation (`l2`, `--l2`)

$$
L_{\text{total}} = L + \lambda \sum_{j} \theta_j^2
$$

$\theta_j$ are all weights and biases of the network and $\lambda$ is the value of `l2`. The term penalises large
weights, which reduces overfitting. The default is 0 (off). Because the sum runs over all parameters without
averaging, useful values are small: $10^{-8}$ to $10^{-5}$ for an MPNN with the default size. The term is added
during training only, not to the validation loss.

### Monotonic penalty (`monotonic`, `--monotonic`)

For a multi-property model whose outputs must not decrease from one column to the next, for example the same
quantity at increasing temperatures:

$$
L_{\text{total}} = L + \mu \cdot \frac{1}{N\,(P-1)} \sum_{i=1}^{N} \sum_{p=1}^{P-1}
\max\left(0,\; \hat{y}_{i,p} - \hat{y}_{i,p+1}\right)
$$

Each pair of neighbouring columns in which the first prediction exceeds the second adds to the loss. $\mu$ is
`monotonic_weight` (`--monotonic_weight`, default 1). The order is the order of the names in `--property`. With
`--masked`, only pairs for which both values are known are counted.

## What is minimised, and when training stops

- **Optimiser.** Adam with learning rate `init_lr`. Every `decay_steps` batches the learning rate is multiplied
  by `decay_rate` (`--decay`). With the defaults (10,000 batches, 0.95) the learning rate of a small dataset stays
  constant: 1,000 molecules with batch size 128 give 8 batches per epoch.
- **Gradient clipping.** Before each update, every component of the gradient is limited to the range
  −`clipvalue` to +`clipvalue` (`--clip`, default 0.1). This prevents single batches from causing very large
  updates.
- **Early stopping.** After each epoch the loss on the validation set is computed, without the L2 term. Training
  stops when it has not improved by more than $10^{-5}$ for `patience` epochs, or after `max_epochs` (`--epochs`).
  The weights of the best epoch are restored.
- **Divergence.** A batch whose loss is not a finite number is skipped. If that happens for more than half of
  the batches of an epoch, training stops and the best weights are restored.

## Dropout and batch normalisation

These are not loss terms, but they act during training in a similar way, against overfitting.

- **Dropout** (`dropout`, `--dropout`, default 0): during training, each output of a hidden layer is set to zero
  with this probability. Typical values are 0.1 to 0.3. In an MPNN, dropout acts in the feed-forward layers after
  the readout, not in the message passing. It is switched off automatically at prediction time.
- **Batch normalisation** (`batch_normalization`, `--batch_normalization`, default off): rescales the output of
  each hidden feed-forward layer over the batch. It needs batches of more than a few molecules.

## Distillation

{func}`chemperium.distill` trains an MPNN to reproduce text embeddings. Its loss is the mean squared error
between predicted and target embedding plus `cosine_weight` (default 0.1) times one minus their cosine
similarity. See {doc}`text`.

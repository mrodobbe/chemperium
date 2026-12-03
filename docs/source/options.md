# Options

Every setting of training, with its name in Python and on the command line, its default and what it does.

In Python, settings are the keys of the `input_args` dictionary of {func}`chemperium.train` and
{func}`chemperium.optimize`. On the command line they are flags of `chemperium-train` and `chemperium-hpo`.

```{important}
The defaults differ between Python and the command line, for historical reasons. Both columns are given below.
The two settings that matter most:

- **Model type.** `chemperium.train` builds a 3D model unless you switch that off. `chemperium-train` requires
  `--2d` or `--3d`.
- **Task type.** `chemperium.train` defaults to `regression`, the command line to `binary`. Set it explicitly.

An unknown key in `input_args` is stored without an error and has no effect, so check the spelling.
```

## Choosing the model

On the command line, start every training command with one of the two presets:

| Preset | Sets | Model |
|---|---|---|
| `--2d` | `include_3d=False`, `simple_features=True`, `mean_readout=True` | D-MPNN on the molecular graph from SMILES |
| `--3d` | `include_3d=True`, `rdf=True`, `mfd=True`, `mean_readout=True` | D-MPNN with 3D geometry |

In Python, the same two models are:

```python
two_d   = {"include_3d": False, "simple_features": True, "rdf": False, "mfd": False}
three_d = {"include_3d": True, "simple_features": False, "rdf": True, "mfd": True}   # the default
```

The settings behind the presets, for fine-grained control:

| Python | Command line | What it does |
|---|---|---|
| `include_3d` | `--topology` switches it off | Use the 3D geometry. Messages between bonds are then weighted by the inverse squared distance between the atoms. Needs a geometry column or `ff_3d`. |
| `simple_features` | `--simple` | Atom features from the graph: element, number of neighbours, hybridisation, aromaticity, chirality (53 numbers). |
| `rdf` | `--rdf` | Atom features from the geometry: a radial distribution function around each atom (100 numbers). If `simple_features` is also on, the simple features are used and the RDF is dropped. |
| `mfd` | `--mfd` | Add 13 whole-molecule descriptors (molar mass, largest interatomic distance, atom counts) after the readout. Needs a geometry. |
| `mean_readout` | `--mean_readout` | Average over atoms and over incoming messages instead of summing. Makes the molecular vector independent of molecule size. |
| `ff_3d` | `--ff` | Generate the geometry from the SMILES: RDKit embedding followed by an MMFF94 optimisation, one conformer. |
| `cutoff` | `--cutoff` | In Å. Without it, the edges of the 3D graph are the chemical bonds. With it, every pair of atoms closer than the cutoff is an edge, and the distance becomes an edge feature. Default: none on the command line, 2.1 in Python. |
| `max_bond_pairs` | `--max_bond_pairs` | With a cutoff: molecules with more directed atom pairs than this are skipped. Default 250. |
| `fingerprint` | `--fingerprint` | Use a fixed fingerprint and a feed-forward network instead of an MPNN: `morgan`, `maccs`, `rdf`, `hdad`, `precomputed`. See {doc}`models`. |

## Task

| Python | Command line | Default (Python / command line) | What it does |
|---|---|---|---|
| `task_type` | `--task_type` | `regression` / `binary` | `regression`, `binary`, `multiclass` or `multilabel`. Decides the output layer and the loss ({doc}`losses`). |
| `num_classes` | `--num_classes` | number of distinct labels | Number of classes of a multiclass task. |
| `masked` | `--masked` | off | Regression: allow empty cells in the property columns. Classification handles empty cells without it. |
| `no_class_weight` | `--no_class_weight` | off | Multilabel: do not weight the positives of rare labels. |
| `monotonic`, `monotonic_weight` | `--monotonic`, `--monotonic_weight` | off, 1.0 | Penalise predictions that decrease from one property column to the next. |
| `scaler` | `--no_scaler` switches it off | on | Scale each target column to the range 0 to 1 during training. Multiclass targets are never scaled. |

## Network size

| Python | Command line | Default (Python / command line) | What it does |
|---|---|---|---|
| `depth` | `--depth` | 5 / 6 | Number of message-passing rounds. After *d* rounds, a bond has information from atoms up to *d* bonds away. |
| `hidden_message` | `--hidden_message` | 64 / 512 | Length of the vector that each bond carries during message passing. |
| `representation_size` | `--representation_size` | 256 / 256 | Length of the vector that describes the whole molecule after the readout. This is the learned representation. |
| `num_layers` | `--num_layers` | 5 / 5 | Number of feed-forward layers between the molecular vector (or fingerprint) and the output. |
| `hidden_size` | `--hidden_size` | 256 / 500 | Number of neurons in each of those layers. |
| `message_activation` | `--message_activation` | `swish` / `ReLU` | Activation function in message passing and readout. |
| `hidden_activation` | `--hidden_activation` | `ReLU` / `LeakyReLU` | Activation function in the feed-forward layers. |
| `bias` | `--no_bias` switches it off | on | Bias terms in the feed-forward network of a fingerprint model. MPNN layers always have a bias. |

Activation names: `ReLU`, `LeakyReLU`, `ELU`, `SELU`, `swish`, `tanh`, `sigmoid`, and for MPNNs also `GELU`.
Write them with these capitals; fingerprint models do not accept other spellings.

Larger networks can describe more complicated relations and need more data. With a few hundred molecules, try
smaller values (`hidden_message` 64 to 128, `hidden_size` 128 to 256) before larger ones.

In a fingerprint model, the last of the `num_layers` layers has no activation function, so `num_layers=1` gives
a linear model. Use 2 or more.

## Training

| Python | Command line | Default (Python / command line) | What it does |
|---|---|---|---|
| `max_epochs` | `--epochs` | 700 / 700 | Maximum number of passes through the training set. |
| `patience` | `--patience` | 50 / 75 | Stop when the validation loss has not improved for this many epochs. |
| `batch_size` | `--batch` | 64 / 128 | Number of molecules per weight update. Smaller batches give noisier, more frequent updates. |
| `init_lr` | `--init_lr` | 1e-3 / 1e-4 | Learning rate of the Adam optimiser: the size of each update. Too high and training diverges, too low and it is slow. |
| `decay_rate` | `--decay` | 0.95 / 0.95 | Factor by which the learning rate is multiplied every `decay_steps` batches. |
| `decay_steps` | `--decay_steps` | 10000 / 10000 | Number of batches between two learning-rate decays. Lower it for small datasets if you want the learning rate to fall during training. |
| `clipvalue` | `--clip` | 0.1 / 0.1 | Limit every gradient component to ±this value. |
| `dropout` | `--dropout` | 0 / 0 | Fraction of hidden outputs set to zero during training (feed-forward layers only). |
| `l2` | `--l2` | 0 / 0 | Weight of the L2 penalty on all parameters. |
| `batch_normalization` | `--batch_normalization` | off | Batch normalisation in the feed-forward layers. |
| `seed` | `--seed` | 210995 | Seed of the random split and of the weight initialisation. |

{doc}`losses` gives the formulas behind `l2`, `clipvalue`, `dropout` and the learning-rate decay.

## Data split and ensembles

| Python | Command line | Default | What it does |
|---|---|---|---|
| `ratio` | `--ratio 0.8 0.1 0.1` | (0.8, 0.1, 0.1) | Fractions for training, validation and test. The split is random. Set the last one to 0 to train without a test set. |
| `outer_folds` | `--ensemble --folds N` | 1 (single model) | Train an ensemble of N models. The training and validation data are cut into N parts, and each member uses a different part as its validation set. |
| `test_file` | `--test_data` | none | A second file with molecules to predict after training (an external test set). |
| `store_models` | `--store_models` | off | Save the weights. Without it only predictions are written and the model cannot be used afterwards. |
| `save_dir` | `--save_dir` | `Results` | Output folder. |
| `smiles_column` | `--smiles_column` | `isosmiles` | Name of the SMILES column. `smiles` and `SMILES` are also recognised. |

## Transfer learning and reuse

| Python | Command line | What it does |
|---|---|---|
| `transfer_file`, `transfer_property` | `--transfer --transfer_data FILE --transfer_property NAME` | Train on the main file, then continue on this second file. |
| `transfer_patience` | `--transfer_patience` | Patience of the second step and of fine-tuning. Default 20 in Python, 30 on the command line. |
| `locked_transfer` | always on | Keep message passing and readout fixed in the second step (Python only; default on). |
| not available | `--init_dir DIR` | Start from the weights of a saved MPNN. |
| not available | `--init_freeze none` or `mpnn` | With `--init_dir`: train all weights, or keep message passing and readout fixed. |
| not available | `--embedding --embedding_dir DIR --embedding_layer LAYER --hpo_dir DIR` | Train a feed-forward network on the representation of a saved MPNN. |
| `hpo_dir` | `--hpo_dir DIR` | Take the hyperparameters from the result of a hyperparameter optimisation. |

See {doc}`transfer`.

## GauL-HDAD

| Python | Command line | What it does |
|---|---|---|
| `distances`, `angles`, `dihedrals` | `--distances`, `--angles`, `--dihedrals` | Which geometry types to use. All three if none is given. |
| `gmm_file` | `--gmm_file` | Reuse Gaussian mixtures from an earlier model instead of fitting them. |
| `max_iter`, `tol` | `--max_iter`, `--tol` | Iterations (100) and tolerance (1e-4) of the mixture fit. |
| `radicals` | `--radicals` | Add the number of radical electrons to the fingerprint. On by default in Python, off on the command line. |
| `plot_hist`, `plot_gmm` | `--plot_hist`, `--plot_gmm` | Write histograms and fitted mixtures as figures (needs matplotlib). |

## Hyperparameter optimisation

| Python (`input_args` of `optimize`) | Command line | Default | What it does |
|---|---|---|---|
| `n_trials` | `--n_trials` | 100 | Number of hyperparameter combinations to try. |
| `n_folds` | `--n_folds` | 5 | Folds of the cross-validation of each trial. |
| `optimize_metric` | `--optimize_metric` | by task type | Metric to optimise. |
| `n_startup_trials` | `--n_startup_trials` | 10 | Random trials before the guided search starts. |
| `n_jobs` | `--n_jobs` | 1 | Trials run in parallel. |
| `study_name` | `--study_name` | `chemperium_hpo` | Prefix of the result files. |
| `resume_study` | `--resume_study` | off | Store the study in a database file and continue it in a later run. |

See {doc}`hpo`.

## Logging

`--wandb` (`wandb=True`) logs the loss curves to [Weights & Biases](https://wandb.ai), with `--wandb_project`,
`--wandb_entity`, `--wandb_run_name` and `--wandb_tags`. It needs `pip install "chemperium[wandb]"`.

## Flags without effect

These flags are accepted for compatibility with older scripts and do nothing: `--activation` (the output
activation follows from the task type), `--charge`, `--cdf`, `--transfer_batch`, `--locked_transfer`, `--save_dl`.

(option-names)=
## Name differences between Python and the command line

| Command line | Python key |
|---|---|
| `--data` | `input_file` (first argument of `train`) |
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

## All Python defaults

The defaults that {func}`~chemperium.train` and {func}`~chemperium.test` start from. The command-line defaults
are listed in {doc}`cli`.

```{config-defaults} chemperium.data.load_test_data:TestInputArguments
:exclude: dir gmm_file
```

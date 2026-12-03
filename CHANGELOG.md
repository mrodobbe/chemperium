# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.8] - 2026-12-03

### Added
- Documentation for new users: concepts, input data, model types, training, transfer learning, hyperparameter
  optimisation, options and loss functions, with examples in Python and on the command line.

### Changed
- **Morgan and MACCS fingerprints are the standard ones.** They are now computed on the molecule without explicit
  hydrogen atoms (`--fingerprint morgan`: ECFP4 with chirality, 1024 bits; `--fingerprint maccs`: the 167 MACCS
  keys). Before, the hydrogens that the data loader adds were part of the fingerprint. Fingerprint models trained
  with an earlier version must be retrained.
- **`--l2` now also regularises MPNN models.** The penalty `l2` x (sum of all squared parameters) is added to the
  training loss, as it already was for fingerprint models. For MPNNs the option was accepted but had no effect.
  Runs with `--l2 0` (the default) are unchanged.
- **Hyperparameter optimisation decays the learning rate as training does**: once every `--decay_steps` batches
  (MPNN and fingerprint models). It used to decay every epoch, so that a tuned `--decay` meant something else in
  the final training. Embedding models decay every epoch in both.
- `chemperium-train` stops with an explanation when an MPNN is trained without `--2d`, `--3d`, `--simple` or
  `--rdf`. Such a run used atom features of length zero.
- `--test_data` is enough for `chemperium-train` to predict an external test set; `--test` is no longer needed.
- Predictions of multilabel models (`Predictor`, `chemperium-predict`, `chemperium-test`) are probabilities; they
  were logits.

### Fixed
- `--clip` was ignored when training MPNN and fingerprint models: gradients were always clipped at 0.1.
- Missing labels (NaN) in binary and multilabel classification. The losses and the metrics now leave them out;
  before, a missing label made the loss NaN and the batch was skipped.
- Multiclass classification: the class labels were scaled to [0, 1] like regression targets, the evaluation
  flattened the class scores, and prediction with a saved model failed. Targets of a multiclass task are no longer
  scaled, and prediction returns the class and the class probabilities.
- Hyperparameter optimisation of a multiclass MPNN did not pass the task type to the training step.
- `chemperium-test` and `chemperium.test()` read the molecules before the model configuration, so that a 2D model
  needed `--2d` or `include_3d=False`. An unknown `optimize_metric` scored 0 in every trial; it is now an error.
- `Representation`: `layer="fc_0"` (and the other `fc_<i>` names) returned the readout vector. An unknown layer
  name is now an error.
- A `mol2block` that cannot be parsed falls back to the `molblock` column (it parsed the `mol2block` again).
- `chemperium.train()` with a `transfer_file` and no `transfer_property` uses the training property.
- Debug lines such as `407 False cpu` are no longer printed during training.

## [1.0.7] - 2026-12-02

### Changed
- Published on PyPI: `pip install chemperium` installs version 1.x. The README and the installation page use it.
- Links and images in the README are absolute URLs, so that they also work on PyPI.

## [1.0.6] - 2026-12-02

### Fixed
- `Predictor` / `load_models` returned **logits** instead of probabilities for binary **MPNN** models
  whose `model_config.json` was written by chemperium <= 1.0.5. `save_config_json` stored
  `input_args['activation']` (the CLI default `'linear'`) rather than the output activation the model was trained
  with (`get_output_activation_by_task` returns `'sigmoid'` for `task_type` `binary`), and `load_models` rebuilt the
  network from that value. Affects models trained with `--task_type binary` and no explicit `--activation`; models
  trained with `--activation sigmoid` on the command line were already loaded correctly.
  - `save_config_json` now records the activation the model object actually carries.
  - A model loaded from an older config whose activation is `'linear'` while `input_args['task_type']` is `'binary'`
    is rebuilt with a sigmoid.
- Scope, checked on real ensembles (2026-11-03): the FFN load path was **not** affected, including when
  `input_args['activation']` is `'linear'` while the saved architecture says `'sigmoid'`; `Predictor`'s embedding-FFN
  path builds its own network via `get_output_activation_by_task` and was never affected either. Regression models
  are unchanged (verified: identical predictions before and after). Training-time prediction CSVs were never
  affected, since they are written as probabilities.

- 3D molecules were not built from an `xyz` column. `parse_csv.make_3d_mol(xyz)` returned no molecule (it asked RDKit
  for hydrogens and an embedding of atoms without bonds), so training from a CSV with an `xyz` column left every
  molecule out. At prediction time, `read_csv` (used by `Predictor`, `Thermo` and `Liquid`) put the coordinates on a
  molecule built from the SMILES and so required the XYZ atoms to be in SMILES order; any other order gave wrong
  bonds without a message, and molecules RDKit could not embed were dropped.
  - `make_3d_mol(xyz, smiles=None)` now takes atoms and coordinates from the XYZ block, finds the bonds from the
    interatomic distances and, with a SMILES, takes bond orders and aromaticity from it. This is how the published
    3D thermochemistry models were trained.
  - `df_from_csv` passes the SMILES, and `read_csv` builds molecules with the same function, so training and
    prediction see the same molecule and the atoms of the XYZ block may be in any order.
  - Checked on the G3MP2B3 thermochemistry ensemble: `Predictor.predict(smiles, xyz=...)` returned 32 of 40
    molecules, up to 0.5 kcal/mol from the predictions written at training time; it now returns 40 of 40, within
    4e-5.
- With pandas 3, reading a CSV with an `xyz`, `molblock` or `mol2block` column failed with `TypeError: iteration
  over a 0-d array`: the molecule column was created as a string column, which pandas 3 does not let hold a
  molecule. It is now an object column.
- `chemperium.train(..., {"fingerprint": "hdad"})` failed with `'TestInputArguments' object has no attribute
  'processors'`. The default is now set, as it already was for the command line.
- GauL-HDAD (`fingerprint="hdad"`) models could not be trained and used reliably.
  - Prediction fitted new Gaussian mixtures on the molecules to predict and wrote them over `gmm_dictionary.json`
    in the model folder, after which the model no longer matched its fingerprint. Prediction, `chemperium-test` and
    the transfer step now only read the mixtures of the model and fail with a message when the file is missing.
    Nothing is written to the model folder.
  - `plot_hist` was on by default in `chemperium.train` and `Predictor`, and the plots were written to a path
    outside `save_dir` that did not exist. It is off by default, as on the command line, and the plots go to
    `save_dir/hist` and `save_dir/gmm`, which are created when needed.
  - With `ff_3d` the geometry was generated twice, the second time without a seed. A molecule that failed the
    second time was left out of the fingerprints but not of the targets, and training stopped with an `IndexError`.
    The geometry of `DataLoader` is now used as it is.
  - `Predictor` and `load_models` take `ff_3d` and the GauL-HDAD channels (`distances`, `angles`, `dihedrals`,
    `radicals`, `carbenium`) from `model_config.json`. A model trained with `ff_3d` can be given SMILES only and
    generates the geometry as at training time; supplied `xyz` is used instead when given.
  - On the command line no channel was used unless `--distances`, `--angles` or `--dihedrals` was passed, and a
    model without input features was trained and saved. All three are now used when none is given.
  - `chemperium-test` could not read an `xyz` column for fingerprint models that need a geometry.
  - The mixtures are fitted with the training seed, `gmm_file` (`--gmm_file`) defaults to none, and a missing
    geometry, an empty channel selection or an empty fingerprint is an error with a message.
- The training command that hyperparameter optimisation prints for the best trial could not be used as printed. It
  started with `python train.py`, and it left out `--store_models` (no weights were saved), `--simple` (a 2D model
  was trained on other atom and bond features than the ones optimised) and, for fingerprint models, `--topology`
  (training then asked for coordinates). It is now a `chemperium-train` command that trains the optimised model and
  saves it. The usage text of `chemperium-hpo` shows `--2d` in its fingerprint example for the same reason.

### Changed
- Python 3.10 or newer is required; tested up to Python 3.15.
- NumPy 2 is required (`numpy>=2`).
- Skipped molecules are reported through `logging` and no longer written to `failed_molecules.txt`. That file was
  rewritten in `save_dir` on every load, also when nothing had failed, and so also in the model directory at
  prediction time. Each molecule that is left out is now a warning on the `chemperium.data` logger, with the reason
  (unparseable SMILES, bond limit, failed 3D embedding, missing from a precomputed fingerprint file).
  `chemperium-train`, `chemperium-hpo` and the distillation commands also write these warnings to their log file in
  `save_dir`; elsewhere they go to stderr unless logging is configured. `DataLoader.failed_molecules` is unchanged,
  and `DataLoader.failure_reasons` maps each skipped SMILES to its reason.
- matplotlib is optional: install `chemperium[plot]` for the plotting helpers in `postprocessing.plots`.
  The library imports, trains and predicts without it.
- The size limit of 3D graphs is an option, `max_bond_pairs` (`--max_bond_pairs`, default 250 as before). A molecule
  is skipped when it has more directed atom pairs within the cutoff. The value a model was trained with is read from
  its `model_config.json` when the model is loaded. Models trained with a larger limit (the thermochemistry models:
  2000 at a cutoff of 3 Å) could not be given most molecules of their own training set.

### Removed
- `chemperium-describe` and `chemperium.llm.MolecularDescriber`, with the options `--llm_model`, `--llm_api_key`,
  `--include_inchi` and `--include_iupac`. chemperium no longer calls LLM providers: text descriptions are supplied
  as a column of the input CSV (`--description_column`). `chemperium.llm.TextEncoder`, fusion and distillation are
  unchanged, and the `llm` extra now installs only sentence-transformers.

## [1.0.5] - 2026-10-29

### Added
- `--init_dir DIR` for `chemperium-train` (standard mode): start each MPNN from the weights of a pretrained model
  directory, either a distilled student (`distill_config.json`) or a chemperium MPNN (`model_config.json`). The
  pretrained architecture is used; all weights except the output layer are copied and the output layer is rebuilt
  for the task; ensemble member i starts from `model_{i mod n}`. `--init_freeze mpnn` keeps message passing and
  readout frozen (default `none`: fine-tune everything). Early stopping uses `--transfer_patience`, as in transfer
  learning. Weights that do not fit the network are an error.

### Fixed
- The training log of `run_model` reports the patience that early stopping actually uses. Runs that start from
  provided models (transfer learning, `--init_dir`) logged `--patience` although they stop on `--transfer_patience`.

## [1.0.4] - 2026-10-29

### Added
- `--fingerprint precomputed` with `--fingerprint_file <npz>`: use a precomputed feature vector per molecule (NPZ
  with `X` and `smiles`, matched on SMILES) as FFN input in `chemperium-train`, `chemperium-test` and
  `chemperium-hpo`, e.g. text embeddings predicted by a distilled model. Molecules missing from the NPZ (e.g. ones
  the distilled model could not featurise) are dropped and recorded as failed, like unparseable SMILES. Existing
  fingerprint modes and model paths are unchanged.

### Fixed
- W&B logging no longer breaks training when a directory named `wandb` (such as W&B's own run folder) is on
  `sys.path`: it imported as an empty namespace package, was taken for the library, and `log_metrics` failed on
  `wandb.run`. The library now only counts as available when it is the real package.

## [1.0.3] - 2026-10-28

### Added
- Out-of-fold (OOF) predictions and decision thresholds for ensembles. Binary `chemperium-train` ensembles
  (standard and transfer mode) and fusion ensembles now write `oof_predictions.csv` (each member predicted on
  the fold it never trained on) and `oof_threshold.json` (threshold maximising MCC on those predictions, over
  the same grid as the HPO). They are computed after all members are trained, so the models are unchanged.
- `chemperium-oof --save_dir DIR ...` recomputes these files for existing `chemperium-train` ensembles, after
  checking that the rebuilt data and folds reproduce the saved `validation_preds.csv`.

## [1.0.2] - 2026-10-28

### Fixed
- `input_checker` now creates missing parent directories of `save_dir` (`os.makedirs` instead of
  `os.mkdir`). Before, `chemperium-train`, `chemperium-test` and `chemperium-hpo` failed with
  `FileNotFoundError` when given a nested `--save_dir` whose parent did not exist yet.

## [1.0.1] - 2026-10-28

### Added
- Test workflow with GitHub Actions
- Comprehensive test suite for core functionality
- JSON-based configuration storage (replacing pickle for security)
- CLI entry points (`chemperium-train`, `chemperium-test`, `chemperium-hpo`)
- Hyperparameter optimization via Optuna
- SafeTensors format for model storage

### Changed
- Migrated from pickle to JSON for all static data files
- Updated documentation in README.md

### Fixed
- String comparison using `!=` instead of `is not` for literals
- `EarlyStopping` now restores the best checkpoint. `save_checkpoint` stored a shallow
  `state_dict()` copy that shared storage with the live weights, so `load_best_model` was a
  no-op and models trained with `chemperium-train` (FFN and MPNN via `run_model`) kept their
  last-epoch weights. HPO and fusion training were not affected.

## [1.0.0] - 2024-08-24

### Added
- Initial release
- 3D Message-Passing Neural Networks with distance-weighted message passing
- 2D MPNN for topology-only predictions
- Fingerprint-based FFN models (Morgan, MACCS, RDF, GauL-HDAD)
- Transfer learning and ensemble methods
- Multiple task types: regression, binary, multiclass, and multilabel classification
- Pretrained models for thermochemistry and liquid-phase properties
- Python API and CLI interface

[Unreleased]: https://github.com/mrodobbe/chemperium/compare/v1.0.8...HEAD
[1.0.8]: https://github.com/mrodobbe/chemperium/compare/v1.0.7...v1.0.8
[1.0.7]: https://github.com/mrodobbe/chemperium/compare/v1.0.6...v1.0.7
[1.0.6]: https://github.com/mrodobbe/chemperium/compare/v1.0.5...v1.0.6
[1.0.5]: https://github.com/mrodobbe/chemperium/compare/v1.0.4...v1.0.5
[1.0.4]: https://github.com/mrodobbe/chemperium/compare/v1.0.3...v1.0.4
[1.0.3]: https://github.com/mrodobbe/chemperium/compare/v1.0.2...v1.0.3
[1.0.2]: https://github.com/mrodobbe/chemperium/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/mrodobbe/chemperium/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/mrodobbe/chemperium/releases/tag/v1.0.0

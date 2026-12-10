# Read before using the numbers

- **`p_cal` depends on the population.** The calibrator was fitted on the training data, of which 19.5% is
  readily biodegradable. On a set with a very different share of RB molecules, `p_cal` is biased; on a panel that
  is 50% RB, for example, it under-predicts. The ranking, and so the AUC, is not affected.
- **`deg` is only informative for molecules the classifier calls not readily biodegradable.** In cross-validation,
  its typical error is about 12 percentage points in the 5–50% range, and it cannot rank molecules above 60%. Use it
  where `deg_show` is true.
- **`deg_sigma` is too small to use as a standard deviation.** In cross-validation, |error| ≤ 2σ held for only 63% of
  predictions. Report it as a relative uncertainty, not as ±σ.
- **The gate cut-offs were not re-derived for these models.** Treat `reliable` as a screening flag, and adjust
  {class}`~chemperium_biodeg.Gate` for your use.
- **Large molecules are not scored.** Molecules with 120 or more bonds after hydrogens are added get the status
  `skipped_bond_limit`.
- **Salts and mixtures.** The models were trained on single-fragment molecules. Multi-fragment SMILES (containing `.`)
  are flagged in `warnings`; pass `--desalt` (CLI) or `desalt=True` (Python) to keep only the largest fragment.
- **Training-set molecules** (`in_training_set`) get predictions from models that have seen them, so they are not
  independent estimates.

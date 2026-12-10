# Output

## Columns

| Column | Meaning |
|---|---|
| `smiles` | the input SMILES |
| `canonical_smiles` | RDKit canonical isomeric SMILES |
| `status` | `ok`, `invalid_smiles`, `skipped_bond_limit` or `failed_featurization` (see below) |
| `p_raw`, `sigma` | classifier: ensemble-mean probability of ready biodegradability and the standard deviation across the 10 members |
| `rb` | ready biodegradable: `p_raw >= 0.6534`, the MCC-optimal out-of-fold threshold |
| `p_cal` | calibrated probability of ready biodegradability (see below). A raw 0.6534 corresponds to 0.355 |
| `s_nn` | Tanimoto similarity to the nearest training molecule (Morgan fingerprint, radius 2, 2048 bits) |
| `margin` | `abs(p_raw - 0.5)` |
| `reliable` | reliability gate (see below) |
| `deg`, `deg_sigma` | regressor: predicted fraction degraded after 28 days (ensemble mean, clipped to 0–1) and the standard deviation across members |
| `deg_show` | `deg` is meaningful for this molecule: scale step C, D or E |
| `scale`, `scale_label` | five-step scale, A–E |
| `in_training_set` | the canonical SMILES is one of the 595 training molecules |
| `in_distillation_set` | the canonical SMILES is in the distillation set (about 115,000 molecules); empty if that file is absent |
| `warnings` | plain-English flags for caveats affecting that row (invalid/CAS input, salt/mixture, training-set membership, or failed reliability-gate conditions) |

Rows whose status is not `ok` keep their SMILES and status, and the prediction columns are empty.

## Status

- `invalid_smiles`: RDKit cannot parse the SMILES.
- `skipped_bond_limit`: the molecule has 120 or more bonds after hydrogens are added. chemperium's graph models do
  not handle molecules this large. Examples are large siloxanes, phospholipids and some oligomers.
- `failed_featurization`: the SMILES parses, but the models return no prediction for it.

## Calibration

`p_raw` is the mean of the ensemble members' sigmoid outputs. `p_cal` is Platt scaling on its logit, fitted on the
out-of-fold predictions of the 595 training molecules:

$$
p_\text{cal} = \sigma\bigl(a \cdot \operatorname{logit}(p_\text{raw}) + b\bigr), \qquad a = 0.98308,\; b = -1.22070
$$

`p_raw` is clipped to [10⁻⁶, 1 − 10⁻⁶] before taking the logit. The coefficients are read from the model folder
(`calibrator.json`) and the threshold from `oof_threshold.json`.

## Five-step scale

The lower bound of each step is inclusive. NRB means not readily biodegradable.

| Step | Label | Rule |
|---|---|---|
| A | Very likely RB | `p_cal >= 0.70` |
| B | Likely RB | `0.355 <= p_cal < 0.70` |
| C | Borderline | `p_cal < 0.355` and `deg >= 0.35` |
| D | Partly degradable | `p_cal < 0.355` and `0.10 <= deg < 0.35` |
| E | Very likely NRB (persistent) | `p_cal < 0.355` and `deg < 0.10` |

The boundaries are the defaults of {class}`~chemperium_biodeg.Scale`. The B/C boundary, `p_cal = 0.355`, is the
classification threshold on the calibrated scale.

## Reliability gate

A prediction is flagged `reliable` when all three conditions hold:

| Condition | Default |
|---|---|
| ensemble agreement | `sigma <= 0.15` |
| similar training molecules | `s_nn >= 0.50` |
| clear classification | `abs(p_raw - 0.5) >= 0.30` |

The cut-offs are the defaults of {class}`~chemperium_biodeg.Gate`.

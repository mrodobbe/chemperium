# Reproducing the paper's predictions

The test suite checks the package against the models' own outputs and the paper's numbers. The tests and their
data are in the source repository and the sdist, not in the wheel:

```bash
git clone https://github.com/mrodobbe/chemperium-biodeg.git
cd chemperium-biodeg
pip install ".[test]"
CHEMPERIUM_BIODEG_MODELS=/path/to/models pytest
```

| Test | Checks |
|---|---|
| Groth-50 parity | `p_raw`, `sigma`, `deg` and `deg_sigma` on the 50-molecule external test set match the ensembles' training-time predictions to within 10⁻⁶ |
| threshold | the MCC-optimal threshold re-derived from the out-of-fold predictions is exactly 0.6534 |
| calibrator | a fresh Platt fit on the out-of-fold predictions gives the shipped coefficients to within 10⁻⁴; the threshold maps to `p_cal` 0.355 |
| scale | the A–E boundaries, including the edges |
| bond limit | the 6 known molecules over the limit are skipped and kept in the output |
| flags | training and distillation molecules are recognised |

Without the model files, the tests that need them are skipped and the others still run.

## chemperium version

The paper's results were produced with chemperium 1.0.5. Of the changes since then, only one touches these
models: older configuration files record a linear output for binary models, and chemperium 1.0.6 and newer load
them with the sigmoid they were trained with. chemperium-biodeg requires 1.0.6 or newer and refuses to score if a
classifier is loaded with any output other than a sigmoid. The predictions are identical to those in the paper;
the tests confirm this for chemperium 1.0.8.

## Data shipped with the package

`chemperium_biodeg/data/training_set.csv` holds the 595 closed-bottle training molecules (SMILES, fraction degraded,
RB label). It is used for `s_nn` and `in_training_set`. `models.json` lists every model file with its SHA-256.

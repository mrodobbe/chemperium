# Usage

## Local browser interface (no coding)

```bash
chemperium-biodeg ui
```

Opens a local web page in your browser where you can paste SMILES or upload `.xlsx`, `.csv`, `.tsv`, `.sdf`, or `.smi`
files, view color-coded A–E ratings and plain-English warnings, and download CSV or Excel results. It uses only the
Python standard library and runs completely offline once the weights are cached.

To verify your setup and pre-warm the cache before your first run:

```bash
chemperium-biodeg doctor
```

## Command line

```bash
chemperium-biodeg score molecules.xlsx -o predictions.xlsx
chemperium-biodeg score molecules.csv --desalt --full -o predictions.csv
chemperium-biodeg score --smiles CCO "Clc1ccc(Cl)cc1"
```

Supported input formats are `.xlsx`/`.xls` (requires `pip install "chemperium-biodeg[excel]"`), `.csv` (comma or
semicolon delimited), `.tsv`, `.sdf`, `.smi`, and `.txt`. Without `--smiles-column`, the SMILES column is detected
case-insensitively (`isosmiles`, `smiles`, `canonical_smiles`, `smi`, `structure_smiles`).

By default, the CLI keeps the input file's other columns (use `--drop-columns` to omit them) and writes the summary
view (`scale`, `scale_label`, `rb`, `deg` masked for scale A/B, `reliable`, `warnings`, `status`). Pass `--full` for
all 18 diagnostic columns. Excel (`.xlsx`) exports include a second **Model Info & Caveats** sheet. Without `-o`, an
aligned table is printed on an interactive terminal and CSV when piped. All options are listed in {doc}`cli`.

## Python

```python
from chemperium_biodeg import safe_view, score

df = score(["CCO", "Clc1ccc(Cl)cc1", "CC(C)(C)c1ccc(O)cc1"])
safe_view(df)  # decision-ready view with deg masked for scale A/B
```

{func}`~chemperium_biodeg.score` loads both ensembles on the first call and keeps them for later calls. To control
loading, or to use your own cut-offs, create a {class}`~chemperium_biodeg.BiodegPredictor` yourself:

```python
from chemperium_biodeg import BiodegPredictor, Gate, Scale

predictor = BiodegPredictor("/path/to/models", gate=Gate(max_sigma=0.10), scale=Scale())
df = predictor.score(smiles_list, desalt=False)
raw = predictor.predict_raw(smiles_list)    # ensemble mean and standard deviation only
```

On a laptop CPU, loading takes about 10 s and scoring about 0.15 s per molecule. The first call (or
`chemperium-biodeg fetch`) also builds an index of the distillation set (~1 min) and saves it in the cache folder.

The output has one row per input SMILES, in input order, including duplicates and SMILES that cannot be scored.
Each unique molecule is predicted once. See {doc}`output` for the columns.

## AI coding agents

The package ships an agent skill, which tells a coding agent how to run a prediction and report it with the
{doc}`caveats <caveats>`. Claude Code, Codex and Antigravity read the same `SKILL.md` format. Install it for all three:

```bash
chemperium-biodeg skill
```

| Agent | Default: for you, in every project | With `--project`: in the current folder |
|---|---|---|
| Claude Code | `~/.claude/skills/chemperium-biodeg/` | `.claude/skills/chemperium-biodeg/` |
| Codex | `~/.agents/skills/chemperium-biodeg/` | `.agents/skills/chemperium-biodeg/` |
| Antigravity | `~/.gemini/config/skills/chemperium-biodeg/` | `.agents/skills/chemperium-biodeg/` |

Pass `--agent claude`, `codex` or `antigravity` to install it for one agent only. Start a new agent session
afterwards. Run the command again after upgrading the package to update the skill.

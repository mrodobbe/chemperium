# Installation

chemperium-biodeg needs Python 3.10 or newer. Install it from [PyPI](https://pypi.org/project/chemperium-biodeg/):

```bash
pip install chemperium-biodeg
```

This also installs [chemperium](https://pypi.org/project/chemperium/) (1.0.6 or newer), and with it
PyTorch, RDKit, NumPy 2 and pandas. For a much smaller CPU-only PyTorch, install that first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Model files

The weights (about 200 MB) are not in the Python package. They are on Zenodo
([10.5281/zenodo.24740692](https://doi.org/10.5281/zenodo.24740692), CC BY 4.0), in the same record as the LLM
descriptions from which the models were distilled.

The package looks for the model files in this order:

1. the `model_dir` argument (`--model-dir` on the command line);
2. the `CHEMPERIUM_BIODEG_MODELS` environment variable;
3. the user cache.

If they are in none of these, the first prediction downloads them to the user cache, once.
`chemperium-biodeg fetch` does the same ahead of time, for example before going offline. Set
`CHEMPERIUM_BIODEG_OFFLINE=1` to stop the package from downloading anything. A folder given through `model_dir` or
`CHEMPERIUM_BIODEG_MODELS` is never filled by a download: if it is incomplete, loading stops with an error.

The folder must contain `paper_model_2026-11-02/` (classifier) and `regressor_2026-11-03/` (regressor).

| Platform | Cache folder |
|---|---|
| Linux | `$XDG_CACHE_HOME/chemperium-biodeg/2026-11` (default `~/.cache/...`) |
| macOS | `~/Library/Caches/chemperium-biodeg/2026-11` |
| Windows | `%LOCALAPPDATA%\chemperium-biodeg\2026-11` |

Before the models are loaded, every file is checked against the SHA-256 recorded in the package. A missing or
changed file stops loading with an error that names it. To run the check by itself:

```bash
chemperium-biodeg verify
```

`distill_set_smiles.txt` is optional. Without it, `in_distillation_set` is empty.

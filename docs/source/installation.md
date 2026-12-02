# Installation

chemperium needs Python 3.10 or newer and NumPy 2. PyTorch, RDKit, scikit-learn, SciPy and Optuna are installed
with it.

```bash
git clone https://github.com/mrodobbe/chemperium.git
cd chemperium
pip install .            # or: pip install -e .  (development mode)
```

To get a CPU-only PyTorch, which is much smaller, install it first from the PyTorch index:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install .
```

## Optional extras

| Extra | Installs | Needed for |
|---|---|---|
| `plot` | matplotlib | the plotting helpers in {mod}`chemperium.postprocessing.plots` |
| `llm` | sentence-transformers | text embeddings of molecule descriptions |
| `wandb` | Weights & Biases | experiment logging |
| `test` | pytest, mypy, hypothesis, tox | running the test suite |
| `doc` | Sphinx and extensions | building this documentation |

```bash
pip install ".[plot]"
```

Without matplotlib the library imports, trains and predicts as usual. Only the plotting functions raise an
`ImportError` that names the extra.

## Building the documentation

```bash
pip install -e ".[doc]"
sphinx-build -b html docs/source docs/_build/html
```

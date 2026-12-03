"""Sphinx configuration for the chemperium documentation."""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "_ext"))
# Build against the source tree when the package is not installed (e.g. a plain sphinx-build in a checkout).
sys.path.insert(0, str(HERE.parents[1] / "src"))
os.environ.setdefault("COLUMNS", "100")  # stable width for the generated --help text

from chemperium import __version__  # noqa: E402

project = "chemperium"
author = "Maarten R. Dobbelaere"
copyright = "2026, Maarten R. Dobbelaere"
version = release = __version__

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_autodoc_typehints",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx.ext.mathjax",
    "cli_help",
    "sphinxcontrib.googleanalytics",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build"]
templates_path = ["_templates"]

myst_enable_extensions = ["colon_fence", "deflist", "dollarmath", "amsmath"]
myst_heading_anchors = 3

# --- API reference -----------------------------------------------------------
autosummary_generate = True
autosummary_imported_members = False
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
# Optional extras: the reference builds without them.
autodoc_mock_imports = [
    "matplotlib",
    "sentence_transformers",
    "wandb",
    "optuna_integration",
]
napoleon_google_docstring = True
napoleon_numpy_docstring = False
typehints_fully_qualified = False
always_document_param_types = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
}

# Docstrings were written for readers of the source and are not all valid reST; report them in
# the build log instead of failing the build.
suppress_warnings = ["autosummary.import_cycle"]

# --- HTML ----------------------------------------------------------------------
html_theme = "sphinx_rtd_theme"
html_title = f"chemperium {release}"
googleanalytics_id = "G-6J0SHJJ0CY"
html_show_sourcelink = False

# --- PDF (Read the Docs builds it from LaTeX) -----------------------------------
latex_engine = "xelatex"
latex_documents = [("index", "chemperium.tex", "chemperium documentation", author, "manual")]

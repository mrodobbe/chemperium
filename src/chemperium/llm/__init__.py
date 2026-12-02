"""Text embeddings as molecular features.

Encode text descriptions of molecules as fixed-size vectors for use as model features.
chemperium does not generate the descriptions: supply them as a column of the input CSV.
"""

from .encode import TextEncoder

__all__ = ["TextEncoder"]

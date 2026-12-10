# chemperium-biodeg

Predict OECD 301D (closed-bottle) ready biodegradability from a SMILES string, with the two production models of
Dobbelaere et al. ([arXiv:2612.13310](https://arxiv.org/abs/2612.13310)).

- **Classifier:** the probability that a molecule passes the 60% ready-biodegradability threshold.
- **Degradation regressor:** the predicted fraction degraded after 28 days (0–1).

Both models are 10-member chemperium graph-neural-network ensembles that read only the 2D molecular graph.
Prediction needs no LLM and no internet access.

chemperium-biodeg is a separate package that depends on chemperium. Its source is on
[GitHub](https://github.com/mrodobbe/chemperium-biodeg) and its releases are on
[PyPI](https://pypi.org/project/chemperium-biodeg/). These pages describe version 0.1.1.

```python
from chemperium_biodeg import score

score(["CCO", "Clc1ccc(Cl)cc1"])[["smiles", "p_cal", "rb", "scale_label", "deg", "reliable"]]
```

```{toctree}
:maxdepth: 2
:caption: User guide

installation
usage
output
caveats
reproducibility
```

```{toctree}
:maxdepth: 2
:caption: Reference

cli
api
citation
```

# API reference

## Scoring

```{eval-rst}
.. currentmodule:: chemperium_biodeg

.. autofunction:: score

.. autofunction:: safe_view

.. autoclass:: BiodegPredictor
   :members: score, predict_raw

.. autoclass:: Gate
   :members:

.. autoclass:: Scale
   :members:

.. autofunction:: calibrate

.. autofunction:: assign_scale

.. autodata:: chemperium_biodeg.scoring.SCALE_LABELS
```

## Model files

```{eval-rst}
.. automodule:: chemperium_biodeg.models
   :members: fetch, verify, resolve_model_dir, cache_dir, registry, ModelFilesError, ENV_VAR
```

## Molecules

```{eval-rst}
.. automodule:: chemperium_biodeg.chem
   :members:
```

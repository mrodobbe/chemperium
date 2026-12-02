# API reference

## Top-level functions and classes

```{eval-rst}
.. currentmodule:: chemperium

.. autosummary::
   :nosignatures:

   train
   test
   optimize
   distill
   distill_hpo
   Predictor
   predict
   detect_model_type
   Representation
   UnifiedRepresentation
   extract_representation
   DistilledPredictor
   predict_fusion
   Thermo
   Liquid

.. autofunction:: train
.. autofunction:: test
.. autofunction:: optimize
.. autofunction:: distill
.. autofunction:: distill_hpo
.. autoclass:: Predictor
   :members: predict, property_names
.. autofunction:: predict
.. autofunction:: detect_model_type
.. autoclass:: UnifiedRepresentation
   :members: predict, get_embeddings, get_layer_info, available_layers
.. autofunction:: extract_representation
.. autoclass:: DistilledPredictor
   :members:
.. autofunction:: predict_fusion
.. autoclass:: Thermo
   :members:
.. autoclass:: Liquid
   :members:
```

`Representation` is an alias of {class}`UnifiedRepresentation`.

## Modules

```{eval-rst}
.. autosummary::
   :toctree: generated
   :recursive:

   chemperium.cli
   chemperium.inp
   chemperium.data
   chemperium.features
   chemperium.gaussian
   chemperium.llm
   chemperium.model
   chemperium.molecule
   chemperium.postprocessing
   chemperium.training
   chemperium.utils
```

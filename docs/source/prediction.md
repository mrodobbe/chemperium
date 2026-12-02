# Prediction and representations

## Any saved model

{class}`chemperium.Predictor` reads the configuration files in a model directory, works out the architecture
({func}`~chemperium.detect_model_type`), and loads the weights once. Repeated {meth}`~chemperium.Predictor.predict`
calls then reuse the loaded models.

```python
import chemperium as cp

predictor = cp.Predictor("./logp_model/")
result = predictor.predict(["CCO", "c1ccccc1"])

result["dataframe"]       # pandas DataFrame: smiles, <property>_prediction, <property>_uncertainty
result["predictions"]     # NumPy array, ensemble mean
result["uncertainty"]     # NumPy array, ensemble standard deviation (None when not available)
```

3D models also need `xyz=` coordinates. For a single call, {func}`chemperium.predict` creates the predictor and
discards it afterwards. From the command line:

```bash
chemperium-predict --model_dir ./logp_model --smiles_file molecules.csv --output predictions.csv
```

Molecules that cannot be featurised are left out of the result. Graph models skip molecules that have 120 or more
bonds after hydrogens are added. Compare `result["smiles"]` with the input to find them. Each skipped molecule is
also reported, with the reason, as a warning on the `chemperium.data` logger.

{func}`chemperium.test` is the older interface. It predicts with a model trained by {func}`~chemperium.train`, using
the same configuration options.

## Trained models

chemperium does not ship trained models. They are published in separate packages that depend on chemperium, such
as [chemperium-biodeg](https://github.com/mrodobbe/chemperium-biodeg) for OECD 301D ready biodegradability.

{class}`~chemperium.Thermo` (gas-phase thermochemistry: enthalpy, entropy, heat capacity, Gibbs energy, NASA
polynomials) and {class}`~chemperium.Liquid` (boiling point, critical properties, logP, logS) are wrappers that
load such a model from a local directory:

```python
bp = cp.Liquid("bp", "2d", "./bp_model/")
bp.predict(["CCO", "c1ccccc1"])
```

They need PyTorch weights (`.safetensors` or `.pt`). The training data of the 2024 paper are on
[Zenodo](https://www.doi.org/10.5281/zenodo.11409710). The trained models in that record were saved with an earlier,
Keras-based version of chemperium (`.keras` files) and cannot be loaded by chemperium 1.x.

## Learned representations

{class}`chemperium.Representation` (an alias of {class}`~chemperium.UnifiedRepresentation`) returns the
activations of a named layer, e.g. the readout or the penultimate layer, for use as molecular features.
{meth}`~chemperium.UnifiedRepresentation.get_layer_info` lists the layers that a model has.

```python
rep = cp.Representation("./logp_model/")
rep.get_layer_info()                                  # layer name -> output dimension
smiles, emb = rep.predict(["CCO", "c1ccccc1"], layer="readout")
```

```bash
chemperium-representation --model_dir ./logp_model --smiles_file molecules.csv \
    --layer penultimate --output embeddings.npz
```

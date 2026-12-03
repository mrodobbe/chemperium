# Input data

## The training table

Training data is a CSV file with a header line, one row per molecule, a SMILES column and one column per
property:

```text
smiles,logS
OCC3OC(OCC2OC(OC(C#N)c1ccccc1)C(O)C(O)C2O)C(O)C(O)C3O,-0.77
Cc1occc1C(=O)Nc2ccccc2,-3.3
CC(C)=CCCC(C)=CC(=O),-2.06
```

- **SMILES column.** Name it `smiles`. `SMILES` and `isosmiles` are also recognised, and `--smiles_column`
  (`smiles_column`) sets another name. Use only one SMILES column per file.
- **Property columns.** Any names without commas. Other columns in the file are ignored.
- **Several properties.** Give the names separated by commas, without spaces (`--property logP,logS`), or as a
  list in Python (`["logP", "logS"]`). One model then predicts all of them.

Molecules that RDKit cannot read are skipped and reported in the log, with the reason. For 2D MPNN models,
molecules with 120 or more bonds (hydrogens included) are skipped as well.

### Labels for classification

| Task type | Columns | Values |
|---|---|---|
| `binary` | one | 0 or 1 |
| `multiclass` | one | integers 0, 1, ..., C−1 |
| `multilabel` | several, one per label | 0 or 1 in each |

Text labels such as "active" must be converted to numbers first, for example with pandas:

```python
import pandas as pd

df = pd.read_csv("raw.csv")
df["active"] = (df["outcome"] == "active").astype(int)                       # binary
df["level"] = df["level_text"].map({"low": 0, "medium": 1, "high": 2})        # multiclass
df.to_csv("molecules.csv", index=False)
```

### Missing values

An empty cell means "not measured".

- **Classification** (`binary`, `multilabel`): empty cells are left out of the loss and of the metrics. Nothing
  needs to be set.
- **Regression**: add `--masked` (`masked=True`). Without it, every batch that contains an empty cell is skipped.
- **Multiclass**: not supported. Remove rows without a label.

## Geometries for 3D models

3D models (`--3d`, and the fingerprints `rdf` and `hdad`) need the coordinates of every atom, hydrogens
included. There are two ways to provide them.

### Let chemperium generate them

Add `--ff` (`ff_3d=True`). For every molecule, RDKit builds one conformer and optimises it with the MMFF94 force
field. No extra column is needed, and at prediction time the geometry is generated in the same way.

```bash
chemperium-train --data molecules.csv --property logS --save_dir ./model_3d --3d --ff --task_type regression --store_models
```

Force-field geometries are approximate. They are a reasonable choice when no better geometries exist. Molecules
for which the embedding fails are skipped.

### Supply your own

Add a column named `xyz` that holds, for each molecule, the complete text of an XYZ file: the number of atoms, a
comment line, and one line per atom with the element symbol and the x, y and z coordinates in ångström.

```text
3
water
O    0.000000    0.000000    0.117300
H    0.000000    0.757200   -0.469200
H    0.000000   -0.757200   -0.469200
```

Because this text has several lines, the cell must be quoted in the CSV file. pandas does that for you. This
script adds an `xyz` column with RDKit geometries, and you can replace `xyz_block` by a function that reads your
own files:

```python
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

def xyz_block(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(mol, randomSeed=42) != 0:
        return None                      # no geometry found
    AllChem.MMFFOptimizeMolecule(mol)
    return Chem.MolToXYZBlock(mol)

df = pd.read_csv("molecules.csv")
df["xyz"] = df["smiles"].apply(xyz_block)
df = df.dropna(subset=["xyz"])
df.to_csv("molecules_xyz.csv", index=False)
```

How the geometry is used:

- The atoms and their order are those of the XYZ block. They do not have to follow the order of the SMILES.
- Bonds are found from the interatomic distances. The SMILES then supplies the bond orders, so it must describe
  the same molecule as the geometry.
- A row with an empty `xyz` cell is dropped with a warning.

Instead of `xyz`, a `molblock` column (MDL mol block) or a `mol2block` column (Tripos mol2) can be used. These
formats contain the bonds, so nothing is derived from distances.

## Molecules for prediction

{class}`chemperium.Predictor` takes a list of SMILES, and `xyz=` with a list of XYZ blocks for a 3D model
trained on supplied geometries:

```python
predictor.predict(["CCO", "c1ccccc1"])
predictor.predict(smiles_list, xyz=xyz_list)
```

`chemperium-predict` reads SMILES from the command line (`--smiles CCO c1ccccc1`) or from a CSV file with a
header (`--smiles_file molecules.csv --smiles_column smiles`; without `--smiles_column`, the first column is
used). See {doc}`prediction`.

## Precomputed features

To train on your own feature vectors, save them in a NumPy `.npz` file with two arrays: `X` with one row of
features per molecule, and `smiles` with the SMILES of each row, written exactly as in the CSV file.

```python
import numpy as np
np.savez("features.npz", X=features, smiles=np.array(smiles_list))
```

```bash
chemperium-train --data molecules.csv --property logS --save_dir ./model_pre --fingerprint precomputed --fingerprint_file features.npz --2d --task_type regression
```

Molecules of the CSV file that are not in the `.npz` file are skipped.

# Model types

chemperium has two families of models. A **message-passing neural network (MPNN)** learns its own description
of the molecule from the graph. A **fingerprint model** computes a fixed description and trains a feed-forward
network on it.

| Model | Command line | Needs a geometry | Typical use |
|---|---|---|---|
| 2D D-MPNN | `--2d` | no | first choice for SMILES-only data |
| 3D D-MPNN | `--3d` | yes | properties that depend on the 3D structure |
| Morgan fingerprint | `--fingerprint morgan --2d` | no | fast baseline |
| MACCS fingerprint | `--fingerprint maccs --2d` | no | fast baseline, very small datasets |
| RDF fingerprint | `--fingerprint rdf --3d` | yes | geometry baseline |
| GauL-HDAD | `--fingerprint hdad --3d` | yes | thermochemistry from accurate geometries |

Every example on this page trains the same property twice, in Python and on the command line. `esol.csv` is the
solubility table of {doc}`quickstart`. For the geometry-based models, replace `--3d` by `--3d --ff`
(`"ff_3d": True`) when the file has no geometry column; see {doc}`data`.

## 2D D-MPNN

The molecule is a graph of atoms and bonds, built from the SMILES with explicit hydrogen atoms. Each atom is
described by its element, number of neighbours, hybridisation, aromaticity and chirality, and each bond by its
order, ring membership and conjugation.

Message passing works on *directed* bonds: the bond from atom A to atom B and the bond from B to A each carry
their own vector. In every round, a directed bond receives the vectors of the bonds that arrive at its starting
atom, except its own reverse. After `depth` rounds the vectors arriving at each atom are combined into an atom
vector, and the atom vectors are averaged into one **molecular vector** of length `representation_size`. A
feed-forward network of `num_layers` layers turns this vector into the prediction.

::::{tab-set}
:::{tab-item} Python
```python
import chemperium as cp

two_d = {"include_3d": False, "simple_features": True, "rdf": False, "mfd": False}
cp.train("esol.csv", "logS", "./esol_2d/", {**two_d, "store_models": True})
```
:::
:::{tab-item} Command line
```bash
chemperium-train --data esol.csv --property logS --save_dir ./esol_2d --2d --task_type regression --store_models
```
:::
::::

## 3D D-MPNN

The same network, with three additions that use the geometry:

- **Distance-weighted messages.** When a bond collects the vectors of its neighbours, each one is multiplied by
  the inverse squared distance between the two atoms involved, so that nearby atoms count more.
- **Atom features from the geometry.** Each atom is described by a radial distribution function: a curve of 100
  points that records at which distances (0.8 to 3 Å) the other atoms are found, weighted by their mass.
- **Molecular descriptors.** Thirteen numbers for the whole molecule (molar mass, largest interatomic distance,
  number of heavy atoms, counts of C, N, O, S, F, Cl and Br, ring atoms and aromatic atoms) are added to the
  molecular vector.

::::{tab-set}
:::{tab-item} Python
```python
# The 3D model is the default of chemperium.train. The file needs an xyz column ...
cp.train("esol_xyz.csv", "logS", "./esol_3d/", {"store_models": True})

# ... or let chemperium generate the geometries
cp.train("esol.csv", "logS", "./esol_3d_ff/", {"ff_3d": True, "store_models": True})
```
:::
:::{tab-item} Command line
```bash
# The file needs an xyz column ...
chemperium-train --data esol_xyz.csv --property logS --save_dir ./esol_3d --3d --task_type regression --store_models

# ... or let chemperium generate the geometries
chemperium-train --data esol.csv --property logS --save_dir ./esol_3d_ff --3d --ff --task_type regression --store_models
```
:::
::::

With `--cutoff R` (in Å), the edges of the graph are no longer the chemical bonds but all pairs of atoms closer
than `R`, and the distance itself becomes an edge feature. This lets information travel between atoms that are
close in space and far apart in the bonding pattern. It makes the graph much larger; molecules with more than
`--max_bond_pairs` directed pairs (default 250) are skipped, so raise that limit together with the cutoff.

The command line uses no cutoff unless you give one. In Python the default is `"cutoff": 2.1`; pass
`"cutoff": None` for a graph of chemical bonds only.

```{note}
A 3D model predicts from the geometry it is given. A different conformer of the same molecule gives a different
prediction, and the geometries at prediction time should come from the same method as those used in training.
```

## Fingerprint models

A fingerprint model replaces message passing by a fixed vector and keeps the feed-forward network. It has far
fewer weights than an MPNN and trains quickly.

| `fingerprint` | What it is | Length |
|---|---|---|
| `morgan` | Morgan fingerprint of radius 2 with chirality (ECFP4): which circular substructures occur | 1024 bits |
| `maccs` | MACCS keys: the presence of 166 predefined substructures | 167 bits |
| `rdf` | radial distribution function of the whole molecule: at which distances (0.8 to 8 Å) atom pairs occur, weighted by mass. With `--mfd`, the 13 molecular descriptors are added | 400 (413) |
| `hdad` | GauL-HDAD, described below | depends on the data |
| `precomputed` | your own vectors from a file, see {doc}`data` | any |

::::{tab-set}
:::{tab-item} Python
```python
cp.train("esol.csv", "logS", "./esol_morgan/",
         {"fingerprint": "morgan", "include_3d": False, "store_models": True})

cp.train("esol.csv", "logS", "./esol_maccs/",
         {"fingerprint": "maccs", "include_3d": False, "store_models": True})

cp.train("esol_xyz.csv", "logS", "./esol_rdf/",
         {"fingerprint": "rdf", "store_models": True})
```
:::
:::{tab-item} Command line
```bash
chemperium-train --data esol.csv --property logS --save_dir ./esol_morgan --fingerprint morgan --2d --task_type regression --store_models

chemperium-train --data esol.csv --property logS --save_dir ./esol_maccs --fingerprint maccs --2d --task_type regression --store_models

chemperium-train --data esol_xyz.csv --property logS --save_dir ./esol_rdf --fingerprint rdf --3d --task_type regression --store_models
```
:::
::::

`--2d` (`"include_3d": False`) tells chemperium not to look for a geometry. It is needed for `morgan`, `maccs` and
`precomputed`.

## GauL-HDAD

GauL-HDAD (*Gaussian mixture models of histograms of distances, angles and dihedrals*) describes a molecule by
its internal coordinates.

1. **Collect.** For every molecule in the training set, all interatomic distances, all bond angles and all
   dihedral angles are measured and sorted by the elements involved: C–H distances, C–C–O angles, and so on.
   Carbon–carbon, carbon–oxygen and carbon–nitrogen distances are split further by length, which separates
   single, double and triple bonds and non-bonded contacts.
2. **Fit.** For each of these groups, the values of the whole training set form a histogram with a few peaks. A
   mixture of Gaussians is fitted to it: three for distances and angles, five for dihedrals. Groups with fewer
   than 11 values are left out.
3. **Describe.** For one molecule, every measured value is assigned to the Gaussians of its group. The
   fingerprint counts, for each Gaussian, how much of the molecule's geometry falls under it.

The fitted mixtures are stored in `gmm_dictionary.json` in the model folder. They are part of the model:
prediction reads them from there.

::::{tab-set}
:::{tab-item} Python
```python
# From supplied geometries (xyz column)
cp.train("esol_xyz.csv", "logS", "./esol_hdad/", {"fingerprint": "hdad", "store_models": True})

# From force-field geometries
cp.train("esol.csv", "logS", "./esol_hdad_ff/", {"fingerprint": "hdad", "ff_3d": True, "store_models": True})
```
:::
:::{tab-item} Command line
```bash
# From supplied geometries (xyz column)
chemperium-train --data esol_xyz.csv --property logS --save_dir ./esol_hdad --fingerprint hdad --3d --task_type regression --store_models

# From force-field geometries
chemperium-train --data esol.csv --property logS --save_dir ./esol_hdad_ff --fingerprint hdad --ff --task_type regression --store_models
```
:::
::::

Options:

- **Channels.** `--distances`, `--angles` and `--dihedrals` select what is used. Without any of them, all three
  are used.
- **Reusing mixtures.** `--gmm_file path/to/gmm_dictionary.json` describes a new dataset with the mixtures of an
  earlier model instead of fitting new ones. Use it to keep fingerprints comparable between models.
- **Radicals.** `--radicals` adds the number of unpaired electrons. In Python this is on by default
  (`"radicals": False` switches it off).
- **Figures.** `--plot_hist` and `--plot_gmm` write the histograms and the fitted Gaussians to `hist/` and `gmm/`
  in the model folder. They need matplotlib (`pip install "chemperium[plot]"`).

GauL-HDAD was developed for thermochemical properties from quantum-chemical geometries. Its quality depends on
the quality and consistency of the geometries.

## Which model should I use?

- **Only SMILES, a few hundred molecules or more:** 2D D-MPNN. Train a Morgan model next to it as a baseline; if
  the baseline is as good, the dataset is probably too small for the MPNN to learn more.
- **Fewer than about two hundred molecules:** a Morgan or MACCS model, or reuse a model trained on a larger
  dataset ({doc}`transfer`).
- **Accurate geometries and a property that depends on them:** 3D D-MPNN or GauL-HDAD.
- **In all cases:** train an ensemble for the final model ({doc}`training`). It is more accurate and gives an
  uncertainty.

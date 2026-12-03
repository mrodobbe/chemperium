"""Data loading and preprocessing for molecular machine learning.

This module provides the DataLoader class for loading molecular data from CSV files,
converting to graph representations, and preparing data for MPNN training and inference.
"""

import pandas as pd
import torch
import numpy as np
import os
from typing import Union, Tuple, List, Dict, Any
import numpy.typing as npt
from sklearn.preprocessing import MinMaxScaler

from chemperium.features.calc_features import periodic_table
from chemperium.data.parse_csv import df_from_csv
from chemperium.data.load_test_data import TestInputArguments
from chemperium.inp import InputArguments
from chemperium.molecule.graph import Mol3DGraph
from chemperium.molecule.batch import featurize_graphs
from chemperium.gaussian.feature_vector import Featurizer, MolFeatureVector
from chemperium.gaussian.histogram import Histograms, Gaussian
from chemperium.features.fingerprint import RDF, Morgan, MACCS
from chemperium.utils.safe_io import save_scaler_json, load_gmm_dict_json, save_gmm_dict_json

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.rdchem import Mol
from rdkit.Geometry import Point3D

import logging

logger = logging.getLogger('chemperium.data')


class DataLoader:
    """
    Comprehensive data loading and preprocessing class for molecular machine learning.

    This class handles the complete pipeline for loading molecular data from various
    formats, converting to graph representations, and preparing for neural network
    training. Supports both 2D and 3D molecular representations, fingerprints,
    and various chemical file formats.

    Attributes:
        inp (Union[InputArguments, TestInputArguments]): Configuration parameters
        df (pd.DataFrame): Processed molecular data with SMILES and properties
        rdmol_list (np.ndarray): Array of RDKit molecule objects
        smiles (np.ndarray): Array of canonical SMILES strings
        graphs (List[Mol3DGraph]): List of molecular graph objects (if not using fingerprints)
        x (Union[Dict[str, torch.Tensor], np.ndarray]): Input features (graphs or fingerprints)
        y (np.ndarray): Target property values
        scaler (MinMaxScaler): Data scaler for target normalization
        failed_molecules (List[str]): SMILES that were left out, in the order they were skipped
        failure_reasons (Dict[str, str]): Why each of them was left out

    Note:
        - Automatically detects and handles different SMILES column names
        - Supports XYZ coordinates, MOL blocks, and MOL2 blocks for 3D data
        - Can generate 3D coordinates using force fields if not provided
        - Handles various fingerprint types: RDF, Morgan, MACCS, HDAD
        - Implements robust error handling for unparseable molecules

    Example:
        >>> from chemperium.data.load_data import DataLoader
        >>> from chemperium.inp import InputArguments
        >>>
        >>> # Basic 2D data loading
        >>> inp = InputArguments()
        >>> inp.input_file = "molecules.csv"
        >>> inp.property = ["bp"]
        >>> inp.include_3d = False
        >>>
        >>> dl = DataLoader(inp)
        >>> print(f"Loaded {len(dl.graphs)} molecules")
    """

    def __init__(self, input_pars: Union[InputArguments, TestInputArguments],
                 transfer: bool = False, test: bool = False, df: pd.DataFrame = None):
        """
        Initialize the DataLoader with molecular data.

        Args:
            input_pars (Union[InputArguments, TestInputArguments]): Configuration
                object containing all parameters for data processing and model training.
            transfer (bool, optional): Whether this is for transfer learning.
                Default is False.
            test (bool, optional): Whether this is for testing/inference.
                Default is False.
            df (pd.DataFrame, optional): Pre-loaded DataFrame to use instead of
                loading from file. Default is None.
        """

        self.inp = input_pars
        self.transfer = transfer
        self.test = test

        # Load DataFrame from file or use provided one
        if df is None and not self.transfer and not self.test and self.inp.input_file.endswith(".pkl"):
            self.df = pd.read_pickle(self.inp.input_file)
        elif df is None and not self.transfer and self.test and self.inp.test_file.endswith(".pkl"):
            self.df = pd.read_pickle(self.inp.test_file)
        elif df is None and self.transfer and not self.test and self.inp.transfer_file.endswith(".pkl"):
            self.df = pd.read_pickle(self.inp.transfer_file)
        elif df is None:
            self.df = self.load_data()
        else:
            self.df = df

        # Get RDKit molecules and SMILES
        self.failed_molecules: List[str] = []
        self.failure_reasons: Dict[str, str] = {}
        self.rdmol_list = np.array(self.get_rdmol())
        self.smiles = self.get_smiles()
        self.scaler = self.get_scaler()

        # Get inputs and outputs based on whether using fingerprints or graph representation
        if self.inp.fingerprint is None:
            self.graphs = self.get_graphs()
            self.x = self.get_xs()
        else:
            self.graphs = []
            self.x = self.get_fingerprints()

        self.y = self.get_outputs(inputs=self.inp)
        n_loaded = len(self.graphs) if self.graphs else len(self.x)
        logger.info(f"Data loading complete - Successfully loaded {n_loaded} molecules")
        if self.failed_molecules:
            logger.warning(f"{len(self.failed_molecules)} molecule(s) were skipped and are not in the results. "
                           f"See DataLoader.failed_molecules and DataLoader.failure_reasons.")

    def _skip(self, smiles: Any, reason: str) -> None:
        """Record a molecule that is left out of the data set, and log why."""
        smiles = str(smiles)
        self.failed_molecules.append(smiles)
        self.failure_reasons[smiles] = reason
        logger.warning(f"Skipping {smiles}: {reason}")

    def load_data(self) -> pd.DataFrame:
        """
        Convert a csv file into a Pandas DataFrame.
        """
        if self.transfer:
            df = df_from_csv(self.inp.transfer_file, self.inp.include_3d, self.inp.ff_3d,
                             self.inp.smiles_column)
        elif self.test:
            df = df_from_csv(self.inp.test_file, self.inp.include_3d, self.inp.ff_3d,
                             self.inp.smiles_column)
        else:
            df = df_from_csv(self.inp.input_file, self.inp.include_3d, self.inp.ff_3d,
                             self.inp.smiles_column)
        print(f"We have loaded a database with length {len(df.index)}!")
        return df

    def get_rdmol(self) -> List[Mol]:
        """
        Create RDKit objects for all molecules in the database.
        """
        if self.inp.ff_3d and "RDMol" not in self.df.columns:
            # Geometry from a force field. With an RDMol column the geometry was supplied
            # (prediction with xyz for a model trained this way) and is used as it is.
            mols = []
            for i in self.df.index:
                # Get SMILES from appropriate column
                if self.inp.smiles_column in self.df.keys():
                    smi = self.df[self.inp.smiles_column][i]
                elif "smiles" in self.df.keys():
                    smi = self.df["smiles"][i]
                elif "SMILES" in self.df.keys():
                    smi = self.df["SMILES"][i]
                elif "isosmiles" in self.df.keys():
                    smi = self.df["isosmiles"][i]
                else:
                    raise KeyError("No smiles column found!")

                # Create and optimize 3D molecule
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    self._skip(smi, "SMILES cannot be parsed")
                    self.df = self.df.drop(i)
                    continue
                if not self.inp.no_hydrogens:
                    m = Chem.AddHs(m)
                if m is None:
                    self._skip(smi, "hydrogens cannot be added")
                    self.df = self.df.drop(i)
                    continue
                try:
                    AllChem.EmbedMolecule(m, randomSeed=0xf00d)
                    AllChem.MMFFOptimizeMolecule(m)
                    m.GetConformer(0).GetPositions()
                    mols.append(m)
                except ValueError as e:
                    self._skip(smi, f"3D embedding failed: {e}")
                    self.df = self.df.drop(i)

            return mols

        elif self.inp.no_hydrogens:
            mols = []
            pt = periodic_table()
            inv_pt = {v: k for k, v in pt.items()}

            for i in self.df.index:
                xyz_lines = self.df["xyz"][i].split("\n")[2:]
                xyz_lines = [line.split(" ") for line in xyz_lines]
                clean_lines = []
                for j in xyz_lines:
                    g = [x for x in j if x]
                    clean_lines.append(g)
                coords = [x[1:] for x in clean_lines]
                coords = np.asarray(coords).astype(np.float64)
                atoms = [x[0] for x in clean_lines]
                m = Chem.MolFromSmiles(self.df["smiles"][i])
                try:
                    AllChem.EmbedMolecule(m)
                    c1 = m.GetConformer()
                    for k in range(m.GetNumAtoms()):
                        x, y, z = coords[k]
                        c1.SetAtomPosition(k, Point3D(x, y, z))
                        atom = m.GetAtomWithIdx(k)
                        an = inv_pt.get(atoms[k])
                        atom.SetAtomicNum(an)
                    mols.append(m)
                except ValueError as e:
                    self._skip(self.df['smiles'][i], f"3D embedding failed: {e}")
                    self.df = self.df.drop(i)
                except IndexError as e:
                    self._skip(self.df['smiles'][i], f"atoms do not match the xyz block: {e}")
                    self.df = self.df.drop(i)

            return mols

        elif not self.inp.include_3d:
            mols = []
            if self.inp.smiles_column in self.df.keys() and self.inp.smiles_column != "smiles":
                key_value = self.inp.smiles_column
                self.df["smiles"] = self.df[self.inp.smiles_column].tolist()
            elif "isosmiles" in self.df.keys():
                key_value = "isosmiles"
                self.df["smiles"] = self.df["isosmiles"].tolist()
            elif "SMILES" in self.df.keys():
                key_value = "SMILES"
                self.df["smiles"] = self.df["SMILES"].tolist()
            else:
                key_value = "smiles"

            for i in self.df.index:
                mol = Chem.MolFromSmiles(self.df[key_value][i])

                if mol is None:
                    self._skip(self.df[key_value][i], "SMILES cannot be parsed")
                    self.df = self.df.drop(i)
                    continue

                if not self.inp.no_hydrogens:
                    mol = Chem.AddHs(mol)

                if self.inp.fingerprint is None and mol.GetNumBonds() >= 120:
                    self._skip(self.df[key_value][i],
                               f"{mol.GetNumBonds()} bonds, graph models take fewer than 120")
                    self.df = self.df.drop(i)
                    continue
                else:
                    mols.append(mol)

            self.df["RDMol"] = mols
            return mols
        else:
            return self.df["RDMol"].to_list()

    def get_smiles(self) -> npt.NDArray[np.str_]:
        """
        Read all SMILES in the database.
        """
        try:
            return self.df["smiles"].to_numpy()
        except KeyError:
            if self.inp.smiles_column in list(self.df.keys()):
                self.df = self.df.rename(columns={self.inp.smiles_column: "smiles"})
                return self.df["smiles"].to_numpy()
            elif "isosmiles" in list(self.df.keys()):
                self.df = self.df.rename(columns={"isosmiles": "smiles"})
                return self.df["smiles"].to_numpy()
            elif "SMILES" in list(self.df.keys()):
                self.df = self.df.rename(columns={"SMILES": "smiles"})
                return self.df["smiles"].to_numpy()
            else:
                raise KeyError("No SMILES column detected!")

    def get_graphs(self) -> List[Mol3DGraph]:
        """
        Convert all RDKit molecules in the database to 3D molecular graphs.
        """
        idx = self.df.index
        mgs = np.empty(len(idx), dtype="object")

        for i in reversed(range(len(idx))):
            try:
                graph = Mol3DGraph(self.rdmol_list[i], self.smiles[i], self.inp)
                try:
                    mgs[i] = graph
                except AttributeError as e:
                    self._skip(self.smiles[i], f"graph cannot be built: {e}")
                    mgs = np.delete(mgs, i)
                    self.df = self.df.drop(idx[i])
                    self.smiles = self.df["smiles"].to_numpy()
                    self.rdmol_list = self.df["RDMol"].to_numpy()
            except (IndexError, NameError) as err:
                self._skip(self.smiles[i], f"graph cannot be built: {err}")
                mgs = np.delete(mgs, i)
                self.df = self.df.drop(idx[i])
                self.smiles = self.df["smiles"].to_numpy()
                self.rdmol_list = self.df["RDMol"].to_numpy()

        return list(mgs)

    def get_scaler(self) -> MinMaxScaler:
        """
        Create a new scaler object.
        """
        return MinMaxScaler(copy=False)

    def get_xs(self) -> Dict[str, torch.Tensor]:
        """
        Convert the Mol3DGraphs into PyTorch tensors.
        """
        return featurize_graphs(self.graphs)

    def get_outputs(self,
                    inputs: Union[None, InputArguments, TestInputArguments] = None) -> npt.NDArray[np.float64]:
        """
        Retrieve the output properties from the Pandas DataFrame.
        """
        if self.test:
            n = len(self.graphs) if self.graphs else len(self.x)
            return np.ones(n)

        if inputs is not None:
            self.inp = inputs

        if self.inp.save_dl:
            self.df = self.load_data()

        if self.inp.property == "sigma":
            sigma_objs = self.df["sigma"].to_list()
            sigma_values = np.array([sig.sigma for sig in sigma_objs])
            out = sigma_values
        else:
            if self.transfer:
                out = self.df[self.inp.transfer_property].to_numpy()
            else:
                out = self.df[self.inp.property].to_numpy()

        if self.inp.scaler is True and getattr(self.inp, "task_type", None) == "multiclass":
            # Class indices are labels, not quantities: scaling them to [0, 1] would merge the classes.
            logger.info("Multiclass task: target scaling is switched off")
            self.inp.scaler = False

        if self.inp.scaler is True:
            self.scaler = self.get_scaler()
            self.scaler.fit(out)
            outputs = self.scaler.transform(out)
            if self.inp.store_models:
                save_scaler_json(self.scaler, f"{self.inp.save_dir}/scaler.json")
        else:
            outputs = out

        return outputs

    def get_fingerprints(self) -> npt.NDArray[np.float32]:
        """
        Generate fingerprints for the molecules.
        """
        fingerprints = []
        if self.inp.fingerprint == "hdad":
            if not (self.inp.distances or self.inp.angles or self.inp.dihedrals):
                raise ValueError("GauL-HDAD needs at least one of distances, angles and dihedrals.")
            # The molecules carry their geometry already: read from the input (include_3d) or
            # generated in get_rdmol (ff_3d). It is not generated a second time here.
            if any(m.GetNumConformers() == 0 for m in self.rdmol_list):
                raise ValueError("GauL-HDAD needs 3D coordinates: give an xyz, molblock or mol2block column "
                                 "with include_3d (--3d), or generate them with ff_3d (--ff).")
            features = Featurizer(self.rdmol_list, "precalculated", self.inp)

            own_file = os.path.join(str(self.inp.save_dir), "gmm_dictionary.json")
            given_file = getattr(self.inp, "gmm_file", None)
            if given_file and str(given_file).endswith(".pickle"):
                given_file = str(given_file).replace(".pickle", ".json")

            if self.test or self.transfer:
                # A trained model is applied: use the mixtures it was trained with, never fit new
                # ones on the molecules to predict and never write into the model folder.
                found = [f for f in (own_file, given_file) if f and os.path.isfile(f)]
                if not found:
                    raise FileNotFoundError(f"No Gaussian mixtures for this GauL-HDAD model: {own_file} "
                                            f"does not exist. It is written at training time.")
                gmm_dict = load_gmm_dict_json(found[0])
            elif given_file and os.path.isfile(given_file):
                # Mixtures supplied by the user: keep a copy with the model, prediction needs them.
                gmm_dict = load_gmm_dict_json(given_file)
                if os.path.abspath(given_file) != os.path.abspath(own_file):
                    save_gmm_dict_json(gmm_dict, own_file)
            else:
                hist = Histograms(features.all_features, features.name_all_features, self.inp)
                geometry_dict = hist.histogram_dict
                gauss = Gaussian(self.inp)
                gauss.cluster(geometry_dict)
                gmm_dict = gauss.gmm_dict
            if not gmm_dict:
                raise ValueError("GauL-HDAD found no geometry feature that occurs more than 10 times "
                                 "in the data, so the fingerprint would be empty.")
            for molecule in features.molecules:
                fp = MolFeatureVector(molecule, gmm_dict, self.inp).vector
                fingerprints.append(fp)
        elif self.inp.fingerprint == "llm":
            return self._get_llm_embeddings()
        elif self.inp.fingerprint == "precomputed":
            return self._get_precomputed_features()
        else:
            for molecule in self.rdmol_list:
                if self.inp.fingerprint == "rdf":
                    fp = RDF(molecule).make_fingerprint(add_mfd=self.inp.mfd)
                elif self.inp.fingerprint == "maccs":
                    fp = MACCS(molecule).make_fingerprint()
                elif self.inp.fingerprint == "morgan":
                    fp = Morgan(molecule).make_fingerprint()
                else:
                    raise KeyError(f"Invalid fingerprint: {self.inp.fingerprint}! "
                                   f"Choose from rdf, maccs, morgan, hdad, llm")
                fingerprints.append(fp)

        return np.array(fingerprints).astype(np.float32)

    def _get_precomputed_features(self) -> npt.NDArray[np.float32]:
        """Look up a precomputed feature vector for each molecule.

        Reads an NPZ keyed by SMILES (`X` of shape (n_unique, dim), `smiles` array), e.g.
        text embeddings predicted by a distilled model. Molecules are matched on
        ``self.smiles``, which is aligned with the surviving rows whatever the SMILES
        column was called. Molecules missing from the NPZ (e.g. ones the distilled model
        could not featurise) are dropped and recorded as failed, like unparseable SMILES.
        """
        path = getattr(self.inp, "fingerprint_file", None)
        if not path:
            raise ValueError("--fingerprint precomputed requires --fingerprint_file <path.npz>")
        npz = np.load(path, allow_pickle=False)
        X_lookup = npz["X"]
        smi_to_idx = {s: i for i, s in enumerate(npz["smiles"].tolist())}

        keep = np.array([s in smi_to_idx for s in self.smiles], dtype=bool)
        if not keep.all():
            missing = self.smiles[~keep].tolist()
            logger.warning(f"precomputed: {len(missing)} molecule(s) not in {path}, dropped; "
                           f"first: {'; '.join(missing[:5])}")
            for smi in missing:
                smi = str(smi)
                self.failed_molecules.append(smi)
                self.failure_reasons[smi] = f"not in fingerprint file {path}"
            self.df = self.df[keep]
            self.smiles = self.smiles[keep]
            self.rdmol_list = self.rdmol_list[keep]
        if not keep.any():
            raise KeyError(f"None of the molecules is in fingerprint NPZ {path}")
        out = X_lookup[[smi_to_idx[s] for s in self.smiles]].astype(np.float32)
        logger.info(f"precomputed: built {out.shape} from {path}")
        return out

    def _get_llm_embeddings(self) -> npt.NDArray[np.float32]:
        """Encode LLM text descriptions into embedding vectors.

        Reads pre-generated text descriptions from the DataFrame and encodes
        them using a sentence transformer model. The descriptions must already
        be present in the DataFrame; chemperium does not generate them.

        Returns:
            Array of shape (n_molecules, embedding_dim) with text embeddings.

        Raises:
            KeyError: If the description column is not found in the DataFrame.
        """
        from chemperium.llm.encode import TextEncoder

        desc_col = self.inp.description_column
        if desc_col not in self.df.columns:
            raise KeyError(
                f"Column '{desc_col}' not found in DataFrame. "
                f"Add a column with one text description per molecule, "
                f"or set --description_column to the correct column name."
            )

        texts = self.df[desc_col].fillna("").tolist()
        encoder = TextEncoder(model_name=self.inp.text_encoder_model)
        embeddings = encoder.encode(texts, show_progress=True)
        logger.info(f"Encoded {len(texts)} text descriptions → shape {embeddings.shape}")
        return embeddings


def input_checker(save_dir: str, gaul: bool = False) -> None:
    """
    Check and create necessary directories for saving results.

    Creates the main save directory (including missing parent directories)
    and optionally creates subdirectories for GMM and histogram plots when
    using GauL-HDAD fingerprints.

    Args:
        save_dir (str): Path to the main save directory.
        gaul (bool, optional): Whether to create GauL-HDAD subdirectories.
            Defaults to False.

    Example:
        >>> input_checker("./results", gaul=True)
        GMM folder created
        Hist folder created
    """

    try:
        os.makedirs(save_dir)
    except FileExistsError:
        print("Folder already exists. Data in this folder will be overwritten.")

    if gaul:
        try:
            os.mkdir(str(save_dir + "/gmm"))
            print("GMM folder created")
        except FileExistsError:
            print("GMM folder already exists.")
        try:
            os.mkdir(str(save_dir + "/hist"))
            print("Hist folder created")
        except FileExistsError:
            print("Hist folder already exists.")


def split_dataset(num_data: int,
                  seed: int = 120897,
                  split_ratio: Tuple[float, float, float] = (0.8, 0.1, 0.1)) -> Tuple[npt.NDArray[np.int64],
                                                                                        npt.NDArray[np.int64],
                                                                                        npt.NDArray[np.int64],
                                                                                        npt.NDArray[np.int64]]:
    """
    Split dataset indices into training, validation, and test sets.

    Performs a random split of dataset indices according to the specified ratios.
    The function returns four arrays: train, validation, test, and model indices
    (where model indices = train + validation).

    Args:
        num_data (int): Total number of data points.
        seed (int, optional): Random seed for reproducibility. Defaults to 120897.
        split_ratio (Tuple[float, float, float], optional): Ratio for
            (train, validation, test) split. Must sum to 1.0. Defaults to (0.8, 0.1, 0.1).

    Returns:
        Tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
            - train_indices: Indices for training set
            - validation_indices: Indices for validation set
            - test_indices: Indices for test set
            - model_indices: Combined train + validation indices

    Example:
        >>> train, val, test, model = split_dataset(1000, seed=42, split_ratio=(0.7, 0.15, 0.15))
        >>> print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
        Train: 700, Val: 150, Test: 150
    """

    np.random.seed(seed)
    s = np.arange(num_data)
    np.random.shuffle(s)

    test_pct = split_ratio[-1]
    test_indices = s[:int(test_pct * num_data)]
    model_indices = s[int(test_pct * num_data):]

    train_pct = split_ratio[0] / (1 - test_pct)
    train_indices = model_indices[:int(train_pct * len(model_indices))]
    validation_indices = model_indices[int(train_pct * len(model_indices)):]

    return train_indices, validation_indices, test_indices, model_indices

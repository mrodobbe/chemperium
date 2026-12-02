"""3D molecules are built from the geometry, at training and at prediction time."""

import pandas as pd
import pytest
from rdkit import Chem

from chemperium.data.load_data import DataLoader
from chemperium.data.load_test_data import TestInputArguments, read_csv
from chemperium.data.parse_csv import df_from_csv, make_3d_mol

# ethanol with the hydrogens in between the heavy atoms: not the atom order of the SMILES "CCO"
ETHANOL = """9
ethanol
H   -1.23390  -0.91910   0.64870
C    1.21350  -0.23960  -0.03600
H    1.29790  -0.94280   0.80330
O   -1.24400  -0.29910  -0.09730
H    2.07410   0.43840   0.01240
C   -0.09900   0.53740   0.02900
H    1.27320  -0.81320  -0.96690
H   -0.14250   1.13090   0.95730
H   -0.16300   1.24310  -0.80610"""
ORDER = ["H", "C", "H", "O", "H", "C", "H", "H", "H"]

BENZENE = "12\n\n" + "\n".join([
    "C 1.3915 0.0000 0.0", "C 0.6958 1.2051 0.0", "C -0.6958 1.2051 0.0", "C -1.3915 0.0000 0.0",
    "C -0.6958 -1.2051 0.0", "C 0.6958 -1.2051 0.0", "H 2.4715 0.0000 0.0", "H 1.2358 2.1404 0.0",
    "H -1.2358 2.1404 0.0", "H -2.4715 0.0000 0.0", "H -1.2358 -2.1404 0.0", "H 1.2358 -2.1404 0.0"])


def test_make_3d_mol_keeps_atoms_and_finds_bonds():
    mol = make_3d_mol(ETHANOL, "CCO")
    assert [a.GetSymbol() for a in mol.GetAtoms()] == ORDER
    assert mol.GetNumBonds() == 8 and mol.GetNumConformers() == 1
    assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == "CCO"
    pos = mol.GetConformer().GetPositions()
    assert pos[3] == pytest.approx([-1.2440, -0.2991, -0.0973], abs=1e-4)


def test_make_3d_mol_takes_bond_orders_from_the_smiles():
    with_template = make_3d_mol(BENZENE, "c1ccccc1")
    assert all(a.GetIsAromatic() for a in with_template.GetAtoms() if a.GetSymbol() == "C")
    without = make_3d_mol(BENZENE)
    assert without.GetNumBonds() == 12 and not any(a.GetIsAromatic() for a in without.GetAtoms())
    # a SMILES that does not describe the geometry leaves the connectivity as it was found
    other = make_3d_mol(BENZENE, "CCO")
    assert other.GetNumBonds() == 12


def test_make_3d_mol_returns_none_for_an_unreadable_block():
    assert make_3d_mol("no geometry here", "CCO") is None


def test_training_table_with_xyz_column(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"smiles": ["CCO", "c1ccccc1"], "xyz": [ETHANOL, BENZENE], "y": [1.0, 2.0]}).to_csv(path, index=False)
    df = df_from_csv(str(path), include_3d=True)
    assert len(df) == 2
    assert [m.GetNumBonds() for m in df["RDMol"]] == [8, 12]
    assert [a.GetSymbol() for a in df["RDMol"][0].GetAtoms()] == ORDER


def test_prediction_input_is_built_like_training_input(tmp_path):
    """read_csv (prediction) and df_from_csv (training) give the same molecule and the same graph."""
    inp = TestInputArguments(dimension="3d")
    inp.cutoff = 3.0
    pred = read_csv(inp, smiles=["CCO"], xyz_list=[ETHANOL])
    assert len(pred) == 1 and [a.GetSymbol() for a in pred["RDMol"][0].GetAtoms()] == ORDER
    path = tmp_path / "data.csv"
    pd.DataFrame({"smiles": ["CCO"], "xyz": [ETHANOL], "y": [1.0]}).to_csv(path, index=False)
    train = df_from_csv(str(path), include_3d=True)
    assert Chem.MolToSmiles(pred["RDMol"][0]) == Chem.MolToSmiles(train["RDMol"][0])
    dl = DataLoader(input_pars=inp, transfer=False, test=True, df=pred)
    assert len(dl.graphs) == 1 and dl.graphs[0].num_atoms == 9 and not dl.failed_molecules


def test_unreadable_geometry_is_left_out_of_a_prediction():
    inp = TestInputArguments(dimension="3d")
    out = read_csv(inp, smiles=["CCO", "c1ccccc1"], xyz_list=["nothing", BENZENE])
    assert out["smiles"].tolist() == ["c1ccccc1"]


def test_pair_limit_of_3d_graphs_is_an_option():
    inp = TestInputArguments(dimension="3d")
    assert inp.max_bond_pairs == 250
    inp.cutoff = 3.0
    frame = read_csv(inp, smiles=["c1ccccc1"], xyz_list=[BENZENE])
    assert len(DataLoader(input_pars=inp, transfer=False, test=True, df=frame).graphs) == 1
    inp.max_bond_pairs = 10                               # benzene has more directed pairs within 3 angstrom
    small = DataLoader(input_pars=inp, transfer=False, test=True, df=read_csv(inp, smiles=["c1ccccc1"], xyz_list=[BENZENE]))
    assert len(small.graphs) == 0 and small.failed_molecules == ["c1ccccc1"]

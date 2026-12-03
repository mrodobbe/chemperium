"""Molecular representation extraction from pretrained MPNN models.

Provides the Representation class for extracting learned fingerprints
from intermediate layers of trained MPNN models for transfer learning
and embedding-based approaches.
"""

from chemperium.data.load_test_data import load_models, TestInputArguments, read_csv
from chemperium.data.load_data import DataLoader
from chemperium.molecule.batch import create_data_loader
from chemperium.model.mpnn import get_activation
from typing import Union, List, Tuple, Literal, Optional
import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn


class Representation:
    """
    This class creates a learned fingerprint for organic molecules.

    The MPNN architecture has multiple extraction points:
        - 'readout': Molecular representation after readout (256-dim)
        - 'fc_0' to 'fc_N': After each fully connected layer (512-dim)
        - 'penultimate': The layer before the output (same as last fc layer)
        - 'all': Concatenate readout + all fc layers

    Supports both 2D and 3D molecular representations. For 3D mode, XYZ
    coordinates must be provided when calling predict().
    """

    def __init__(self,
                 data_location: Union[str, None] = None,
                 dimension: Literal['2d', '3d'] = '2d',
                 layer: Literal['readout', 'penultimate', 'all'] = 'readout',
                 fc_layer_index: Optional[int] = None):
        """
        Initialize the Representation extractor.

        Args:
            data_location: Path to model files. If None, uses default location.
            dimension: Model dimension mode. Use '2d' for 2D molecular graph only
                (default), or '3d' for 3D geometry with RDF and MFD features
                (requires xyz coordinates in predict).
            layer: Which layer to extract. Options are 'readout' for output of
                readout layer (256-dim, default), 'penultimate' for output of
                last FC layer before prediction (512-dim), or 'all' to
                concatenate all layers for rich representation.
            fc_layer_index: If set, extract output of specific FC layer
                (0-indexed). Overrides the layer parameter.
        """
        self.dimension = dimension
        self.inputs = TestInputArguments(dimension)
        self.layer = layer
        self.fc_layer_index = fc_layer_index

        self.inputs.property = ['Tb', 'cP', 'cT', 'cV', 'cTb',
                                'Area', 'sig1', 'sig2', 'sig3',
                                'sig4', 'sig5', 'sig6', 'E_vdw',
                                'av_dE', 'E_diel', 'E_ring', 'Volume',
                                'area_n', 'area_p', 'mu_gas',
                                'Hb_acc1', 'Hb_acc2', 'Hb_acc3', 'Hb_acc4', 'Hb_acc5',
                                'Hb_don1', 'Hb_don2', 'Hb_don3', 'Hb_don4', 'Hb_don5',
                                'charge_n', 'charge_p', 'log(KOC)', 'logP(BB)',
                                'Abraham_A', 'Abraham_B', 'Abraham_E', 'Abraham_S', 'Abraham_Vx',
                                'logS(Water)', 'Hsolv(Water)', 'logP(CS2-Water)', 'logP(Gas-Water)',
                                'logK(Cell-Water)', 'logP(CCl4-Water)', 'logP(Et2O-Water)',
                                'logP(PGDP-Water)', 'logP(Skin-Water)', 'Percent-IntAbsorb',
                                'logP(CHCl3-Water)', 'logP(CH2Cl2-Water)', 'logP(Hexane-Water)',
                                'logP(Acetone-Water)', 'logP(Benzene-Water)', 'logP(Heptane-Water)',
                                'logP(Toluene-Water)', 'logP(OliveOil-Water)', 'logP(Isooctane-Water)',
                                'logP(Hexadecane-Water)', 'logP(Cyclohexane-Water)', 'logP(Octanol-dry-Water)',
                                'logP(Octanol-wet-Water)', 'logP(OleylAlcohol-Water)']

        self.inputs.ensemble = False
        if data_location is None:
            self.inputs.save_dir = self.inputs.dir + f"/cosmo/2d"
        else:
            self.inputs.save_dir = data_location
        self.models, self.scaler = load_models(self.inputs)

        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Get model info for documentation
        model = self.models[0]
        self.num_fc_layers = len(model.fc_layers)
        self.representation_size = model.readout.hidden_size  # typically 256
        self.hidden_size = model.fc_layers[0].out_features  # typically 512

    def _extract_representation(self,
                                model: nn.Module,
                                atom_features: torch.Tensor,
                                bond_features: torch.Tensor,
                                bond_pairs: torch.Tensor,
                                xyz: torch.Tensor,
                                bond_neighbors: torch.Tensor,
                                atom_neighbors: torch.Tensor,
                                atom_bond_neighbors: torch.Tensor,
                                mol_features: torch.Tensor) -> torch.Tensor:
        """
        Extract representation at the specified layer.

        The network flow is:
            bond_features -> [MessagePassing] -> bond_repr
            bond_repr + atom_features -> [Readout] -> h_readout (256-dim)
            h_readout -> [FC_0] -> h_fc0 (512-dim)
            h_fc0 -> [FC_1] -> h_fc1 (512-dim)
            ...
            h_fcN -> [Output] -> predictions
        """
        # Message passing
        bond_representations = model.message_passing(
            bond_features, bond_pairs, bond_neighbors, atom_neighbors, xyz
        )

        # Readout - this is the molecular representation
        h_readout = model.readout(bond_representations, atom_features, atom_bond_neighbors)

        # If only readout is needed, return here
        if self.layer == 'readout' and self.fc_layer_index is None:
            return h_readout

        # Process molecular features if model uses them
        x = h_readout
        if model.mfd:
            mx = get_activation(model.hidden_activation)(model.mol_fc(mol_features.squeeze(1)))
            x = torch.cat([x, mx], dim=1)

        # Collect representations at each layer for 'all' mode
        all_representations = [h_readout]

        # Pass through FC layers
        for i, fc in enumerate(model.fc_layers):
            x = fc(x)
            if model.batch_norms is not None:
                x = model.batch_norms[i](x)
            x = get_activation(model.hidden_activation)(x)
            if model.dropouts is not None:
                x = model.dropouts[i](x)

            all_representations.append(x)

            # If specific FC layer requested, return it
            if self.fc_layer_index is not None and i == self.fc_layer_index:
                return x
            if self.fc_layer_index is None and self.layer == f"fc_{i}":
                return x

        # Return based on layer selection
        if self.fc_layer_index is not None:
            raise ValueError(f"fc_layer_index {self.fc_layer_index} out of range. "
                             f"Model has {self.num_fc_layers} FC layers (0-{self.num_fc_layers - 1})")

        if self.layer == 'penultimate':
            return all_representations[-1]  # Last FC layer output
        elif self.layer == 'all':
            return torch.cat(all_representations, dim=1)
        elif self.layer == 'readout':
            return h_readout
        else:
            raise ValueError(
                f"Unknown layer '{self.layer}'. Choose readout, penultimate, all or "
                f"fc_0 ... fc_{self.num_fc_layers - 1}."
            )

    def predict(self,
                smiles: Union[str, List[str]],
                xyz: Optional[Union[str, List[str]]] = None,
                layer: Optional[str] = None,
                fc_layer_index: Optional[int] = None) -> Tuple[npt.NDArray, npt.NDArray[np.float64]]:
        """
        Create a learned fingerprint from the specified hidden layer.

        Args:
            smiles: A SMILES or a list of SMILES of the target molecule(s).
            xyz: XYZ coordinates as string(s). Required for 3D mode. Each XYZ
                string should contain the full XYZ file content (atom count,
                title line, and coordinates).
            layer: Override instance layer setting. Options are 'readout',
                'penultimate', or 'all'.
            fc_layer_index: Override instance fc_layer_index setting.

        Returns:
            Tuple of (parsed_smiles, representations). parsed_smiles is an array
            of canonical SMILES. representations is an array of shape
            (n_molecules, representation_dim) where representation_dim is 256
            for 'readout', 512 for 'fc_X' or 'penultimate', or
            256 + 512 * num_fc_layers for 'all'.

        Raises:
            ValueError: If xyz is not provided in 3D mode.
        """
        # Validate xyz for 3D mode
        if self.dimension == '3d' and xyz is None:
            raise ValueError("XYZ coordinates are required for 3D representations. "
                             "Provide xyz parameter with coordinate strings.")

        # Temporarily override settings if provided
        original_layer = self.layer
        original_fc_idx = self.fc_layer_index

        if layer is not None:
            self.layer = layer
        if fc_layer_index is not None:
            self.fc_layer_index = fc_layer_index

        try:
            # Prepare smiles and xyz lists
            smiles_list = [smiles] if isinstance(smiles, str) else smiles
            xyz_list = None
            if xyz is not None:
                xyz_list = [xyz] if isinstance(xyz, str) else xyz
                if len(xyz_list) != len(smiles_list):
                    raise ValueError(f"Length mismatch: {len(smiles_list)} SMILES but {len(xyz_list)} XYZ coordinates")

            df_out = read_csv(self.inputs, smiles=smiles_list, xyz_list=xyz_list)

            dl_test = DataLoader(input_pars=self.inputs, transfer=False, test=True, df=df_out)
            dl_test.scaler = self.scaler

            # Get the model
            model = self.models[0]
            model.eval()
            try:
                model = model.to(self.device)
            except RuntimeError:
                model = model.to('cpu')

            # Create data loader
            data_loader = create_data_loader(dl_test.graphs, np.array([]),
                                             batch_size=self.inputs.batch_size, shuffle=False)

            all_representations = []

            with torch.no_grad():
                for batch in data_loader:
                    # MPNN batch
                    atom_features, bond_features, bond_pairs, xyz, bond_neighbors, \
                        atom_neighbors, atom_bond_neighbors, mol_features, _ = batch

                    # Move to device
                    try:
                        atom_features = atom_features.to(self.device)
                        bond_features = bond_features.to(self.device)
                        bond_pairs = bond_pairs.to(self.device)
                        xyz = xyz.to(self.device)
                        bond_neighbors = bond_neighbors.to(self.device)
                        atom_neighbors = atom_neighbors.to(self.device)
                        atom_bond_neighbors = atom_bond_neighbors.to(self.device)
                        mol_features = mol_features.to(self.device)
                    except RuntimeError:
                        atom_features = atom_features.to('cpu')
                        bond_features = bond_features.to('cpu')
                        bond_pairs = bond_pairs.to('cpu')
                        xyz = xyz.to('cpu')
                        bond_neighbors = bond_neighbors.to('cpu')
                        atom_neighbors = atom_neighbors.to('cpu')
                        atom_bond_neighbors = atom_bond_neighbors.to('cpu')
                        mol_features = mol_features.to('cpu')

                    # Extract representation at specified layer
                    representation = self._extract_representation(
                        model, atom_features, bond_features, bond_pairs, xyz,
                        bond_neighbors, atom_neighbors, atom_bond_neighbors, mol_features
                    )

                    all_representations.append(representation.cpu().numpy())

            # Concatenate all representations
            test_predictions = np.concatenate(all_representations, axis=0).astype(np.float64)

            return dl_test.smiles, test_predictions

        finally:
            # Restore original settings
            self.layer = original_layer
            self.fc_layer_index = original_fc_idx

    def get_embeddings(self,
                       smiles: Union[str, List[str]],
                       xyz: Optional[Union[str, List[str]]] = None) -> npt.NDArray[np.float64]:
        """
        Get molecular embeddings (convenience wrapper for predict).

        Args:
            smiles: A SMILES or a list of SMILES of the target molecule(s)
            xyz: XYZ coordinates as string(s). Required for 3D mode.

        Returns:
            Array of shape (n_molecules, representation_dim) with embeddings.

        Example:
            >>> rep = Representation("/path/to/model", dimension="2d")
            >>> embeddings = rep.get_embeddings(["CCO", "CC(=O)O"])

            >>> rep_3d = Representation("/path/to/3d_model", dimension="3d")
            >>> embeddings = rep_3d.get_embeddings(smiles_list, xyz=xyz_list)
        """
        _, embeddings = self.predict(smiles, xyz=xyz)
        return embeddings

    def get_layer_info(self) -> dict:
        """
        Get information about available layers and their dimensions.

        Returns:
            Dictionary with layer names and their output dimensions.
        """
        info = {
            'dimension': self.dimension,
            'readout': self.representation_size,
            'num_fc_layers': self.num_fc_layers,
        }

        for i in range(self.num_fc_layers):
            info[f'fc_{i}'] = self.hidden_size

        info['penultimate'] = self.hidden_size
        info['all'] = self.representation_size + self.hidden_size * self.num_fc_layers

        return info

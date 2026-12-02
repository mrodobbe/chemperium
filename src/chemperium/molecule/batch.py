"""Batch processing utilities for MPNN data.

Provides custom collation functions, Dataset classes, and DataLoader
creation utilities for handling variable-sized molecular graphs in PyTorch.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from chemperium.molecule.graph import Mol3DGraph


def collate_mpnn_batch(batch: List[Tuple[torch.Tensor, ...]]) -> Tuple[torch.Tensor, ...]:
    """
    Custom collate function for batching MPNN data.

    Handles variable-sized molecular graphs by padding to the maximum size
    in the batch. Uses -1 as padding value for neighbor indices.

    Args:
        batch: List of tuples containing graph data for each molecule.

    Returns:
        Tuple of padded tensors ready for batch processing.
    """

    # Unpack the batch
    (atom_features_list, bond_features_list, bond_pairs_list, xyz_list,
     bond_neighbors_list, atom_neighbors_list, atom_bond_neighbors_list,
     mol_features_list, y_list) = zip(*batch)
    
    # Get batch size
    batch_size = len(atom_features_list)
    
    # Find maximum sizes in batch
    max_atoms = max(af.shape[0] for af in atom_features_list)
    max_bonds = max(bf.shape[0] for bf in bond_features_list)
    max_bond_neighbors = max(bn.shape[1] if len(bn.shape) > 1 else 0 for bn in bond_neighbors_list)
    max_atom_neighbors = max(an.shape[1] if len(an.shape) > 1 else 0 for an in atom_neighbors_list)
    max_atom_bond_neighbors = max(abn.shape[1] if len(abn.shape) > 1 else 0 for abn in atom_bond_neighbors_list)
    
    # Get feature dimensions
    atom_feat_dim = atom_features_list[0].shape[1]
    bond_feat_dim = bond_features_list[0].shape[1]
    mol_feat_dim = mol_features_list[0].shape[1]
    
    # Initialize padded tensors
    atom_features = torch.zeros(batch_size, max_atoms, atom_feat_dim)
    bond_features = torch.zeros(batch_size, max_bonds, bond_feat_dim)
    bond_pairs = torch.full((batch_size, max_bonds, 2), -1, dtype=torch.long)
    xyz = torch.zeros(batch_size, max_atoms, 3)
    bond_neighbors = torch.full((batch_size, max_bonds, max_bond_neighbors), -1, dtype=torch.long)
    atom_neighbors = torch.full((batch_size, max_atoms, max_atom_neighbors), -1, dtype=torch.long)
    atom_bond_neighbors = torch.full((batch_size, max_atoms, max_atom_bond_neighbors), -1, dtype=torch.long)
    mol_features = torch.zeros(batch_size, 1, mol_feat_dim)
    
    # Fill in the data
    for i in range(batch_size):
        # Atom features
        n_atoms = atom_features_list[i].shape[0]
        atom_features[i, :n_atoms] = atom_features_list[i]
        
        # Bond features
        n_bonds = bond_features_list[i].shape[0]
        bond_features[i, :n_bonds] = bond_features_list[i]
        
        # Bond pairs
        bond_pairs[i, :n_bonds] = bond_pairs_list[i]
        
        # XYZ coordinates
        xyz[i, :n_atoms] = xyz_list[i]
        
        # Bond neighbors
        bn = bond_neighbors_list[i]
        if len(bn.shape) > 1:
            n_bn = min(bn.shape[1], max_bond_neighbors)
            bond_neighbors[i, :bn.shape[0], :n_bn] = bn[:, :n_bn]
        
        # Atom neighbors
        an = atom_neighbors_list[i]
        if len(an.shape) > 1:
            n_an = min(an.shape[1], max_atom_neighbors)
            atom_neighbors[i, :an.shape[0], :n_an] = an[:, :n_an]
            
        # Atom bond neighbors
        abn = atom_bond_neighbors_list[i]
        if len(abn.shape) > 1:
            n_abn = min(abn.shape[1], max_atom_bond_neighbors)
            atom_bond_neighbors[i, :abn.shape[0], :n_abn] = abn[:, :n_abn]
            
        # Molecular features
        mol_features[i] = mol_features_list[i]
    
    # Stack targets
    if y_list[0] is not None:
        try:
            y = torch.stack(y_list)
        except TypeError:
            y = np.array([])
    else:
        y = None
        
    return (atom_features, bond_features, bond_pairs, xyz,
            bond_neighbors, atom_neighbors, atom_bond_neighbors,
            mol_features, y)


class MPNNDataset(Dataset):
    """
    PyTorch Dataset for MPNN molecular data.

    Handles both graph-based MPNN data and fingerprint data for FFN models.
    Provides automatic padding and conversion to tensors.

    Args:
        mol_graphs (List[Mol3DGraph], optional): List of molecular graphs.
        y (np.ndarray, optional): Target values. Defaults to empty array.
        fingerprints (np.ndarray, optional): Pre-computed fingerprints for FFN.

    Example:
        >>> dataset = MPNNDataset(mol_graphs, targets)
        >>> dataloader = DataLoader(dataset, batch_size=32, collate_fn=collate_mpnn_batch)
    """
    
    def __init__(self, mol_graphs: List[Mol3DGraph], y: Optional[np.ndarray] = np.array([]),
                 fingerprints: Optional[np.ndarray] = None):
        """
        Initialize MPNN Dataset.
        
        Args:
            mol_graphs: List of Mol3DGraph objects (or None if using fingerprints)
            y: Target values
            fingerprints: Pre-computed fingerprints (if not using graphs)
        """
        self.mol_graphs = mol_graphs
        self.y = y
        self.fingerprints = fingerprints
        self.use_fingerprints = fingerprints is not None
        
    def __len__(self):
        if self.use_fingerprints:
            return len(self.fingerprints)
        return len(self.mol_graphs)
    
    def __getitem__(self, idx):
        """
        Get a single sample from the dataset.

        Returns:
            For MPNN: Tuple of (atom_features, bond_features, bond_pairs, xyz,
                               bond_neighbors, atom_neighbors, atom_bond_neighbors,
                               mol_features, y)
            For FFN: Tuple of (fingerprint, y)
        """

        if self.use_fingerprints:
            # Return fingerprint and target
            x = torch.tensor(self.fingerprints[idx], dtype=torch.float32)
            
            if self.y is not None and len(self.y) > 0:
                y = torch.tensor(self.y[idx], dtype=torch.float32)
            else:
                y = np.array([])

            return x, y
        else:
            # Return graph features and target
            graph = self.mol_graphs[idx]
            
            # Convert numpy arrays to tensors
            atom_features = torch.tensor(graph.atom_features, dtype=torch.float32)
            bond_features = torch.tensor(graph.bond_representations, dtype=torch.float32)
            bond_pairs = torch.tensor(graph.bond_pairs, dtype=torch.long)
            xyz = torch.tensor(graph.xyz, dtype=torch.float32)
            
            # Handle neighbor lists which are lists of numpy arrays
            bond_neighbors = self._convert_neighbor_list(graph.bond_neighbors)
            atom_neighbors = self._convert_neighbor_list(graph.atom_neighbors)
            atom_bond_neighbors = self._convert_neighbor_list(graph.atom_bond_neighbors)
            
            mol_features = torch.tensor(graph.mol_features, dtype=torch.float32)
            
            # Pad neighbor lists to fixed size
            bond_neighbors = self._pad_neighbors(bond_neighbors, 8)
            atom_neighbors = self._pad_neighbors(atom_neighbors, 8)
            atom_bond_neighbors = self._pad_neighbors(atom_bond_neighbors, 8)
            
            if self.y is not None and len(self.y) > 0:
                y = torch.tensor(self.y[idx], dtype=torch.float32)
            else:
                y = np.array([])
                
            return (atom_features, bond_features, bond_pairs, xyz,
                    bond_neighbors, atom_neighbors, atom_bond_neighbors,
                    mol_features, y)
    
    def _convert_neighbor_list(self, neighbors: List) -> List:
        """
        Convert neighbor lists from numpy arrays to regular lists.

        Args:
            neighbors (List): List of neighbor arrays (numpy or list).

        Returns:
            List: List of Python lists containing neighbor indices.
        """
        converted = []
        for neighbor_array in neighbors:
            if isinstance(neighbor_array, np.ndarray):
                converted.append(neighbor_array.tolist())
            elif isinstance(neighbor_array, list):
                converted.append(neighbor_array)
            else:
                converted.append([])
        return converted
    
    def _pad_neighbors(self, neighbors: Any, max_neighbors: int) -> torch.Tensor:
        """
        Pad neighbor lists to fixed size for batching.

        Args:
            neighbors: Neighbor lists as numpy array, list, or tensor.
            max_neighbors (int): Maximum number of neighbors to pad to.

        Returns:
            torch.Tensor: Padded tensor with -1 indicating no neighbor.
        """
        # Handle numpy object arrays from the original data structure
        if isinstance(neighbors, np.ndarray) and neighbors.dtype == object:
            padded = []
            for neighbor_list in neighbors:
                if isinstance(neighbor_list, (list, np.ndarray)):
                    n_list = list(neighbor_list) if isinstance(neighbor_list, np.ndarray) else neighbor_list
                    # Pad with -1 (indicating no neighbor)
                    if len(n_list) < max_neighbors:
                        n_list.extend([-1] * (max_neighbors - len(n_list)))
                    padded.append(n_list[:max_neighbors])
                else:
                    padded.append([-1] * max_neighbors)
            return torch.tensor(padded, dtype=torch.long)
        elif isinstance(neighbors, list):
            padded = []
            for neighbor_list in neighbors:
                if isinstance(neighbor_list, (list, np.ndarray)):
                    n_list = list(neighbor_list) if isinstance(neighbor_list, np.ndarray) else neighbor_list
                    if len(n_list) < max_neighbors:
                        n_list.extend([-1] * (max_neighbors - len(n_list)))
                    padded.append(n_list[:max_neighbors])
                else:
                    padded.append([-1] * max_neighbors)
            return torch.tensor(padded, dtype=torch.long)
        else:
            # Already a tensor
            return neighbors


def convert_ragged_to_lists(ragged_data: Tuple) -> Tuple[List[np.ndarray], ...]:
    """
    Convert TensorFlow RaggedTensor data to lists of numpy arrays.

    Compatibility function for migrating from TensorFlow to PyTorch.

    Args:
        ragged_data: Tuple of TensorFlow tensors or RaggedTensors.

    Returns:
        Tuple of lists containing numpy arrays.
    """

    converted = []
    for data in ragged_data:
        if hasattr(data, 'numpy'):  # TensorFlow tensor
            # Convert each row to numpy
            if hasattr(data, 'to_list'):
                # RaggedTensor
                list_data = []
                for i in range(len(data)):
                    list_data.append(data[i].numpy())
                converted.append(list_data)
            else:
                # Regular tensor
                converted.append([row for row in data.numpy()])
        else:
            # Already numpy or list
            converted.append(data)
    return tuple(converted)


def create_data_loader(mol_graphs: Optional[List[Mol3DGraph]] = None,
                       y: Optional[np.ndarray] = np.array([]),
                       fingerprints: Optional[np.ndarray] = None,
                       batch_size: int = 32,
                       shuffle: bool = False,
                       num_workers: int = 0,
                       ragged_tensors: Optional[Tuple] = None) -> DataLoader:
    """
    Create a PyTorch DataLoader for molecular data.

    Factory function that handles both MPNN graph data and fingerprint data,
    with appropriate collate functions.

    Args:
        mol_graphs (Optional[List[Mol3DGraph]]): Molecular graphs for MPNN.
        y (Optional[np.ndarray]): Target values.
        fingerprints (Optional[np.ndarray]): Fingerprints for FFN.
        batch_size (int): Batch size. Defaults to 32.
        shuffle (bool): Whether to shuffle data. Defaults to False.
        num_workers (int): Number of data loading workers. Defaults to 0.
        ragged_tensors (Optional[Tuple]): Legacy TensorFlow format support.

    Returns:
        DataLoader: Configured PyTorch DataLoader.

    Example:
        >>> # For MPNN
        >>> loader = create_data_loader(graphs, targets, batch_size=64, shuffle=True)
        >>> # For FFN
        >>> loader = create_data_loader(fingerprints=fps, y=targets, batch_size=128)
    """

    # Handle ragged tensor input from existing DataLoader
    if ragged_tensors is not None and mol_graphs is None:
        # Convert ragged tensors to mol_graphs format
        # This is a compatibility layer
        all_atom_features, all_bond_features, all_bond_pairs, xyz, \
        all_bond_neighbors, all_atom_neighbors, all_atom_bond_neighbors, \
        all_mol_features = convert_ragged_to_lists(ragged_tensors)
        
        # Create mock mol_graphs for compatibility
        mol_graphs = []
        for i in range(len(all_atom_features)):
            graph = type('MockGraph', (), {})()
            graph.atom_features = all_atom_features[i]
            graph.bond_representations = all_bond_features[i]
            graph.bond_pairs = all_bond_pairs[i]
            graph.xyz = xyz[i]
            graph.bond_neighbors = all_bond_neighbors[i]
            graph.atom_neighbors = all_atom_neighbors[i]
            graph.atom_bond_neighbors = all_atom_bond_neighbors[i]
            graph.mol_features = all_mol_features[i]
            mol_graphs.append(graph)
    
    dataset = MPNNDataset(mol_graphs, y, fingerprints)

    if fingerprints is not None:
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                         num_workers=num_workers)
    else:
        # Custom collate for graphs
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                         num_workers=num_workers, collate_fn=collate_mpnn_batch)


def featurize_graphs(mol_graphs: List[Mol3DGraph]) -> Tuple[List[np.ndarray], ...]:
    """
    Extract features from molecular graphs into separate arrays.

    Compatibility function that converts Mol3DGraph objects into the tuple
    format expected by legacy code.

    Args:
        mol_graphs (List[Mol3DGraph]): List of molecular graph objects.

    Returns:
        Tuple containing lists of:
            - atom_features
            - bond_features
            - bond_pairs
            - xyz coordinates
            - bond_neighbors
            - atom_neighbors
            - atom_bond_neighbors
            - molecular_features
    """

    all_atom_features = []
    all_bond_features = []
    all_bond_pairs = []
    xyz = []
    bond_neighbors = []
    atom_neighbors = []
    atom_bond_neighbors = []
    all_mol_features = []
    
    for graph in mol_graphs:
        all_atom_features.append(graph.atom_features)
        all_bond_features.append(graph.bond_representations)
        all_bond_pairs.append(graph.bond_pairs)
        xyz.append(graph.xyz)
        bond_neighbors.append(graph.bond_neighbors)
        atom_neighbors.append(graph.atom_neighbors)
        atom_bond_neighbors.append(graph.atom_bond_neighbors)
        all_mol_features.append(graph.mol_features)
    
    return (all_atom_features, all_bond_features, all_bond_pairs,
            xyz, bond_neighbors, atom_neighbors, atom_bond_neighbors,
            all_mol_features)

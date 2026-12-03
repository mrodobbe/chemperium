"""Message Passing Neural Network (MPNN) for molecular property prediction.

Provides MPNN architecture with 3D-aware message passing, configurable
depth, and flexible readout options for predicting molecular properties.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any


class BondInputFeatures(nn.Module):
    """
    Initial bond feature transformation layer.

    Transforms raw bond features into hidden representations for message passing.
    """

    def __init__(self, bond_dim: int, hidden_size: int = 64, message_activation: str = "leaky_relu"):
        """Initialize the bond input feature transformation layer.

        Args:
            bond_dim: Dimension of raw bond feature vectors.
            hidden_size: Size of the hidden bond representation. Defaults to 64.
            message_activation: Activation function used on the projected bond
                features. Defaults to ``"leaky_relu"``.
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.message_activation = message_activation

        self.W_ib = nn.Linear(bond_dim, hidden_size, bias=True)
        
    def forward(self, bond_representations: torch.Tensor) -> torch.Tensor:
        """
        Transform bond features.

        Args:
            bond_representations (torch.Tensor): Raw bond features
                of shape (batch, n_bonds, bond_dim).

        Returns:
            torch.Tensor: Transformed features of shape (batch, n_bonds, hidden_size).
        """

        bond_inputs = self.W_ib(bond_representations)
        bond_inputs = get_activation(self.message_activation)(bond_inputs)
        return bond_inputs


class DirectedEdgeMessage(nn.Module):
    """
    Directed edge message aggregation for MPNN.

    Aggregates messages from neighboring bonds, optionally weighted by
    inverse distances for 3D-aware message passing.
    """

    def __init__(self, hidden_size: int = 64, include_3d: bool = True, mean_readout: bool = False):
        """Initialize the directed-edge message aggregation step.

        Args:
            hidden_size: Hidden size of bond messages. Defaults to 64.
            include_3d: If ``True``, weight messages by inverse interatomic
                distance for 3D-aware message passing. Defaults to ``True``.
            mean_readout: Reserved for downstream readout configuration; does
                not change the local aggregation here. Defaults to ``False``.
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.include_3d = include_3d
        self.mean_readout = mean_readout
        
    def forward(self, bond_representations: torch.Tensor, bond_pairs: torch.Tensor, 
                bond_neighbors: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
        """
        Aggregate messages from neighboring bonds.

        Args:
            bond_representations (torch.Tensor): Bond hidden states
                of shape (batch, n_bonds, hidden_size).
            bond_pairs (torch.Tensor): Bond connectivity
                of shape (batch, n_bonds, 2).
            bond_neighbors (torch.Tensor): Neighbor indices
                of shape (batch, n_bonds, max_neighbors).
            xyz (torch.Tensor): Atomic coordinates
                of shape (batch, n_atoms, 3).

        Returns:
            torch.Tensor: Aggregated messages of shape (batch, n_bonds, hidden_size).
        """

        # Calculate distance weights if 3D is included
        if self.include_3d:
            distances = self.get_distance_weight(xyz, bond_pairs)
            weighted_bond_r = distances.unsqueeze(-1) * bond_representations
        else:
            weighted_bond_r = bond_representations
        
        # Gather neighbor features
        # Handle variable number of neighbors with padding
        batch_size = weighted_bond_r.shape[0]
        max_bonds = weighted_bond_r.shape[1]
        max_neighbors = bond_neighbors.shape[2]
        hidden_size = weighted_bond_r.shape[2]
        
        # Create indices for gathering
        batch_indices = torch.arange(batch_size, device=bond_neighbors.device).view(-1, 1, 1, 1)
        batch_indices = batch_indices.expand(-1, max_bonds, max_neighbors, hidden_size)
        
        # Mask for valid neighbors (assuming -1 is padding)
        valid_mask = bond_neighbors >= 0
        safe_neighbors = bond_neighbors.clone()
        safe_neighbors[~valid_mask] = 0
        
        # Expand bond indices for gathering
        bond_indices = safe_neighbors.unsqueeze(-1).expand(-1, -1, -1, hidden_size)
        
        # Gather neighbor features using advanced indexing
        neighbor_features = torch.gather(weighted_bond_r.unsqueeze(2).expand(-1, -1, max_neighbors, -1), 
                                       1, bond_indices)
        neighbor_features = neighbor_features * valid_mask.unsqueeze(-1).float()
        
        # Aggregate (sum or mean)
        if self.mean_readout:
            # Count valid neighbors for mean
            valid_counts = valid_mask.sum(dim=-1, keepdim=True).float()
            valid_counts = torch.clamp(valid_counts, min=1.0)  # Avoid division by zero
            message = neighbor_features.sum(dim=2) / valid_counts
        else:
            message = neighbor_features.sum(dim=2)
            
        return message
    
    def get_distance_weight(self, xyz: torch.Tensor, bond_pairs: torch.Tensor) -> torch.Tensor:
        """
        Calculate inverse distance weights for bonds.

        Args:
            xyz (torch.Tensor): Atomic coordinates.
            bond_pairs (torch.Tensor): Bond atom indices.

        Returns:
            torch.Tensor: Inverse distances of shape (batch, n_bonds).
        """

        # Extract coordinates for bond pairs
        batch_indices = torch.arange(xyz.shape[0], device=xyz.device).view(-1, 1, 1)
        batch_indices = batch_indices.expand(-1, bond_pairs.shape[1], 2)
        
        # Gather coordinates
        coords = xyz[batch_indices, bond_pairs]
        
        # Calculate distances
        diff = coords[:, :, 0, :] - coords[:, :, 1, :]
        distances_squared = (diff ** 2).sum(dim=-1)
        distances_inv = 1.0 / (distances_squared + 1e-10)  # Add small epsilon to avoid division by zero
        
        # Handle infinities
        distances_inv = torch.where(torch.isinf(distances_inv), torch.zeros_like(distances_inv), distances_inv)
        
        return distances_inv


class MessagePassing(nn.Module):
    """
    Core message passing module of the MPNN.

    Performs multiple rounds of message passing to propagate information
    through the molecular graph.
    """

    def __init__(self, bond_dim: int, hidden_size: int = 64, depth: int = 4,
                 include_3d: bool = True, mean_readout: bool = False,
                 message_activation: str = "leaky_relu"):
        """Initialize the message-passing stack.

        Args:
            bond_dim: Dimension of raw bond feature vectors.
            hidden_size: Hidden size used throughout message passing. Defaults
                to 64.
            depth: Number of message-passing iterations. Defaults to 4.
            include_3d: If ``True``, weight messages by inverse interatomic
                distance for 3D-aware message passing. Defaults to ``True``.
            mean_readout: Forwarded to :class:`DirectedEdgeMessage`. Defaults
                to ``False``.
            message_activation: Activation used inside the message and update
                steps. Defaults to ``"leaky_relu"``.
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.depth = depth
        self.include_3d = include_3d
        self.mean_readout = mean_readout
        self.message_activation = message_activation
        
        self.bond_input_step = BondInputFeatures(bond_dim, hidden_size, message_activation)
        self.edge_message_step = DirectedEdgeMessage(hidden_size, include_3d, mean_readout)
        
        self.W_m = nn.Linear(hidden_size, hidden_size)
        self.W_hm = nn.Linear(hidden_size, hidden_size)
        
    def forward(self, bond_features: torch.Tensor, bond_pairs: torch.Tensor,
                bond_neighbors: torch.Tensor, atom_neighbors: torch.Tensor,
                xyz: torch.Tensor) -> torch.Tensor:

        """
        Perform message passing on molecular graph.

        Args:
            bond_features (torch.Tensor): Initial bond features.
            bond_pairs (torch.Tensor): Bond connectivity.
            bond_neighbors (torch.Tensor): Bond neighbor indices.
            atom_neighbors (torch.Tensor): Atom neighbor indices.
            xyz (torch.Tensor): 3D coordinates.

        Returns:
            torch.Tensor: Final bond representations after message passing.
        """
        
        bond_representations = self.bond_input_step(bond_features)
        
        for _ in range(self.depth):
            bond_message = self.edge_message_step(bond_representations, bond_pairs, bond_neighbors, xyz)
            bond_message_x = get_activation(self.message_activation)(self.W_m(bond_message))
            
            updated_bond = bond_representations + bond_message_x
            bond_representations = get_activation(self.message_activation)(self.W_hm(updated_bond))
            
        return bond_representations


class Readout(nn.Module):
    """
    Readout layer to aggregate bond messages into atom representations.

    Combines bond messages with atomic features to create final
    molecular representation.
    """

    def __init__(self, bond_dim: int, atom_dim: int, hidden_size: int = 256,
                 mean_readout: bool = False, message_activation: str = "leaky_relu"):
        """Initialize the readout aggregation layer.

        Args:
            bond_dim: Hidden size of bond messages produced by message passing.
            atom_dim: Dimension of raw atomic features.
            hidden_size: Dimension of the molecular representation produced by
                the readout. Defaults to 256.
            mean_readout: If ``True``, aggregate atom embeddings via mean
                pooling; otherwise sum-pool. Defaults to ``False``.
            message_activation: Activation applied to the readout projection.
                Defaults to ``"leaky_relu"``.
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.mean_readout = mean_readout
        self.message_activation = message_activation

        self.cat_dim = bond_dim + atom_dim
        self.W_o = nn.Linear(self.cat_dim, hidden_size)
        
    def compute_atom_embeddings(self, bond_representations: torch.Tensor,
                                atomic_features: torch.Tensor,
                                atom_bond_neighbors: torch.Tensor
                                ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-atom embeddings without aggregation.

        Args:
            bond_representations: Bond hidden states (batch, n_bonds, hidden).
            atomic_features: Initial atomic features (batch, n_atoms, d_atoms).
            atom_bond_neighbors: Bonds connected to each atom (batch, n_atoms, max_neighbors).

        Returns:
            h_atoms: Per-atom embeddings (batch, n_atoms, hidden_size).
            atom_mask: Valid atom mask (batch, n_atoms), 1.0 for real atoms.
        """
        batch_size = atomic_features.shape[0]
        max_atoms = atomic_features.shape[1]
        max_neighbors = atom_bond_neighbors.shape[2]
        hidden_size = bond_representations.shape[2]

        # Handle padding
        valid_mask = atom_bond_neighbors >= 0
        safe_neighbors = atom_bond_neighbors.clone()
        safe_neighbors[~valid_mask] = 0

        # Create batch indices for gathering
        batch_indices = torch.arange(batch_size, device=atom_bond_neighbors.device).view(-1, 1, 1, 1)
        batch_indices = batch_indices.expand(-1, max_atoms, max_neighbors, hidden_size)

        # Expand neighbor indices
        neighbor_indices = safe_neighbors.unsqueeze(-1).expand(-1, -1, -1, hidden_size)

        # Gather neighbor features from bond representations
        # We need to gather from dimension 1 (bonds) of bond_representations
        atom_neighbor_features = torch.gather(
            bond_representations.unsqueeze(1).expand(-1, max_atoms, -1, -1),
            2,
            neighbor_indices
        )

        # Apply mask
        atom_neighbor_features = atom_neighbor_features * valid_mask.unsqueeze(-1).float()

        # Sum over neighbors
        atomic_messages = atom_neighbor_features.sum(dim=2)

        # Concatenate and transform
        cat_atomic_messages = torch.cat([atomic_features, atomic_messages], dim=2)
        h_atoms = get_activation(self.message_activation)(self.W_o(cat_atomic_messages))

        # Create mask for valid atoms (non-zero features)
        atom_mask = (atomic_features.sum(dim=-1) != 0).float()

        return h_atoms, atom_mask

    def aggregate(self, h_atoms: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
        """Aggregate atom embeddings into a molecular representation.

        Args:
            h_atoms: Per-atom embeddings (batch, n_atoms, hidden_size).
            atom_mask: Valid atom mask (batch, n_atoms), 1.0 for real atoms.

        Returns:
            torch.Tensor: Molecular representation (batch, hidden_size).
        """
        if self.mean_readout:
            valid_atoms = atom_mask.sum(dim=1, keepdim=True)
            valid_atoms = torch.clamp(valid_atoms, min=1.0)
            return (h_atoms * atom_mask.unsqueeze(-1)).sum(dim=1) / valid_atoms
        else:
            return (h_atoms * atom_mask.unsqueeze(-1)).sum(dim=1)

    def forward(self, bond_representations: torch.Tensor, atomic_features: torch.Tensor,
                atom_bond_neighbors: torch.Tensor) -> torch.Tensor:
        """Aggregate bond representations into molecular representation.

        Args:
            bond_representations: Bond hidden states from message passing.
            atomic_features: Initial atomic features.
            atom_bond_neighbors: Bonds connected to each atom.

        Returns:
            torch.Tensor: Molecular representation of shape (batch, hidden_size).
        """
        h_atoms, atom_mask = self.compute_atom_embeddings(
            bond_representations, atomic_features, atom_bond_neighbors)
        return self.aggregate(h_atoms, atom_mask)


class MPNN(nn.Module):
    """
    Message Passing Neural Network for molecular property prediction.

    Complete MPNN architecture combining message passing, readout, and
    prediction layers with optional 3D awareness and molecular features.

    Args:
        d_atoms (int): Dimension of atomic features.
        d_bonds (int): Dimension of bond features.
        d_out (int): Output dimension.
        hidden_message (int, optional): Hidden size for messages. Defaults to 64.
        depth (int, optional): Number of message passing steps. Defaults to 4.
        representation_size (int, optional): Size of molecular representation. Defaults to 256.
        hidden_size (int, optional): Hidden layer size. Defaults to 512.
        layers (int, optional): Number of output layers. Defaults to 5.
        include_3d (bool, optional): Use 3D coordinates. Defaults to True.
        mean_readout (bool, optional): Use mean vs sum aggregation. Defaults to False.
        mfd (bool, optional): Include molecular features. Defaults to False.
        mfd_size (int, optional): Molecular feature dimension. Defaults to 64.
        activation (str, optional): Output activation. Defaults to "linear".
        hidden_activation (str, optional): Hidden activation. Defaults to "LeakyReLU".
        message_activation (str, optional): Message activation. Defaults to "LeakyReLU".
        dropout (float, optional): Dropout rate. Defaults to 0.0.
        batch_normalization (bool, optional): Use batch norm. Defaults to False.
        l2_value (float, optional): L2 regularization. Defaults to 0.0.

    Example:
        >>> model = MPNN(
        ...     d_atoms=75,
        ...     d_bonds=12,
        ...     d_out=1,
        ...     hidden_message=64,
        ...     depth=5
        ... )
    """

    def __init__(self, d_atoms: int, d_bonds: int, d_out: int,
                 hidden_message: int = 64, depth: int = 4,
                 representation_size: int = 256, hidden_size: int = 512,
                 layers: int = 5, include_3d: bool = True,
                 mean_readout: bool = False, mfd: bool = False,
                 mfd_size: int = 64, activation: str = "linear",
                 hidden_activation: str = "LeakyReLU",
                 message_activation: str = "LeakyReLU",
                 dropout: float = 0.0, batch_normalization: bool = False,
                 l2_value: float = 0.0):
        """Initialize the MPNN architecture.

        See the class docstring for a description of each argument.
        """
        super().__init__()

        self.d_atoms = d_atoms
        self.d_bonds = d_bonds
        self.d_out = d_out
        self.mfd = mfd
        self.hidden_activation = hidden_activation
        self.activation = activation
        self.dropout_rate = dropout
        self.batch_normalization = batch_normalization
        self.l2_weight = l2_value
        
        # Message passing layers
        self.message_passing = MessagePassing(
            d_bonds, hidden_message, depth, include_3d, mean_readout, message_activation
        )
        
        # Readout layer
        self.readout = Readout(
            hidden_message, d_atoms, representation_size, mean_readout, message_activation
        )
        
        # Molecular features processing (if enabled)
        if mfd:
            self.mol_fc = nn.Linear(13, mfd_size)
            fc_input_size = representation_size + mfd_size
        else:
            fc_input_size = representation_size
            
        # Build fully connected layers
        self.fc_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList() if batch_normalization else None
        self.dropouts = nn.ModuleList() if dropout > 0 else None
        
        for i in range(layers):
            if i == 0:
                self.fc_layers.append(nn.Linear(fc_input_size, hidden_size))
            else:
                self.fc_layers.append(nn.Linear(hidden_size, hidden_size))
                
            if batch_normalization:
                self.batch_norms.append(nn.BatchNorm1d(hidden_size))
            if dropout > 0:
                self.dropouts.append(nn.Dropout(dropout))
                
        # Output layer
        self.output_layer = nn.Linear(hidden_size, d_out)
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Initialize weights with Xavier uniform and zero biases."""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
                
    def encode(self, atom_features: torch.Tensor, bond_features: torch.Tensor,
               bond_pairs: torch.Tensor, xyz: torch.Tensor,
               bond_neighbors: torch.Tensor, atom_neighbors: torch.Tensor,
               atom_bond_neighbors: torch.Tensor, molecular_features: torch.Tensor) -> torch.Tensor:
        """Encode a molecular graph into a fixed-size embedding.

        Runs message passing, readout, and optional molecular feature
        concatenation. Does **not** apply FC or output layers.

        Args:
            atom_features: Atomic features (batch, n_atoms, d_atoms).
            bond_features: Bond features (batch, n_bonds, d_bonds).
            bond_pairs: Bond connectivity (batch, n_bonds, 2).
            xyz: 3D coordinates (batch, n_atoms, 3).
            bond_neighbors: Bond adjacency (batch, n_bonds, max_neighbors).
            atom_neighbors: Atom adjacency (batch, n_atoms, max_neighbors).
            atom_bond_neighbors: Atom-bond adjacency (batch, n_atoms, max_neighbors).
            molecular_features: Molecular-level features (batch, 1, 13).

        Returns:
            torch.Tensor: Molecular embedding of shape
                (batch, representation_size) or
                (batch, representation_size + mfd_size) when mfd is enabled.
        """
        bond_representations = self.message_passing(
            bond_features, bond_pairs, bond_neighbors, atom_neighbors, xyz
        )
        x = self.readout(bond_representations, atom_features, atom_bond_neighbors)
        if self.mfd:
            mx = get_activation(self.hidden_activation)(self.mol_fc(molecular_features.squeeze(1)))
            x = torch.cat([x, mx], dim=1)
        return x

    def predict_from_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Predict from a pre-computed embedding.

        Applies the fully connected layers, output layer, and output
        activation to the embedding produced by :meth:`encode`.

        Args:
            x: Molecular embedding (batch, embedding_dim).

        Returns:
            torch.Tensor: Predictions of shape (batch, d_out).
        """
        for i, fc in enumerate(self.fc_layers):
            x = fc(x)
            if self.batch_norms is not None:
                x = self.batch_norms[i](x)
            x = get_activation(self.hidden_activation)(x)
            if self.dropouts is not None:
                x = self.dropouts[i](x)
        x = self.output_layer(x)
        if self.activation == "sigmoid":
            x = torch.sigmoid(x)
        elif self.activation == "softmax":
            x = F.softmax(x, dim=-1)
        return x

    def get_l2_loss(self) -> torch.Tensor:
        """L2 penalty added to the training loss: ``l2_value`` times the sum of all squared parameters.

        The same definition as in :class:`chemperium.model.ffn.NeuralNetwork`. Zero when ``l2_value`` is 0.
        """
        if not self.l2_weight:
            return torch.zeros((), device=next(self.parameters()).device)
        l2_loss = sum(torch.sum(param ** 2) for param in self.parameters())
        return self.l2_weight * l2_loss

    def forward(self, atom_features: torch.Tensor, bond_features: torch.Tensor,
                bond_pairs: torch.Tensor, xyz: torch.Tensor,
                bond_neighbors: torch.Tensor, atom_neighbors: torch.Tensor,
                atom_bond_neighbors: torch.Tensor, molecular_features: torch.Tensor) -> torch.Tensor:
        """Forward pass through the MPNN.

        Args:
            atom_features: Atomic features (batch, n_atoms, d_atoms).
            bond_features: Bond features (batch, n_bonds, d_bonds).
            bond_pairs: Bond connectivity (batch, n_bonds, 2).
            xyz: 3D coordinates (batch, n_atoms, 3).
            bond_neighbors: Bond adjacency (batch, n_bonds, max_neighbors).
            atom_neighbors: Atom adjacency (batch, n_atoms, max_neighbors).
            atom_bond_neighbors: Atom-bond adjacency (batch, n_atoms, max_neighbors).
            molecular_features: Molecular-level features (batch, 1, 13).

        Returns:
            torch.Tensor: Predictions of shape (batch, d_out).
        """
        x = self.encode(atom_features, bond_features, bond_pairs, xyz,
                         bond_neighbors, atom_neighbors, atom_bond_neighbors,
                         molecular_features)
        return self.predict_from_embedding(x)


def get_activation(activation: str):
    """
    Get activation function by name.

    Args:
        activation (str): Name of activation function.

    Returns:
        Callable: PyTorch activation function.

    Raises:
        ValueError: If activation is not supported.
    """

    activation = activation.lower()
    if activation in ['relu']:
        return F.relu
    elif activation in ['leakyrelu', 'leaky_relu']:
        return F.leaky_relu
    elif activation == 'swish':
        return F.silu  # In PyTorch, swish is called silu
    elif activation == 'tanh':
        return torch.tanh
    elif activation == 'selu':
        return F.selu
    elif activation == 'elu':
        return F.elu
    elif activation == 'sigmoid':
        return torch.sigmoid
    elif activation == 'gelu':
        return F.gelu
    else:
        raise ValueError(f'Activation "{activation}" not supported.')

"""Fusion models for combining MPNN and text embeddings.

Provides concatenation and cross-attention fusion architectures for
multi-modal molecular property prediction using pre-computed embeddings.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConcatFusionModel(nn.Module):
    """Concatenation fusion model combining MPNN and text embeddings.

    Projects each modality to a shared dimension, concatenates them,
    and feeds through a feed-forward classifier.

    Args:
        mpnn_dim: Dimension of MPNN embeddings.
        text_dim: Dimension of text embeddings.
        projection_dim: Shared projection dimension for each modality.
        hidden_size: Number of neurons per hidden layer.
        num_layers: Number of hidden layers after fusion.
        output_size: Dimension of output.
        hidden_activation: Activation for hidden layers.
        activation: Output activation ('linear', 'sigmoid', 'softmax').
        dropout: Dropout rate.
        l2: L2 regularization weight.
        num_heads: Unused (for API compatibility with CrossAttentionFusionModel).
    """

    def __init__(self, mpnn_dim: int, text_dim: int, projection_dim: int,
                 hidden_size: int, num_layers: int, output_size: int,
                 hidden_activation: str = "LeakyReLU", activation: str = "sigmoid",
                 dropout: float = 0.0, l2: float = 0.0, num_heads: int = 4):
        """Initialize the concatenation fusion model.

        See the class docstring for a description of each argument.
        """
        super().__init__()

        self.l2_weight = l2
        self.activation = activation

        # Projection layers
        self.mpnn_proj = nn.Sequential(
            nn.Linear(mpnn_dim, projection_dim),
            _get_activation_layer(hidden_activation),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, projection_dim),
            _get_activation_layer(hidden_activation),
        )

        # FC layers after concatenation (input = 2 * projection_dim)
        layers = []
        in_dim = 2 * projection_dim
        for i in range(num_layers):
            layers.append(nn.Linear(in_dim if i == 0 else hidden_size, hidden_size))
            layers.append(_get_activation_layer(hidden_activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        self.fc = nn.Sequential(*layers)

        self.output_layer = nn.Linear(hidden_size, output_size)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """Initialize Linear weights with Xavier (matches MPNN)."""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x_mpnn: torch.Tensor, x_text: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x_mpnn: MPNN embeddings of shape (batch, mpnn_dim).
            x_text: Text embeddings of shape (batch, text_dim).

        Returns:
            Output tensor of shape (batch, output_size).
        """
        mpnn_proj = self.mpnn_proj(x_mpnn)
        text_proj = self.text_proj(x_text)
        fused = torch.cat([mpnn_proj, text_proj], dim=1)
        h = self.fc(fused)
        out = self.output_layer(h)

        if self.activation == "sigmoid":
            out = torch.sigmoid(out)
        elif self.activation == "softmax":
            out = F.softmax(out, dim=-1)
        elif self.activation == "tanh":
            out = torch.tanh(out)

        return out

    def get_l2_loss(self) -> torch.Tensor:
        """Calculate L2 regularization loss for all parameters."""
        if self.l2_weight == 0:
            return torch.tensor(0.0)
        l2_loss = sum(torch.sum(p ** 2) for p in self.parameters())
        return self.l2_weight * l2_loss


class CrossAttentionFusionModel(nn.Module):
    """Cross-attention fusion model combining MPNN and text embeddings.

    Projects each modality to a shared dimension, applies multi-head
    attention (MPNN queries text), adds a residual connection, and
    feeds through a feed-forward classifier.

    Args:
        mpnn_dim: Dimension of MPNN embeddings.
        text_dim: Dimension of text embeddings.
        projection_dim: Shared projection dimension (must be divisible by num_heads).
        hidden_size: Number of neurons per hidden layer.
        num_layers: Number of hidden layers after attention.
        output_size: Dimension of output.
        hidden_activation: Activation for hidden layers.
        activation: Output activation ('linear', 'sigmoid', 'softmax').
        dropout: Dropout rate.
        l2: L2 regularization weight.
        num_heads: Number of attention heads.

    Raises:
        ValueError: If projection_dim is not divisible by num_heads.
    """

    def __init__(self, mpnn_dim: int, text_dim: int, projection_dim: int,
                 hidden_size: int, num_layers: int, output_size: int,
                 hidden_activation: str = "LeakyReLU", activation: str = "sigmoid",
                 dropout: float = 0.0, l2: float = 0.0, num_heads: int = 4):
        """Initialize the cross-attention fusion model.

        See the class docstring for a description of each argument.

        Raises:
            ValueError: If ``projection_dim`` is not divisible by ``num_heads``.
        """
        super().__init__()

        if projection_dim % num_heads != 0:
            raise ValueError(
                f"projection_dim ({projection_dim}) must be divisible by "
                f"num_heads ({num_heads})"
            )

        self.l2_weight = l2
        self.activation = activation

        # Projection layers
        self.mpnn_proj = nn.Sequential(
            nn.Linear(mpnn_dim, projection_dim),
            _get_activation_layer(hidden_activation),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, projection_dim),
            _get_activation_layer(hidden_activation),
        )

        # Cross-attention: MPNN queries text
        self.attention = nn.MultiheadAttention(
            embed_dim=projection_dim,
            num_heads=num_heads,
            batch_first=True,
        )

        # FC layers after attention (input = projection_dim from residual)
        layers = []
        in_dim = projection_dim
        for i in range(num_layers):
            layers.append(nn.Linear(in_dim if i == 0 else hidden_size, hidden_size))
            layers.append(_get_activation_layer(hidden_activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        self.fc = nn.Sequential(*layers)

        self.output_layer = nn.Linear(hidden_size, output_size)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """Initialize Linear weights with Xavier (matches MPNN)."""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x_mpnn: torch.Tensor, x_text: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x_mpnn: MPNN embeddings of shape (batch, mpnn_dim).
            x_text: Text embeddings of shape (batch, text_dim).

        Returns:
            Output tensor of shape (batch, output_size).
        """
        mpnn_proj = self.mpnn_proj(x_mpnn)
        text_proj = self.text_proj(x_text)

        # MultiheadAttention expects (batch, seq_len, embed_dim)
        # Each embedding is a single token → seq_len=1
        query = mpnn_proj.unsqueeze(1)   # (batch, 1, projection_dim)
        key = text_proj.unsqueeze(1)     # (batch, 1, projection_dim)
        value = text_proj.unsqueeze(1)   # (batch, 1, projection_dim)

        attn_out, _ = self.attention(query, key, value)  # (batch, 1, projection_dim)
        attn_out = attn_out.squeeze(1)                   # (batch, projection_dim)

        # Residual connection
        h = attn_out + mpnn_proj

        h = self.fc(h)
        out = self.output_layer(h)

        if self.activation == "sigmoid":
            out = torch.sigmoid(out)
        elif self.activation == "softmax":
            out = F.softmax(out, dim=-1)
        elif self.activation == "tanh":
            out = torch.tanh(out)

        return out

    def get_l2_loss(self) -> torch.Tensor:
        """Calculate L2 regularization loss for all parameters."""
        if self.l2_weight == 0:
            return torch.tensor(0.0)
        l2_loss = sum(torch.sum(p ** 2) for p in self.parameters())
        return self.l2_weight * l2_loss


def _get_activation_layer(activation: str) -> nn.Module:
    """Get PyTorch activation layer by name."""
    activations = {
        'ReLU': nn.ReLU,
        'LeakyReLU': nn.LeakyReLU,
        'swish': nn.SiLU,
        'tanh': nn.Tanh,
        'SELU': nn.SELU,
        'ELU': nn.ELU,
        'sigmoid': nn.Sigmoid,
    }
    if activation not in activations:
        raise ValueError(f'Activation "{activation}" not supported.')
    return activations[activation]()

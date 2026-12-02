"""Feed-forward neural network models for molecular property prediction.

Provides flexible FFN architectures with configurable layers, activations,
dropout, batch normalization, and L2 regularization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class NeuralNetwork(nn.Module):
    """
    Feed-forward neural network for molecular property prediction.

    Flexible architecture supporting various activation functions,
    dropout, batch normalization, and L2 regularization.

    Args:
        input_size (int): Dimension of input features.
        output_size (int): Dimension of output.
        hidden_size (int, optional): Number of neurons per hidden layer. Defaults to 512.
        num_layers (int, optional): Number of hidden layers. Defaults to 5.
        hidden_activation (str, optional): Activation for hidden layers.
            Options: 'ReLU', 'LeakyReLU', 'swish', 'tanh', 'SELU', 'ELU', 'sigmoid'.
            Defaults to 'LeakyReLU'.
        activation (str, optional): Output activation.
            Options: 'linear', 'sigmoid', 'softmax', 'tanh'. Defaults to 'linear'.
        dropout (float, optional): Dropout rate. Defaults to 0.0.
        batch_normalization (bool, optional): Add batch norm layers. Defaults to False.
        l2 (float, optional): L2 regularization weight. Defaults to 0.0.
        bias (bool, optional): Use bias in linear layers. Defaults to True.

    Example:
        >>> model = NeuralNetwork(
        ...     input_size=100,
        ...     output_size=1,
        ...     hidden_size=256,
        ...     num_layers=3
        ... )
    """

    def __init__(self, input_size: int, output_size: int, hidden_size: int = 512,
                 num_layers: int = 5, hidden_activation: str = "LeakyReLU",
                 activation: str = "linear", dropout: float = 0.0,
                 batch_normalization: bool = False, l2: float = 0.0,
                 bias: bool = True):
        """Initialize the feed-forward neural network.

        See the class docstring for a description of each argument.
        """
        super().__init__()
        
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.hidden_activation = hidden_activation
        self.activation = activation
        self.dropout_rate = dropout
        self.batch_normalization = batch_normalization
        
        # Build the network
        layers = []
        
        # Input layer
        if num_layers == 1:
            # Direct connection from input to hidden
            layers.append(nn.Linear(input_size, hidden_size, bias=bias))
        else:
            # Multiple hidden layers
            for i in range(num_layers - 1):
                if i == 0:
                    layers.append(nn.Linear(input_size, hidden_size, bias=bias))
                else:
                    layers.append(nn.Linear(hidden_size, hidden_size, bias=bias))
                
                # Add batch normalization if specified
                if batch_normalization:
                    layers.append(nn.BatchNorm1d(hidden_size))
                
                # Add activation
                layers.append(self._get_activation_layer(hidden_activation, i + 1))
                
                # Add dropout if specified
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
            
            # Last hidden layer (with potential L2 regularization)
            layers.append(nn.Linear(hidden_size, hidden_size, bias=bias))
        
        self.layers = nn.Sequential(*layers)
        
        # Output layer
        self.output_layer = nn.Linear(hidden_size, output_size, bias=bias)
        
        # Initialize weights
        self.apply(self._init_weights)
        
        # Store L2 regularization weight (will be used in loss calculation)
        self.l2_weight = l2
        
    def _init_weights(self, module):
        """Initialize weights with uniform distribution [-0.05, 0.05]."""
        if isinstance(module, nn.Linear):
            # Use uniform initialization similar to Keras RandomUniform
            nn.init.uniform_(module.weight, -0.05, 0.05)
            if module.bias is not None:
                nn.init.uniform_(module.bias, -0.05, 0.05)
                
    def _get_activation_layer(self, activation: str, layer_num: int):
        """
        Get PyTorch activation layer by name.

        Args:
            activation (str): Activation function name.
            layer_num (int): Layer number (unused, for compatibility).

        Returns:
            nn.Module: PyTorch activation layer.

        Raises:
            ValueError: If activation name is not supported.
        """
        if activation == 'ReLU':
            return nn.ReLU()
        elif activation == 'LeakyReLU':
            return nn.LeakyReLU()
        elif activation == 'swish':
            return nn.SiLU()  # Swish in PyTorch
        elif activation == 'tanh':
            return nn.Tanh()
        elif activation == 'SELU':
            return nn.SELU()
        elif activation == 'ELU':
            return nn.ELU()
        elif activation == "sigmoid":
            return nn.Sigmoid()
        else:
            raise ValueError(f'Activation "{activation}" not supported.')
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_size).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, output_size).
        """

        # Pass through hidden layers
        x = self.layers(x)
        
        # Output layer
        x = self.output_layer(x)
        
        # Apply output activation
        if self.activation == "sigmoid":
            x = torch.sigmoid(x)
        elif self.activation == "softmax":
            x = F.softmax(x, dim=-1)
        elif self.activation == "tanh":
            x = torch.tanh(x)
        # linear activation means no activation
        
        return x
    
    def get_l2_loss(self) -> torch.Tensor:
        """
        Calculate L2 regularization loss for all parameters.

        Returns:
            torch.Tensor: Scalar L2 loss weighted by self.l2_weight.
        """

        if self.l2_weight == 0:
            return torch.tensor(0.0)
            
        l2_loss = 0
        for param in self.parameters():
            l2_loss += torch.sum(param ** 2)
            
        return self.l2_weight * l2_loss

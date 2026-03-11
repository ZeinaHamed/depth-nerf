"""
NeRF MLP architectures.

Implements two variants:
  - NeRFModel      : standard NeRF network with skip connections.
  - NeRFDepthModel : depth-guided NeRF that adds a depth-supervision branch.

Both use positional encoding as input (see encoding.py) and output raw
density (sigma) + RGB colour for volume rendering.
"""

import torch
import torch.nn as nn


class NeRFModel(nn.Module):
    """
    Standard NeRF MLP with optional skip connections.

    Architecture follows Mildenhall et al. (2020): an 8-layer fully-connected
    network with a skip connection that concatenates the encoded input at layer 4.
    Output: 4-dimensional vector [R, G, B, sigma] per sample point.

    Args:
        D:       Number of hidden layers (default 8).
        W:       Hidden layer width (default 256).
        L_embed: Positional encoding frequency bands (default 6).
    """

    def __init__(self, D: int = 8, W: int = 256, L_embed: int = 6):
        super().__init__()
        input_dim = 3 + 3 * 2 * L_embed  # 3 raw + 2*L_embed sinusoidal features per axis

        layers = []
        for i in range(D):
            if i == 0:
                layers.append(nn.Linear(input_dim, W))
            elif i % 4 == 0:
                # Skip connection: re-inject the encoded input
                layers.append(nn.Linear(W + input_dim, W))
            else:
                layers.append(nn.Linear(W, W))
            layers.append(nn.ReLU())

        self.layers = nn.ModuleList(layers)
        self.output_layer = nn.Linear(W, 4)  # [R, G, B, sigma]

        self._init_weights()

    def _init_weights(self):
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Positional-encoded points, shape (..., input_dim).

        Returns:
            Raw output tensor of shape (..., 4): [R, G, B, sigma].
        """
        h = x
        for i, layer in enumerate(self.layers):
            # Every other entry is a ReLU; skip connections are on linear layers
            # at positions 0, 2, 4, … (even indices).  Layer at index i*2 is
            # linear; i*2+1 is ReLU.  We insert the skip at the linear layer
            # whose depth index equals 4 (i.e. layers-list index 8).
            if isinstance(layer, nn.Linear) and i > 0 and i % 8 == 0:
                h = torch.cat([h, x], dim=-1)
            h = layer(h)
        return self.output_layer(h)


class NeRFDepthModel(nn.Module):
    """
    Depth-guided NeRF MLP.

    Extends NeRFModel by incorporating depth supervision during training.
    The network architecture is identical to NeRFModel; depth guidance is
    applied externally in the training loop via an additional depth loss term.

    The model outputs both colour and density, which together allow the
    training loop to compute a rendered depth map that is supervised against
    a reference depth derived from camera-to-object distance.

    Args:
        D:       Number of hidden layers (default 8).
        W:       Hidden layer width (default 128).
        L_embed: Positional encoding frequency bands (default 6).
    """

    def __init__(self, D: int = 8, W: int = 128, L_embed: int = 6):
        super().__init__()
        input_dim = 3 + 3 * 2 * L_embed

        layers = []
        for i in range(D):
            if i == 0:
                layers.append(nn.Linear(input_dim, W))
            elif i % 4 == 0:
                layers.append(nn.Linear(W + input_dim, W))
            else:
                layers.append(nn.Linear(W, W))
            layers.append(nn.ReLU())

        self.layers = nn.ModuleList(layers)
        self.output_layer = nn.Linear(W, 4)  # [R, G, B, sigma]

        self._init_weights()

    def _init_weights(self):
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Positional-encoded points, shape (..., input_dim).

        Returns:
            Raw output tensor of shape (..., 4): [R, G, B, sigma].
        """
        h = x
        for i, layer in enumerate(self.layers):
            if isinstance(layer, nn.Linear) and i > 0 and i % 8 == 0:
                h = torch.cat([h, x], dim=-1)
            h = layer(h)
        return self.output_layer(h)

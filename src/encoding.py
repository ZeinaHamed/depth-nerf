"""
Positional encoding for NeRF inputs.

Maps low-dimensional coordinates to higher-dimensional Fourier feature space,
enabling the MLP to represent high-frequency scene details.
Reference: "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis"
           Mildenhall et al., 2020 — Section 5.1
"""

import torch


def positional_encoding(x: torch.Tensor, L_embed: int = 6) -> torch.Tensor:
    """
    Apply sinusoidal positional encoding to input coordinates.

    For each frequency band k in [0, L_embed), applies sin(2^k * x) and
    cos(2^k * x), then concatenates all results with the original input.
    Output dimension = 3 + 3 * 2 * L_embed for 3D input.

    Args:
        x:       Input tensor of shape (..., 3) — typically 3D spatial coordinates.
        L_embed: Number of frequency bands (default 6).

    Returns:
        Encoded tensor of shape (..., 3 + 3 * 2 * L_embed).
    """
    rets = [x]
    for i in range(L_embed):
        for fn in [torch.sin, torch.cos]:
            rets.append(fn(2.0 ** i * x))
    return torch.cat(rets, dim=-1)

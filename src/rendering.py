"""
Volume rendering for NeRF.

Implements the classical volume rendering integral as a discrete approximation:

    C(r) = sum_i T_i * (1 - exp(-sigma_i * delta_i)) * c_i

where:
    T_i     = exp(-sum_{j<i} sigma_j * delta_j)  (accumulated transmittance)
    sigma_i = volume density at sample i
    delta_i = distance between consecutive samples
    c_i     = emitted colour at sample i

Reference: Mildenhall et al. (2020), Equation 3.
"""

import torch
import torch.nn as nn

from .encoding import positional_encoding


def render_rays(
    model: nn.Module,
    rays_o: torch.Tensor,
    rays_d: torch.Tensor,
    near: float,
    far: float,
    N_samples: int,
    L_embed: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Render a batch of rays by querying the NeRF MLP along each ray.

    Samples N_samples points along each ray between [near, far], encodes their
    positions, queries the model, and integrates colour and depth via the
    volume rendering equations.

    Args:
        model:     NeRF MLP (NeRFModel or NeRFDepthModel).
        rays_o:    Ray origins, shape (H, W, 3).
        rays_d:    Ray directions, shape (H, W, 3).
        near:      Near clipping distance.
        far:       Far clipping distance.
        N_samples: Number of sample points per ray.
        L_embed:   Positional encoding frequency bands (must match model's training).

    Returns:
        rgb_map:   Rendered colour image, shape (H, W, 3).
        depth_map: Rendered depth image, shape (H, W).
    """
    device = rays_o.device

    # Stratified sampling along rays
    z_vals = torch.linspace(near, far, N_samples, device=device)
    z_vals = z_vals.expand(rays_o.shape[0], rays_o.shape[1], N_samples)

    # 3D sample points: o + t * d
    pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., :, None]
    pts_flat = pts.view(-1, 3)
    pts_encoded = positional_encoding(pts_flat, L_embed)

    # Query the network
    raw = model(pts_encoded)
    raw = raw.view(rays_o.shape[0], rays_o.shape[1], N_samples, 4)

    sigma = torch.relu(raw[..., 3])       # Density (non-negative)
    rgb = torch.sigmoid(raw[..., :3])     # RGB colour in [0, 1]

    # Inter-sample distances
    dists = z_vals[..., 1:] - z_vals[..., :-1]
    dists = torch.cat([dists, torch.full_like(dists[..., :1], 1e10)], dim=-1)

    # Alpha compositing weights
    alpha = 1.0 - torch.exp(-sigma * dists)
    weights = alpha * torch.cumprod(
        torch.cat([torch.ones_like(alpha[..., :1]), 1.0 - alpha + 1e-10], dim=-1),
        dim=-1,
    )[..., :-1]

    rgb_map = torch.sum(weights[..., None] * rgb, dim=-2)
    depth_map = torch.sum(weights * z_vals, dim=-1)

    return rgb_map, depth_map


def volume_rendering(
    sigma: torch.Tensor,
    rgb: torch.Tensor,
    t_vals: torch.Tensor,
) -> torch.Tensor:
    """
    Standalone volume rendering (used in the simple/toy NeRF variant).

    Args:
        sigma:  Volume density per sample, shape (batch, N_samples).
        rgb:    Colour per sample, shape (batch, N_samples, 3).
        t_vals: Sample distances, shape (batch, N_samples).

    Returns:
        Rendered colour, shape (batch, 3).
    """
    delta = t_vals[..., 1:] - t_vals[..., :-1]
    delta = torch.cat(
        [delta, torch.full_like(delta[..., :1], 1e10)], dim=-1
    )

    alpha = 1.0 - torch.exp(-torch.relu(sigma) * delta + 1e-10)
    transmittance = torch.cumprod(1.0 - alpha + 1e-10, dim=-1)
    transmittance = torch.cat(
        [torch.ones_like(transmittance[..., :1]), transmittance[..., :-1]], dim=-1
    )

    weights = alpha * transmittance
    color = (weights.unsqueeze(-1) * rgb).sum(dim=-2)
    return color

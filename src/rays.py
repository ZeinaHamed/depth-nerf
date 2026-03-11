"""
Ray generation utilities.

Generates camera rays in world space from intrinsic (focal length) and
extrinsic (camera-to-world pose matrix) camera parameters.
"""

import torch


def get_rays(
    H: int,
    W: int,
    focal: torch.Tensor,
    c2w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate a ray for every pixel in an H x W image.

    Constructs per-pixel ray directions in camera space, rotates them to
    world space using the rotation sub-matrix of c2w, and broadcasts the
    camera origin across all pixels.

    Args:
        H:     Image height in pixels.
        W:     Image width in pixels.
        focal: Scalar focal length (pixels), as a float tensor.
        c2w:   Camera-to-world transformation matrix, shape (4, 4) or (3, 4).
               Must reside on the same device as focal.

    Returns:
        rays_o: Ray origins in world space, shape (H, W, 3).
        rays_d: Unit-ish ray directions in world space, shape (H, W, 3).
    """
    device = c2w.device
    i, j = torch.meshgrid(
        torch.arange(W, dtype=torch.float32, device=device),
        torch.arange(H, dtype=torch.float32, device=device),
        indexing="xy",
    )
    # Camera-space directions (OpenGL convention: -z points into scene)
    dirs = torch.stack(
        [
            (i - W * 0.5) / focal,
            -(j - H * 0.5) / focal,
            -torch.ones_like(i, device=device),
        ],
        dim=-1,
    )
    # Rotate to world space
    rays_d = torch.sum(dirs[..., None, :] * c2w[:3, :3], dim=-1)
    rays_o = c2w[:3, -1].expand(rays_d.shape)
    return rays_o, rays_d


def pose_spherical(
    theta: float,
    phi: float,
    radius: float,
) -> torch.Tensor:
    """
    Construct a camera-to-world pose matrix on a sphere.

    Useful for rendering 360-degree fly-around videos after training.

    Args:
        theta:  Azimuth angle in degrees.
        phi:    Elevation angle in degrees (negative = above equator).
        radius: Distance from scene origin.

    Returns:
        c2w matrix of shape (4, 4) on the available device (GPU preferred).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def trans_t(t):
        return torch.tensor(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, t], [0, 0, 0, 1]],
            dtype=torch.float32,
            device=device,
        )

    phi_rad = torch.tensor(phi / 180.0 * 3.141592653589793, dtype=torch.float32, device=device)
    theta_rad = torch.tensor(theta / 180.0 * 3.141592653589793, dtype=torch.float32, device=device)

    def rot_phi(p):
        return torch.tensor(
            [
                [1, 0, 0, 0],
                [0, torch.cos(p).item(), -torch.sin(p).item(), 0],
                [0, torch.sin(p).item(), torch.cos(p).item(), 0],
                [0, 0, 0, 1],
            ],
            dtype=torch.float32,
            device=device,
        )

    def rot_theta(th):
        return torch.tensor(
            [
                [torch.cos(th).item(), 0, -torch.sin(th).item(), 0],
                [0, 1, 0, 0],
                [torch.sin(th).item(), 0, torch.cos(th).item(), 0],
                [0, 0, 0, 1],
            ],
            dtype=torch.float32,
            device=device,
        )

    c2w = trans_t(radius)
    c2w = rot_phi(phi_rad) @ c2w
    c2w = rot_theta(theta_rad) @ c2w
    # Flip axes to match NeRF convention
    flip = torch.tensor(
        [[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
        dtype=torch.float32,
        device=device,
    )
    return flip @ c2w

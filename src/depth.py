"""
Depth utilities for Depth-guided NeRF.

Provides:
  - calculate_depth        : derives a scalar depth value from a camera pose.
  - preprocess_depth_map   : fills holes and smooths a raw depth map.
  - depth_guided_sampling  : samples 3D points around the expected surface depth.
"""

import numpy as np
import torch

try:
    import cv2
    _CV2_AVAILABLE = True
except ImportError:
    _CV2_AVAILABLE = False


def calculate_depth(pose: torch.Tensor) -> float:
    """
    Compute the Euclidean distance from the camera to the scene origin.

    Used to generate a per-frame depth supervision target: every pixel's
    expected rendered depth is set to this camera-to-origin distance.

    Args:
        pose: Camera-to-world matrix, shape (4, 4) or (3, 4).

    Returns:
        Scalar depth value (float).
    """
    cam_position = pose[:3, -1]
    origin = torch.zeros(3, device=pose.device)
    return torch.norm(cam_position - origin, p=2).item()


def preprocess_depth_map(depth_map: np.ndarray) -> np.ndarray:
    """
    Fill missing values and smooth a raw depth map.

    Missing / invalid pixels (value 0) are replaced by the maximum valid
    depth, then a morphological dilation followed by a Gaussian blur is
    applied to produce a dense, smooth depth prior.

    Args:
        depth_map: Raw depth image, shape (H, W), dtype float32 or uint16.

    Returns:
        Processed depth map of the same shape, dtype float32.

    Raises:
        ImportError: If OpenCV is not installed.
    """
    if not _CV2_AVAILABLE:
        raise ImportError(
            "opencv-python is required for depth preprocessing. "
            "Install it with: pip install opencv-python"
        )

    depth_map = depth_map.astype(np.float32)
    depth_map[depth_map == 0] = np.nan

    max_valid = np.nanmax(depth_map)
    depth_map = np.nan_to_num(depth_map, nan=max_valid)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
    depth_map = cv2.dilate(depth_map, kernel)
    depth_map = cv2.GaussianBlur(depth_map, (5, 5), 0)

    return depth_map


def depth_guided_sampling(
    depth_map: np.ndarray,
    n_samples: int = 64,
    sigma: float = 0.1,
) -> np.ndarray:
    """
    Sample 3D points around the scene surface using a Gaussian prior.

    Instead of uniform sampling along the ray, samples are concentrated
    near the expected surface, reducing the number of empty-space samples
    and improving convergence.

    Args:
        depth_map: Depth values for the current view, shape (H, W) or (N,).
        n_samples: Number of sample points to generate per call.
        sigma:     Standard deviation of the Gaussian around the mean depth.

    Returns:
        Sampled depth values, shape (n_samples,).
    """
    depth_mean = float(np.nanmean(depth_map))
    samples = np.random.normal(loc=depth_mean, scale=sigma, size=(n_samples,))
    return samples.astype(np.float32)

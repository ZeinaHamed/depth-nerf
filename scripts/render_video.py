"""
Render a 360-degree fly-around video from a trained NeRF checkpoint.

Usage:
    python scripts/render_video.py \
        --ckpt checkpoints/depth_nerf_final.pth \
        --data data/tiny_nerf_data.npz \
        --out video.mp4
"""

import argparse
import os
import sys

import imageio
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src import NeRFDepthModel, get_rays, render_rays
from src.rays import pose_spherical


def parse_args():
    parser = argparse.ArgumentParser(description="Render a 360-degree NeRF video")
    parser.add_argument("--ckpt", required=True, help="Path to model checkpoint (.pth)")
    parser.add_argument("--data", default="data/tiny_nerf_data.npz")
    parser.add_argument("--out", default="video.mp4")
    parser.add_argument("--n_frames", type=int, default=120, help="Number of video frames")
    parser.add_argument("--radius", type=float, default=4.0, help="Camera orbit radius")
    parser.add_argument("--elevation", type=float, default=-30.0, help="Camera elevation (degrees)")
    parser.add_argument("--fps", type=int, default=30)
    return parser.parse_args()


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Rendering on {device}")

    # Load checkpoint
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = ckpt["args"]
    model = NeRFDepthModel(
        D=cfg.get("D", 8),
        W=cfg.get("W", 128),
        L_embed=cfg.get("L_embed", 6),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded checkpoint from {args.ckpt}")

    # Dataset (for focal length and image resolution only)
    data = np.load(args.data)
    focal = torch.tensor(data["focal"], dtype=torch.float32).to(device)
    H, W = data["images"].shape[1:3]

    near = cfg.get("near", 2.0)
    far = cfg.get("far", 6.0)
    N_samples = cfg.get("n_samples", 32)
    L_embed = cfg.get("L_embed", 6)

    frames = []
    thetas = np.linspace(0.0, 360.0, args.n_frames, endpoint=False)

    with torch.no_grad():
        for theta in tqdm(thetas, desc="Rendering frames"):
            c2w = pose_spherical(theta, args.elevation, args.radius).to(device)
            rays_o, rays_d = get_rays(H, W, focal, c2w[:3, :4])
            rgb, _ = render_rays(model, rays_o, rays_d, near, far, N_samples, L_embed)
            frame = (255 * np.clip(rgb.cpu().numpy(), 0, 1)).astype(np.uint8)
            frames.append(frame)

    imageio.mimwrite(args.out, frames, fps=args.fps, quality=8)
    print(f"Video saved to {args.out}  ({len(frames)} frames @ {args.fps} fps)")


if __name__ == "__main__":
    main(parse_args())

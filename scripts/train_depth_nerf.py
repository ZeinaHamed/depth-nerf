"""
Train a Depth-guided NeRF on the tiny_nerf_data dataset.

The depth supervision signal is computed as the Euclidean distance from each
camera pose to the scene origin.  A weighted depth loss is added to the
standard photometric (MSE) loss:

    L_total = L_color + lambda_depth * L_depth

Usage:
    python scripts/train_depth_nerf.py --data data/tiny_nerf_data.npz --epochs 1000

Download the dataset:
    wget http://cseweb.ucsd.edu/~viscomp/projects/LF/papers/ECCV20/nerf/tiny_nerf_data.npz
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src import NeRFDepthModel, get_rays, render_rays, calculate_depth


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train a Depth-guided NeRF")
    parser.add_argument("--data", default="data/tiny_nerf_data.npz")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--n_samples", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--D", type=int, default=8)
    parser.add_argument("--W", type=int, default=128)
    parser.add_argument("--L_embed", type=int, default=6)
    parser.add_argument("--near", type=float, default=2.0)
    parser.add_argument("--far", type=float, default=6.0)
    parser.add_argument("--lambda_depth", type=float, default=0.1,
                        help="Weight of the depth loss term")
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--out", default="checkpoints")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def train(args):
    os.makedirs(args.out, exist_ok=True)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    data = np.load(args.data)
    images = torch.tensor(data["images"], dtype=torch.float32)
    poses = torch.tensor(data["poses"], dtype=torch.float32)
    focal = torch.tensor(data["focal"], dtype=torch.float32)
    H, W = images.shape[1:3]
    print(f"Dataset: {images.shape[0]} images  |  resolution: {H}x{W}  |  focal: {focal.item():.2f}")

    test_img, test_pose = images[-1], poses[-1]
    images, poses = images[:-1], poses[:-1]

    # ------------------------------------------------------------------
    # Model & optimiser
    # ------------------------------------------------------------------
    model = NeRFDepthModel(D=args.D, W=args.W, L_embed=args.L_embed).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    psnrs = []

    for epoch in tqdm(range(args.epochs + 1)):
        img_idx = np.random.randint(images.shape[0])
        target = images[img_idx].to(device)
        pose = poses[img_idx].to(device)

        rays_o, rays_d = get_rays(H, W, focal.to(device), pose)
        rgb_pred, depth_pred = render_rays(
            model, rays_o, rays_d,
            near=args.near, far=args.far,
            N_samples=args.n_samples, L_embed=args.L_embed,
        )

        # Depth supervision: camera-to-origin distance as target
        depth_value = calculate_depth(pose)
        depth_target = torch.full_like(depth_pred, depth_value)

        loss_color = torch.mean((rgb_pred - target) ** 2)
        loss_depth = torch.mean((depth_pred - depth_target) ** 2)
        total_loss = loss_color + args.lambda_depth * loss_depth

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        if epoch % args.log_every == 0:
            psnr = -10.0 * torch.log10(loss_color).item()
            psnrs.append(psnr)
            print(
                f"  iter {epoch:6d}  "
                f"L_color={loss_color.item():.4f}  "
                f"L_depth={loss_depth.item():.4f}  "
                f"PSNR={psnr:.2f} dB  "
                f"depth={depth_value:.3f}"
            )

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    ckpt_path = os.path.join(args.out, "depth_nerf_final.pth")
    torch.save({"model": model.state_dict(), "args": vars(args)}, ckpt_path)
    print(f"Checkpoint saved to {ckpt_path}")

    plt.figure()
    plt.plot(np.arange(len(psnrs)) * args.log_every, psnrs)
    plt.xlabel("Iteration")
    plt.ylabel("PSNR (dB)")
    plt.title("Depth-NeRF Training PSNR")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "psnr_depth_nerf.png"), dpi=150)
    print("PSNR curve saved.")


if __name__ == "__main__":
    train(parse_args())

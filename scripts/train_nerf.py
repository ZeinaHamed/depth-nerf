"""
Train a standard NeRF on the tiny_nerf_data dataset.

Usage:
    python scripts/train_nerf.py --data data/tiny_nerf_data.npz --epochs 1000

Download the dataset:
    wget http://cseweb.ucsd.edu/~viscomp/projects/LF/papers/ECCV20/nerf/tiny_nerf_data.npz
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

# Allow running from repo root or from scripts/
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src import NeRFModel, get_rays, render_rays


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train a NeRF model")
    parser.add_argument("--data", default="data/tiny_nerf_data.npz", help="Path to .npz dataset")
    parser.add_argument("--epochs", type=int, default=1000, help="Training iterations")
    parser.add_argument("--n_samples", type=int, default=32, help="Samples per ray")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--D", type=int, default=6, help="MLP depth (number of layers)")
    parser.add_argument("--W", type=int, default=128, help="MLP width (hidden dim)")
    parser.add_argument("--L_embed", type=int, default=6, help="Positional encoding bands")
    parser.add_argument("--near", type=float, default=2.0, help="Near clipping plane")
    parser.add_argument("--far", type=float, default=6.0, help="Far clipping plane")
    parser.add_argument("--log_every", type=int, default=100, help="Log PSNR every N iterations")
    parser.add_argument("--out", default="checkpoints", help="Output directory for checkpoints")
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
    model = NeRFModel(D=args.D, W=args.W, L_embed=args.L_embed).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {param_count:,}")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    psnrs = []

    for epoch in tqdm(range(args.epochs + 1)):
        img_idx = np.random.randint(images.shape[0])
        target = images[img_idx].to(device)
        pose = poses[img_idx].to(device)

        rays_o, rays_d = get_rays(H, W, focal.to(device), pose)
        rgb_pred, _ = render_rays(
            model, rays_o, rays_d,
            near=args.near, far=args.far,
            N_samples=args.n_samples, L_embed=args.L_embed,
        )

        loss = torch.mean((rgb_pred - target) ** 2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % args.log_every == 0:
            psnr = -10.0 * torch.log10(loss).item()
            psnrs.append(psnr)
            print(f"  iter {epoch:6d}  loss={loss.item():.4f}  PSNR={psnr:.2f} dB")

    # ------------------------------------------------------------------
    # Save checkpoint & PSNR curve
    # ------------------------------------------------------------------
    ckpt_path = os.path.join(args.out, "nerf_final.pth")
    torch.save({"model": model.state_dict(), "args": vars(args)}, ckpt_path)
    print(f"Checkpoint saved to {ckpt_path}")

    plt.figure()
    plt.plot(np.arange(len(psnrs)) * args.log_every, psnrs)
    plt.xlabel("Iteration")
    plt.ylabel("PSNR (dB)")
    plt.title("NeRF Training PSNR")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "psnr_curve.png"), dpi=150)
    print("PSNR curve saved.")


if __name__ == "__main__":
    train(parse_args())

# Depth-Guided NeRF

A PyTorch implementation of **Neural Radiance Fields (NeRF)** extended with **depth supervision**, developed as part of a master's thesis project.

## Overview

This project implements two neural 3D scene reconstruction models:

| Model | Description |
|---|---|
| **NeRF** | Standard MLP trained with photometric loss only |
| **Depth-NeRF** | Extended model that incorporates per-frame depth supervision to improve geometry |

Both models learn a continuous 3D scene representation from a set of posed 2D images and synthesise novel views via **volume rendering**.

---

## Key Concepts

### Neural Radiance Fields (NeRF)
A scene is encoded implicitly in the weights of an MLP `F: (x, d) → (σ, c)` that maps a 3D point `x` and viewing direction `d` to volume density `σ` and emitted colour `c`. Novel views are rendered by integrating colour along camera rays using the volume rendering equation:

```
C(r) = Σ T_i · (1 − exp(−σ_i · δ_i)) · c_i
```

where `T_i = exp(−Σ_{j<i} σ_j δ_j)` is the accumulated transmittance.

### Positional Encoding
Raw 3D coordinates are lifted to a higher-dimensional Fourier feature space before being fed to the MLP, allowing the network to represent high-frequency scene details:

```
γ(x) = [x, sin(2⁰x), cos(2⁰x), ..., sin(2^{L−1}x), cos(2^{L−1}x)]
```

### Depth Supervision
The Depth-NeRF adds a depth loss term alongside the standard photometric MSE:

```
L_total = L_color + λ_depth · L_depth
```

The depth target is derived from the Euclidean camera-to-scene-origin distance. This additional signal guides the network to learn more accurate geometry, especially in under-constrained regions.

---

## Architecture

```
Input (x, y, z)  →  Positional Encoding (L=6)  →  MLP (D=8 layers, W=128)
                                                         │
                                              [σ (density), RGB (colour)]
                                                         │
                                            Volume Rendering  →  Predicted Image
                                                         │
                                            Depth Map  →  Depth Supervision
```

Skip connections re-inject the encoded input at every 4th layer (following Mildenhall et al., 2020).

---

## Repository Structure

```
depth-nerf/
├── src/
│   ├── __init__.py
│   ├── model.py        # NeRFModel and NeRFDepthModel (MLP architectures)
│   ├── encoding.py     # Sinusoidal positional encoding
│   ├── rays.py         # Ray generation, spherical pose generation
│   ├── rendering.py    # Volume rendering integral
│   └── depth.py        # Depth utilities (calculate, preprocess, sample)
├── scripts/
│   ├── train_nerf.py          # Train standard NeRF
│   ├── train_depth_nerf.py    # Train Depth-guided NeRF
│   └── render_video.py        # Render 360° fly-around video
├── notebooks/
│   └── NeRF.ipynb     # Original Google Colab development notebook
├── data/
│   └── README.md      # Dataset download instructions
├── requirements.txt
└── .gitignore
```

---

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

```bash
wget http://cseweb.ucsd.edu/~viscomp/projects/LF/papers/ECCV20/nerf/tiny_nerf_data.npz -P data/
```

### 3. Train

**Standard NeRF:**
```bash
python scripts/train_nerf.py --data data/tiny_nerf_data.npz --epochs 1000
```

**Depth-guided NeRF:**
```bash
python scripts/train_depth_nerf.py --data data/tiny_nerf_data.npz --epochs 1000 --lambda_depth 0.1
```

### 4. Render a 360° video

```bash
python scripts/render_video.py \
    --ckpt checkpoints/depth_nerf_final.pth \
    --data data/tiny_nerf_data.npz \
    --out video.mp4
```

---

## Training Configuration

| Hyperparameter | NeRF | Depth-NeRF |
|---|---|---|
| Layers (D) | 6 | 8 |
| Hidden dim (W) | 128 | 128 |
| Encoding bands (L) | 6 | 6 |
| Samples per ray | 32 | 32 |
| Learning rate | 5e-4 | 5e-4 |
| Depth loss weight (λ) | — | 0.1 |
| Near / Far | 2.0 / 6.0 | 2.0 / 6.0 |

---

## Technologies

- **PyTorch** — model definition, autograd, CUDA
- **NumPy** — data loading and preprocessing
- **OpenCV** — depth map completion (morphological dilation + Gaussian blur)
- **Matplotlib / imageio** — visualisation and video export

---

## Reference

> Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, Ren Ng.
> **NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis.**
> ECCV 2020. [arXiv:2003.08934](https://arxiv.org/abs/2003.08934)

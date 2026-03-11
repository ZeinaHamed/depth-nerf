# Data

Place the **tiny_nerf_data.npz** dataset here before training.

## Download

```bash
wget http://cseweb.ucsd.edu/~viscomp/projects/LF/papers/ECCV20/nerf/tiny_nerf_data.npz -P data/
```

## Contents

| Field    | Shape           | Description                                  |
|----------|-----------------|----------------------------------------------|
| `images` | (100, H, W, 3)  | RGB images, float32 in [0, 1]                |
| `poses`  | (100, 4, 4)     | Camera-to-world matrices (c2w)               |
| `focal`  | scalar          | Focal length in pixels (same for all images) |

The last image/pose is held out as the test set; the first 99 are used for training.

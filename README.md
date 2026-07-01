# PointNet (from scratch)

A clean, from-scratch PyTorch reimplementation of [PointNet](https://arxiv.org/abs/1612.00593)
(Qi et al., 2017): the first deep network to classify **raw 3D point clouds** directly, with no
voxelization and no multi-view rendering.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dushyantDevl/pointnet-family-pytorch/blob/main/PointNet.ipynb)

![demo](pointnet_demo.gif)

## Results (ModelNet40)

| Model | Test accuracy |
|---|---|
| PointNet, no T-Net (v1) | 85.5% |
| PointNet + T-Net (v2)   | 86.5% |

~0.8M parameters; trains in minutes on a free Colab T4.

![predictions](predictions.png)
*Predictions on random test shapes (green = correct, red = wrong).*

## What's in the notebook

- **v1**: the core architecture, shared per-point MLP → symmetric max-pool → classifier
- **v2**: adds T-Net input/feature alignment plus an orthogonality regularizer
- Training curves, a prediction grid, and rotating / materializing point-cloud GIFs

## Run it

1. Click **Open in Colab** above
2. **Runtime > Change runtime type > GPU**
3. Run top to bottom. The first run downloads and processes ModelNet40 (about 10 to 30 min,
   one-time, cached to Google Drive); every later run loads it instantly.

## Key concepts (the non-obvious bits)

The interesting part of PointNet isn't the layers, it's *why* they're arranged this way.
 
- **Permutation invariance.** A point cloud is an unordered *set*: shuffle the points and it's
  the same shape, so the output must not depend on order. This is the opposite of a CNN, which
  depends entirely on a fixed pixel grid. PointNet enforces it with a **symmetric function**
  (max-pool), whose result is identical regardless of input order.
- **Shared weights don't mean identical outputs.** The same per-point MLP runs on every point (a
  $1\times1$ conv). Like one metal detector swept across a field: the device is fixed, but its response
  varies with what's beneath it. Spatial information emerges from *which* points win the
  max-pool, not from per-point weights.
- **Robustness from the max-pool.** Because the global feature is an element-wise max, it's
  determined by a small set of "critical" points. Noise or missing points that don't beat the
  existing maxima are simply ignored, which is why PointNet degrades gracefully.
- **T-Net = straighten the page.** A mini-network predicts a rotation matrix to canonicalize the
  input before processing. It rotates but doesn't translate (translation is removed by centering
  the cloud), and an orthogonality penalty keeps its matrix a clean rotation (`A @ A^T = I`) so
  it doesn't distort features.

## Series

This repo covers **PointNet** and, coming next, **PointNet++** (its local-neighborhood
successor). Both lead up to my main project, built on **Point Transformer**, which lives in a
separate repo. The through-line: PointNet learns a single global feature with no local structure,
PointNet++ adds hierarchical local neighborhoods, and Point Transformer replaces the
hand-designed aggregation with learned attention over those neighborhoods.

# PointNet family, from scratch

Clean, from-scratch PyTorch reimplementations of [PointNet](https://arxiv.org/abs/1612.00593) and
[PointNet++](https://arxiv.org/abs/1706.02413) (Qi et al., 2017), the two papers that made deep
learning on **raw 3D point clouds** work, with no voxelization and no multi-view rendering.

Both are trained on the same ModelNet40 pipeline, so the numbers are directly comparable.

| Notebook | |
|---|---|
| **PointNet** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dushyantDevl/pointnet-family-pytorch/blob/main/PointNet.ipynb) |
| **PointNet++** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dushyantDevl/pointnet-family-pytorch/blob/main/PointNet2.ipynb) |

![demo](pointnet2_demo.gif)

## Results (ModelNet40, 1024 points, coordinates only)

| Model | Test accuracy | Paper |
|---|---|---|
| PointNet, no T-Net | 85.5% | 87.1% |
| PointNet + T-Net | 86.5% | 89.2% |
| PointNet++ SSG (single-scale grouping) | 89.2% | - |
| **PointNet++ MSG (multi-scale grouping)** | **90.3%** | 90.7% |

Each step is the paper's own contribution showing up in the numbers: adding the T-Net alignment
buys about a point, and adding **local neighborhood hierarchy** (PointNet++) buys nearly four.
Multi-scale grouping adds another point on top of single-scale.

Trained with rotation, scaling, translation, jitter, and random point dropout. Without the
heavier augmentation, PointNet++ overfits: train accuracy reaches 93% while test stalls near 87%.

![predictions](predictions_pointnet2.png)

*PointNet++ predictions on random test shapes (green = correct, red = wrong).*

## What's in the repo

- **`PointNet.ipynb`** - the core architecture (shared per-point MLP, symmetric max-pool,
  classifier), then T-Net input/feature alignment with an orthogonality regularizer.
- **`PointNet2.ipynb`** - farthest point sampling, ball query, and the Set Abstraction layer,
  built up into the SSG classifier, plus the multi-scale (MSG) variant.
- Training curves, prediction grids, and rotating / materializing point-cloud GIFs for both.

The geometric operations (farthest point sampling, ball query) are implemented directly rather
than calling PyTorch Geometric's compiled versions, so the sample-group-aggregate mechanics stay
visible. That costs speed: production code should use the compiled ops.

## Run it

1. Click an **Open in Colab** badge above (the notebooks also auto-detect Kaggle and local runs)
2. **Runtime > Change runtime type > GPU**
3. Run top to bottom. The first run downloads and processes ModelNet40 (10 to 30 minutes,
   one-time, then cached); later runs load it instantly.

## Key concepts

### PointNet: how do you feed a *set* to a neural network?

- **Permutation invariance.** A point cloud is an unordered set: shuffle the points and it is the
  same shape, so the output must not depend on order. This is the opposite of a CNN, which
  depends entirely on a fixed pixel grid. PointNet enforces it with a **symmetric function**
  (max-pool), whose result is identical regardless of input order.
- **Shared weights do not mean identical outputs.** The same per-point MLP runs on every point (a
  1x1 conv). Like one metal detector swept across a field: the device is fixed, but its response
  varies with what is beneath it. Spatial information emerges from *which* points win the
  max-pool, not from per-point weights.
- **Robustness from the max-pool.** The global feature is an element-wise max, so it is determined
  by a small set of "critical" points. Noise or missing points that do not beat the existing
  maxima are simply ignored, which is why PointNet degrades gracefully.
- **T-Net = straighten the page.** A mini-network predicts a rotation matrix to canonicalize the
  input. It rotates but does not translate (translation is removed by centering the cloud), and an
  orthogonality penalty keeps the matrix a clean rotation (`A @ A^T = I`) so it does not distort
  features.

### PointNet++: what PointNet was missing

- **No local neighborhoods.** PointNet goes straight from per-point features to one global
  max-pool, so it never sees local geometry. It is a CNN with no conv layers, only global pooling.
- **Set Abstraction is the fix.** Sample centroids with farthest point sampling, group each
  centroid's neighbors with ball query, then run a mini-PointNet on each region. Stack these and
  the point count shrinks while features richen and the receptive field grows, exactly like a
  CNN's conv-and-pool stack.
- **Localize before encoding.** Neighbor coordinates are made relative to their centroid, so a
  learned local pattern means the same thing wherever it appears in the cloud.
- **Ball query, not kNN.** Fixed radius means fixed physical scale, so local features stay
  comparable across regions. kNN would instead fix the neighbor count and let the scale drift.
- **Multi-scale grouping for non-uniform density.** Real scans are dense up close and sparse far
  away, because a fixed angular step between beams spreads them further apart with distance. MSG
  groups at several radii and concatenates the features, so the network can lean on whichever
  scale actually has signal. Random point dropout during training teaches it to make that choice.

## Series

These two lead up to my main project, built on **Point Transformer**, which lives in a separate
repo. The through-line: PointNet learns a single global feature with no local structure,
PointNet++ adds the hierarchical local neighborhoods it was missing, and Point Transformer keeps
that sample-group-aggregate skeleton but replaces the fixed max-pool with learned self-attention
over each neighborhood.
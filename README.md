# WMFusion: Infrared and Visible Image Fusion via Wavelet-domain Mamba

Official implementation of **WMFusion**, a wavelet-domain Mamba framework for infrared-visible image fusion.

> Paper: *WMFusion: Infrared and Visible Image Fusion via Wavelet Mamba*

## Overview

WMFusion decomposes dual-stream features into low-frequency structural components and high-frequency detail components using a fixed Haar discrete wavelet transform (DWT). Low-frequency cross-modal context is modeled with selective state-space (Mamba/SS2D) blocks, while salient high-frequency responses are preserved through band-wise hard selection. A Weighted Fusion Head, Source-Guided Range Adaptation (SGRA), and an edge-aware Detail Adapter further refine the fused image.

## Installation

```bash
pip install -r requirements.txt
```

> **Note:** `causal-conv1d`, `mamba-ssm`, and `triton` are required by the Mamba backend (Linux + CUDA only). On macOS / Windows, skip these three packages and set `model.backend: conv` in `configs/wmfusion.yaml`.

Tested on Ubuntu 22.04, Python 3.11, CUDA 11.7.

## Quick Start — Inference

1. **Download the pre-trained checkpoint** and place it at `checkpoints/model.pt`.

2. **Prepare your IR and visible image pairs** in two directories.

3. **Run inference:**

```bash
python infer.py \
    --ckpt checkpoints/model.pt \
    --ir-dir /path/to/ir_images/ \
    --vis-dir /path/to/vis_images/ \
    --output-dir results/
```

For a single image pair:

```bash
python infer.py \
    --ckpt checkpoints/model.pt \
    --ir-path /path/to/ir.png \
    --vis-path /path/to/vis.png \
    --output-dir results/
```

## Repository Structure

```
├── infer.py                 # Inference entry point
├── configs/
│   └── wmfusion.yaml        # Model & runtime configuration
├── wmfusion/                # Source package
│   ├── models/              # Model architecture
│   ├── data/                # Data loading
│   ├── losses/              # Loss functions
│   └── utils/               # Checkpoint, image I/O, misc helpers
├── checkpoints/             # Place pre-trained weights here
├── samples/                 # Example fusion results
└── requirements.txt          # Dependencies
```

## Model Configuration

The model architecture is controlled by `configs/wmfusion.yaml`. Key options:

| Option | Description |
|---|---|
| `model.backend` | `mamba_ssm` (Linux/CUDA) or `conv` (cross-platform) |
| `model.head.type` | Fusion head variant (`weighted`) |
| `model.range_adapter.enabled` | Enable SGRA |
| `model.detail_adapter.enabled` | Enable edge-aware Detail Adapter |

## Citation

If you use WMFusion in your research, please cite our paper:

```bibtex
@inproceedings{wmfusion,
  title     = {WMFusion: Infrared and Visible Image Fusion via Wavelet Mamba},
  author    = {},
  booktitle = {},
  year      = {}
}
```

## License

This project is released under the [MIT License](LICENSE).

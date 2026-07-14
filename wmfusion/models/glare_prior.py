from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_valid_odd_kernel(kernel_size: int) -> int:
    kernel_size = max(int(kernel_size), 1)
    if kernel_size % 2 == 0:
        kernel_size += 1
    return kernel_size


class GrayHybridGlarePrior(nn.Module):
    def __init__(
        self,
        gamma: float = 1.5,
        peak_kernel: int = 7,
        halo_kernel: int = 31,
        normalize_mode: str = "minmax",
        eps: float = 1e-6,
    ):
        super().__init__()
        if gamma <= 0:
            raise ValueError(f"gamma must be positive. Got {gamma}.")
        if normalize_mode != "minmax":
            raise ValueError(f"Unsupported normalize_mode: {normalize_mode}")
        self.gamma = float(gamma)
        self.peak_kernel = _to_valid_odd_kernel(peak_kernel)
        self.halo_kernel = _to_valid_odd_kernel(halo_kernel)
        self.normalize_mode = normalize_mode
        self.eps = float(eps)

    def _normalize(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor_min = tensor.amin(dim=(-2, -1), keepdim=True)
        tensor_max = tensor.amax(dim=(-2, -1), keepdim=True)
        return (tensor - tensor_min) / (tensor_max - tensor_min + self.eps)

    def _fit_kernel(self, kernel_size: int, tensor: torch.Tensor) -> int:
        height, width = tensor.shape[-2:]
        if min(height, width) <= 1:
            return 1
        max_kernel = max(1, 2 * min(height, width) - 1)
        kernel_size = min(kernel_size, max_kernel)
        if kernel_size % 2 == 0:
            kernel_size = max(1, kernel_size - 1)
        return kernel_size

    def _avg_blur(self, tensor: torch.Tensor, kernel_size: int) -> torch.Tensor:
        kernel_size = self._fit_kernel(kernel_size, tensor)
        if kernel_size <= 1:
            return tensor
        padding = kernel_size // 2
        tensor = F.pad(tensor, (padding, padding, padding, padding), mode="reflect")
        return F.avg_pool2d(tensor, kernel_size=kernel_size, stride=1)

    def forward(self, vis: torch.Tensor) -> torch.Tensor:
        if vis.ndim != 4 or vis.shape[1] != 1:
            raise ValueError(f"Expected VIS tensor with shape Bx1xHxW. Got {tuple(vis.shape)}.")

        bright_score = self._normalize(vis)
        peak_base = torch.relu(bright_score - self._avg_blur(bright_score, self.peak_kernel))
        peak_score = self._normalize(peak_base)
        halo_base = self._avg_blur(bright_score, self.halo_kernel)
        halo_score = self._normalize(halo_base)
        structure_score = 0.5 * peak_score + 0.5 * halo_score
        glare_mask = bright_score.pow(self.gamma) * structure_score
        return glare_mask.clamp(0.0, 1.0)


def build_glare_prior(config: dict[str, Any] | None) -> GrayHybridGlarePrior | None:
    if not config or not config.get("enabled", False):
        return None
    mode = config.get("mode", "hybrid_gray")
    if mode != "hybrid_gray":
        raise ValueError(f"Unsupported glare prior mode: {mode}")
    return GrayHybridGlarePrior(
        gamma=config.get("gamma", 1.5),
        peak_kernel=config.get("peak_kernel", 7),
        halo_kernel=config.get("halo_kernel", 31),
        normalize_mode=config.get("normalize_mode", "minmax"),
    )

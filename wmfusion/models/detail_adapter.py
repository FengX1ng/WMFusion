from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _resolve_group_count(num_channels: int, requested_groups: int) -> int:
    requested_groups = max(1, min(int(requested_groups), num_channels))
    if num_channels % requested_groups == 0:
        return requested_groups
    for groups in range(requested_groups - 1, 0, -1):
        if num_channels % groups == 0:
            return groups
    return 1


def _sobel_kernels(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    kernel_x = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], device=device, dtype=dtype)
    kernel_y = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], device=device, dtype=dtype)
    return kernel_x.view(1, 1, 3, 3), kernel_y.view(1, 1, 3, 3)


def sobel_magnitude(x: torch.Tensor) -> torch.Tensor:
    kernel_x, kernel_y = _sobel_kernels(x.device, x.dtype)
    grad_x = F.conv2d(x, kernel_x, padding=1)
    grad_y = F.conv2d(x, kernel_y, padding=1)
    return torch.sqrt(grad_x.square() + grad_y.square() + 1e-6)


def highpass(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-2] < 2 or x.shape[-1] < 2:
        blur = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
    else:
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        blur = F.avg_pool2d(padded, kernel_size=3, stride=1)
    return x - blur


class DetailAdapter(nn.Module):
    def __init__(
        self,
        in_channels: int = 11,
        hidden_channels: int = 32,
        gamma_init: float = 0.003,
        gamma_max: float = 0.03,
    ):
        super().__init__()
        if not 0.0 < gamma_init < gamma_max:
            raise ValueError("gamma_init must be greater than 0 and less than gamma_max")
        self.gamma_max = float(gamma_max)
        gate_hidden_channels = max(1, hidden_channels // 2)
        self.residual_branch = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_resolve_group_count(hidden_channels, 8), hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_resolve_group_count(hidden_channels, 8), hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1),
        )
        self.gate_branch = nn.Sequential(
            nn.Conv2d(in_channels, gate_hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_hidden_channels, 1, kernel_size=3, padding=1),
        )
        init_ratio = gamma_init / self.gamma_max
        self.gamma_logit = nn.Parameter(torch.tensor(math.log(init_ratio / (1.0 - init_ratio)), dtype=torch.float32))
        self._reset_residual_branch()

    def _reset_residual_branch(self) -> None:
        final_conv = self.residual_branch[-1]
        assert isinstance(final_conv, nn.Conv2d)
        nn.init.zeros_(final_conv.weight)
        if final_conv.bias is not None:
            nn.init.zeros_(final_conv.bias)

    def current_gamma(self) -> torch.Tensor:
        return self.gamma_max * torch.sigmoid(self.gamma_logit.detach())

    def forward(
        self,
        base: torch.Tensor,
        ir: torch.Tensor,
        vis: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        if base.shape != ir.shape or base.shape != vis.shape:
            raise ValueError(f"base, ir, and vis tensors must match. Got {base.shape}, {ir.shape}, and {vis.shape}.")
        ir_grad = sobel_magnitude(ir)
        vis_grad = sobel_magnitude(vis)
        detail_input = torch.cat(
            [
                base,
                ir,
                vis,
                torch.maximum(ir, vis),
                torch.abs(ir - vis),
                sobel_magnitude(base),
                ir_grad,
                vis_grad,
                torch.maximum(ir_grad, vis_grad),
                highpass(ir),
                highpass(vis),
            ],
            dim=1,
        )
        residual = torch.tanh(self.residual_branch(detail_input))
        gate = torch.sigmoid(self.gate_branch(detail_input))
        gamma = self.gamma_max * torch.sigmoid(self.gamma_logit)
        delta = gamma * gate * residual
        fused = torch.clamp(base + delta, 0.0, 1.0)
        if return_aux:
            return fused, {
                "gamma": gamma.detach(),
                "delta_mean_abs": delta.detach().abs().mean(),
            }
        return fused

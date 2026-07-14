from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn


def _resolve_group_count(num_channels: int, requested_groups: int) -> int:
    requested_groups = max(1, min(int(requested_groups), num_channels))
    if num_channels % requested_groups == 0:
        return requested_groups
    for groups in range(requested_groups - 1, 0, -1):
        if num_channels % groups == 0:
            return groups
    return 1


class SourceGuidedRangeAdapter(nn.Module):
    def __init__(
        self,
        in_channels: int = 5,
        hidden_channels: int = 32,
        beta_init: float = 0.02,
        beta_max: float = 0.10,
    ):
        super().__init__()
        if not 0.0 < beta_init < beta_max:
            raise ValueError("beta_init must be greater than 0 and less than beta_max")
        self.beta_max = float(beta_max)
        gate_hidden_channels = max(1, hidden_channels // 2)
        self.residual_branch = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_resolve_group_count(hidden_channels, 8), hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_resolve_group_count(hidden_channels, 8), hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1),
            nn.Tanh(),
        )
        self.gate_branch = nn.Sequential(
            nn.Conv2d(in_channels, gate_hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_hidden_channels, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
        init_ratio = beta_init / self.beta_max
        self.beta_logit = nn.Parameter(torch.tensor(math.log(init_ratio / (1.0 - init_ratio)), dtype=torch.float32))
        self._reset_residual_branch()

    def _reset_residual_branch(self) -> None:
        final_conv = self.residual_branch[-2]
        assert isinstance(final_conv, nn.Conv2d)
        nn.init.zeros_(final_conv.weight)
        if final_conv.bias is not None:
            nn.init.zeros_(final_conv.bias)

    def current_beta(self) -> torch.Tensor:
        return self.beta_max * torch.sigmoid(self.beta_logit.detach())

    def forward(
        self,
        base: torch.Tensor,
        ir: torch.Tensor,
        vis: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        if base.shape != ir.shape or base.shape != vis.shape:
            raise ValueError(f"base, ir, and vis tensors must match. Got {base.shape}, {ir.shape}, and {vis.shape}.")
        adapter_input = torch.cat([base, ir, vis, torch.maximum(ir, vis), torch.abs(ir - vis)], dim=1)
        residual = self.residual_branch(adapter_input)
        gate = self.gate_branch(adapter_input)
        beta = self.beta_max * torch.sigmoid(self.beta_logit)
        delta = beta * residual * gate
        fused = torch.clamp(base + delta, 0.0, 1.0)
        if return_aux:
            return fused, {
                "beta": beta.detach(),
                "delta_mean_abs": delta.detach().abs().mean(),
            }
        return fused

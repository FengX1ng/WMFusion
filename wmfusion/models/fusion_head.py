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


def _build_reconstruct_norm(norm_type: str, num_channels: int, requested_groups: int) -> nn.Module:
    if norm_type == "batch":
        return nn.BatchNorm2d(num_channels)
    if norm_type == "group":
        return nn.GroupNorm(_resolve_group_count(num_channels, requested_groups), num_channels)
    raise ValueError(f"Unsupported reconstruct norm: {norm_type}")


class WeightedFusionHead(nn.Module):
    def __init__(
        self,
        in_channels_list: list[int],
        mid_channels: int = 64,
        out_channels: int = 1,
        head_cfg: dict[str, Any] | None = None,
    ):
        super().__init__()
        head_cfg = dict(head_cfg or {})
        reconstruct_norm = head_cfg.get("reconstruct_norm", "group")
        gn_groups_1 = head_cfg.get("gn_groups_1", 8)
        gn_groups_2 = head_cfg.get("gn_groups_2", 4)
        output_activation = head_cfg.get("output_activation", "sigmoid")
        self.align = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(mid_channels),
                    nn.SiLU(inplace=True),
                )
                for channels in in_channels_list
            ]
        )
        self.weight_mlp = nn.Sequential(
            nn.Linear(mid_channels * len(in_channels_list), mid_channels),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, len(in_channels_list)),
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, groups=mid_channels, bias=False),
            nn.Conv2d(mid_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.reconstruct = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            _build_reconstruct_norm(reconstruct_norm, mid_channels, gn_groups_1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels // 2, kernel_size=3, padding=1, bias=False),
            _build_reconstruct_norm(reconstruct_norm, mid_channels // 2, gn_groups_2),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_channels // 2, out_channels, kernel_size=1, bias=True),
        )
        if output_activation == "sigmoid":
            self.output_activation = nn.Sigmoid()
        else:
            raise ValueError(f"Unsupported output activation: {output_activation}")

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        target_size = features[0].shape[-2:]
        aligned = []
        for feature, projection in zip(features, self.align):
            projected = projection(feature)
            if projected.shape[-2:] != target_size:
                projected = F.interpolate(projected, size=target_size, mode="bilinear", align_corners=False)
            aligned.append(projected)
        pooled = torch.cat([F.adaptive_avg_pool2d(feature, 1).flatten(1) for feature in aligned], dim=1)
        weights = F.softmax(self.weight_mlp(pooled), dim=1)
        fused = sum(weights[:, idx].view(-1, 1, 1, 1) * feature for idx, feature in enumerate(aligned))
        fused = fused * self.spatial_attention(fused)
        return self.output_activation(self.reconstruct(fused))


class BoundedRangeFusionHead(nn.Module):
    def __init__(
        self,
        in_channels_list: list[int],
        mid_channels: int = 64,
        out_channels: int = 1,
        head_cfg: dict[str, Any] | None = None,
    ):
        super().__init__()
        head_cfg = dict(head_cfg or {})
        reconstruct_norm = head_cfg.get("reconstruct_norm", "group")
        gn_groups_1 = head_cfg.get("gn_groups_1", 8)
        gn_groups_2 = head_cfg.get("gn_groups_2", 4)
        residual_alpha_init = float(head_cfg.get("residual_alpha_init", 0.03))
        self.residual_alpha_max = float(head_cfg.get("residual_alpha_max", 0.15))
        detail_gate = head_cfg.get("detail_gate", "feature")
        if detail_gate != "feature":
            raise ValueError(f"Unsupported detail_gate: {detail_gate}")
        if not 0.0 < residual_alpha_init < self.residual_alpha_max:
            raise ValueError("residual_alpha_init must be greater than 0 and less than residual_alpha_max")

        self.align = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(mid_channels),
                    nn.SiLU(inplace=True),
                )
                for channels in in_channels_list
            ]
        )
        self.weight_mlp = nn.Sequential(
            nn.Linear(mid_channels * len(in_channels_list), mid_channels),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, len(in_channels_list)),
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, groups=mid_channels, bias=False),
            nn.Conv2d(mid_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.reconstruct = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_channels // 2, out_channels, kernel_size=1, bias=True),
        )
        self.residual_branch = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            _build_reconstruct_norm(reconstruct_norm, mid_channels, gn_groups_1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels // 2, kernel_size=3, padding=1, bias=False),
            _build_reconstruct_norm(reconstruct_norm, mid_channels // 2, gn_groups_2),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_channels // 2, out_channels, kernel_size=1, bias=True),
        )
        self.detail_gate = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels // 2, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_channels // 2, out_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        init_ratio = residual_alpha_init / self.residual_alpha_max
        self.alpha_logit = nn.Parameter(torch.tensor(math.log(init_ratio / (1.0 - init_ratio)), dtype=torch.float32))
        self._reset_residual_branch()

    def _reset_residual_branch(self) -> None:
        final_conv = self.residual_branch[-1]
        assert isinstance(final_conv, nn.Conv2d)
        nn.init.zeros_(final_conv.weight)
        if final_conv.bias is not None:
            nn.init.zeros_(final_conv.bias)

    def current_alpha(self) -> torch.Tensor:
        return self.residual_alpha_max * torch.sigmoid(self.alpha_logit.detach())

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        target_size = features[0].shape[-2:]
        aligned = []
        for feature, projection in zip(features, self.align):
            projected = projection(feature)
            if projected.shape[-2:] != target_size:
                projected = F.interpolate(projected, size=target_size, mode="bilinear", align_corners=False)
            aligned.append(projected)
        pooled = torch.cat([F.adaptive_avg_pool2d(feature, 1).flatten(1) for feature in aligned], dim=1)
        weights = F.softmax(self.weight_mlp(pooled), dim=1)
        fused_feature = sum(weights[:, idx].view(-1, 1, 1, 1) * feature for idx, feature in enumerate(aligned))
        fused_feature = fused_feature * self.spatial_attention(fused_feature)

        base = torch.sigmoid(self.reconstruct(fused_feature))
        residual = torch.tanh(self.residual_branch(fused_feature))
        gate = self.detail_gate(fused_feature)
        alpha = self.residual_alpha_max * torch.sigmoid(self.alpha_logit)
        out = base + alpha * residual * gate
        return out.clamp(0.0, 1.0)


def build_fusion_head(
    in_channels_list: list[int],
    mid_channels: int = 64,
    out_channels: int = 1,
    head_cfg: dict[str, Any] | None = None,
) -> nn.Module:
    head_cfg = dict(head_cfg or {})
    head_type = head_cfg.get("type", "weighted")
    if head_type == "weighted":
        return WeightedFusionHead(in_channels_list, mid_channels=mid_channels, out_channels=out_channels, head_cfg=head_cfg)
    if head_type == "bounded_range":
        return BoundedRangeFusionHead(in_channels_list, mid_channels=mid_channels, out_channels=out_channels, head_cfg=head_cfg)
    raise ValueError(f"Unsupported fusion head type: {head_type}")

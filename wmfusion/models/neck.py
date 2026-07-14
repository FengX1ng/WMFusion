from __future__ import annotations

import torch
import torch.nn as nn

from .common import C2f, ConvBNAct
from .wavelet import IDWT2D


class IDWTReconstruction(nn.Module):
    def __init__(self, stage_dims: list[int]):
        super().__init__()
        self.idwt = IDWT2D()
        self.refine = nn.ModuleList([C2f(dim, dim, repeats=2) for dim in stage_dims])
        self.low_merge = nn.ModuleList(
            [
                nn.Sequential(
                    ConvBNAct(dim * 2, dim, kernel=1, padding=0),
                    ConvBNAct(dim, dim, kernel=3, padding=1),
                )
                for dim in stage_dims
            ]
        )

    def forward(
        self,
        fused_features: list[dict[str, torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor] | str]],
    ) -> list[torch.Tensor]:
        outputs = []
        for feature, refine, low_merge in zip(fused_features, self.refine, self.low_merge):
            ll = feature["ll"]
            high = feature["h"]
            ll_vis = feature["ll_vis"]
            ll_ir = feature["ll_ir"]
            assert isinstance(ll, torch.Tensor)
            assert isinstance(high, tuple)
            assert isinstance(ll_vis, torch.Tensor)
            assert isinstance(ll_ir, torch.Tensor)
            spatial = self.idwt(ll, *high)
            spatial = refine(spatial)
            low_context = low_merge(torch.cat([ll_vis, ll_ir], dim=1))
            low_context = nn.functional.interpolate(low_context, size=spatial.shape[-2:], mode="bilinear", align_corners=False)
            outputs.append(spatial + low_context)
        return outputs


class SpatialBackboneNeck(nn.Module):
    def __init__(self, stage_dims: list[int]):
        super().__init__()
        self.refine = nn.ModuleList([C2f(dim, dim, repeats=2) for dim in stage_dims])
        self.low_merge = nn.ModuleList(
            [
                nn.Sequential(
                    ConvBNAct(dim * 2, dim, kernel=1, padding=0),
                    ConvBNAct(dim, dim, kernel=3, padding=1),
                )
                for dim in stage_dims
            ]
        )

    def forward(
        self,
        fused_features: list[dict[str, torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor] | str]],
    ) -> list[torch.Tensor]:
        outputs = []

        for feature, refine, low_merge in zip(fused_features, self.refine, self.low_merge):
            ll = feature["ll"]
            ll_vis = feature["ll_vis"]
            ll_ir = feature["ll_ir"]

            assert isinstance(ll, torch.Tensor)
            assert isinstance(ll_vis, torch.Tensor)
            assert isinstance(ll_ir, torch.Tensor)

            spatial = refine(ll)

            low_context = low_merge(torch.cat([ll_vis, ll_ir], dim=1))
            if low_context.shape[-2:] != spatial.shape[-2:]:
                low_context = nn.functional.interpolate(
                    low_context,
                    size=spatial.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )

            outputs.append(spatial + low_context)

        return outputs

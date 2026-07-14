from __future__ import annotations

import torch
import torch.nn as nn

from .common import ConvBNAct, maybe_apply_resnet34_stem_init
from .wavelet import DWT2D


class StageEncoder(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvBNAct(c_in, c_out, kernel=3, stride=1),
            ConvBNAct(c_out, c_out, kernel=3, stride=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DWTBackboneStream(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        base_dim: int = 64,
        warm_start: str | None = None,
    ):
        super().__init__()
        stage_dims = [base_dim, base_dim * 2, base_dim * 4]
        self.stage_dims = stage_dims
        self.stem = nn.Sequential(
            ConvBNAct(in_channels, base_dim, kernel=3, stride=2),
            ConvBNAct(base_dim, base_dim, kernel=3, stride=1),
        )
        if warm_start == "resnet34_stem":
            maybe_apply_resnet34_stem_init(self.stem, in_channels)

        self.encoders = nn.ModuleList(
            [
                StageEncoder(base_dim, stage_dims[0]),
                StageEncoder(stage_dims[0], stage_dims[1]),
                StageEncoder(stage_dims[1], stage_dims[2]),
            ]
        )
        self.dwt = DWT2D()

    def forward(self, x: torch.Tensor) -> list[dict[str, torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        x = self.stem(x)
        outputs = []
        scales = ["S1", "S2", "S3"]
        for scale_name, encoder in zip(scales, self.encoders):
            x = encoder(x)
            ll, lh, hl, hh = self.dwt(x)
            outputs.append(
                {
                    "scale": scale_name,
                    "ll": ll,
                    "h": (lh, hl, hh),
                }
            )
            x = ll
        return outputs


class SpatialBackboneStream(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        base_dim: int = 64,
        warm_start: str | None = None,
    ):
        super().__init__()
        stage_dims = [base_dim, base_dim * 2, base_dim * 4]
        self.stage_dims = stage_dims

        self.stem = nn.Sequential(
            ConvBNAct(in_channels, base_dim, kernel=3, stride=2),
            ConvBNAct(base_dim, base_dim, kernel=3, stride=1),
        )
        if warm_start == "resnet34_stem":
            maybe_apply_resnet34_stem_init(self.stem, in_channels)

        self.encoders = nn.ModuleList(
            [
                StageEncoder(base_dim, stage_dims[0]),
                StageEncoder(stage_dims[0], stage_dims[1]),
                StageEncoder(stage_dims[1], stage_dims[2]),
            ]
        )

        self.downsamples = nn.ModuleList(
            [
                nn.Sequential(ConvBNAct(stage_dims[0], stage_dims[0], kernel=3, stride=2)),
                nn.Sequential(ConvBNAct(stage_dims[1], stage_dims[1], kernel=3, stride=2)),
            ]
        )

    def forward(self, x: torch.Tensor) -> list[dict[str, torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        x = self.stem(x)
        outputs = []
        scales = ["S1", "S2", "S3"]

        for idx, (scale_name, encoder) in enumerate(zip(scales, self.encoders)):
            x = encoder(x)

            zero_h = torch.zeros_like(x)
            outputs.append(
                {
                    "scale": scale_name,
                    "ll": x,
                    "h": (zero_h, zero_h, zero_h),
                }
            )

            if idx < len(self.downsamples):
                x = self.downsamples[idx](x)

        return outputs

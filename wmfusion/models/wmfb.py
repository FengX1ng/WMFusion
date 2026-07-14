from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ChannelLayerNorm2d
from .mixers import ConvSS2D, SS2D, build_vss_block


def channel_swap(a: torch.Tensor, b: torch.Tensor, ratio: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
    channels = a.shape[1]
    split = max(1, min(channels - 1, int(channels * ratio))) if channels > 1 else 1
    return torch.cat([a[:, :split], b[:, split:]], dim=1), torch.cat([b[:, :split], a[:, split:]], dim=1)


class DFMPrimaryBranch(nn.Module):
    def __init__(
        self,
        channels: int,
        backend: str = "mamba_ssm",
        d_state: int = 16,
        d_conv: int = 4,
        warm_start: str | None = None,
    ):
        super().__init__()
        if backend not in {"mamba_ssm", "conv"}:
            raise ValueError(f"Unsupported backend '{backend}'. Expected 'mamba_ssm' or 'conv'.")
        self.backend = backend
        self.d_state = d_state
        self.d_conv = d_conv
        self.primary_embed = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=False)
        self.aux_embed = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.primary_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.aux_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        del warm_start
        scan_cls = SS2D if backend == "mamba_ssm" else ConvSS2D
        self.primary_scan = scan_cls(channels, d_state=d_state, d_conv=d_conv, expand=1)
        self.aux_scan = scan_cls(channels, d_state=d_state, d_conv=d_conv, expand=1)
        self.primary_norm = ChannelLayerNorm2d(channels)
        self.aux_norm = ChannelLayerNorm2d(channels)
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

    def forward(self, primary: torch.Tensor, auxiliary: torch.Tensor) -> torch.Tensor:
        primary_content, primary_gate = self.primary_embed(primary).chunk(2, dim=1)
        auxiliary_content = self.aux_embed(auxiliary)

        primary_content = self.primary_norm(self.primary_scan(F.silu(self.primary_conv(primary_content))))
        auxiliary_content = self.aux_norm(self.aux_scan(F.silu(self.aux_conv(auxiliary_content))))

        gate = F.silu(primary_gate)
        fused = self.out_proj(primary_content * gate + auxiliary_content * gate)
        return fused + primary


class LMFB(nn.Module):
    def __init__(
        self,
        channels: int,
        backend: str = "mamba_ssm",
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        warm_start: str | None = None,
        swap_ratio: float = 0.5,
    ):
        super().__init__()
        self.backend = backend
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.swap_ratio = swap_ratio
        self.vis_sfm = build_vss_block(
            channels,
            backend=backend,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            warm_start=warm_start,
        )
        self.ir_sfm = build_vss_block(
            channels,
            backend=backend,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            warm_start=warm_start,
        )
        self.vis_primary_branch = DFMPrimaryBranch(
            channels,
            backend=backend,
            d_state=d_state,
            d_conv=d_conv,
            warm_start=warm_start,
        )
        self.ir_primary_branch = DFMPrimaryBranch(
            channels,
            backend=backend,
            d_state=d_state,
            d_conv=d_conv,
            warm_start=warm_start,
        )
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, vis_ll: torch.Tensor, ir_ll: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        vis_swap, ir_swap = channel_swap(vis_ll, ir_ll, ratio=self.swap_ratio)
        vis_shallow = self.vis_sfm(vis_swap)
        ir_shallow = self.ir_sfm(ir_swap)

        # "primary" and "auxiliary" only describe the gating role inside this branch.
        # They do not imply that one modality is globally more important than the other.
        vis_deep = self.vis_primary_branch(vis_shallow, ir_shallow)
        ir_deep = self.ir_primary_branch(ir_shallow, vis_shallow)
        fused = self.fuse_conv(torch.cat([vis_deep, ir_deep], dim=1))
        return fused, vis_deep, ir_deep


class HFE(nn.Module):
    def __init__(
        self,
        mode: str = "hard",
        channels: int | None = None,
        context_cfg: dict[str, Any] | None = None,
    ):
        super().__init__()
        self.mode = mode
        cfg = dict(context_cfg or {})
        self.context_detach = bool(cfg.get("detach_context", True))
        self.hidden_ratio = float(cfg.get("hidden_ratio", 0.25))
        self.prior_temperature = float(cfg.get("prior_temperature", 8.0))
        self.residual_scale = float(cfg.get("residual_scale", 1.0))
        self.zero_init_last = bool(cfg.get("zero_init_last", True))
        self.eps = 1e-6
        if self.mode == "context_residual":
            if channels is None:
                raise ValueError("channels must be provided when hfe_mode='context_residual'.")
            hidden = max(8, int(channels * self.hidden_ratio))
            self.context_stem = nn.Sequential(
                nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False),
                nn.SiLU(inplace=True),
            )
            self.band_heads = nn.ModuleList([nn.Conv2d(hidden, 1, kernel_size=1) for _ in range(3)])
            if self.zero_init_last:
                for head in self.band_heads:
                    nn.init.zeros_(head.weight)
                    if head.bias is not None:
                        nn.init.zeros_(head.bias)

    def forward(
        self,
        vis_h: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ir_h: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        outputs = []
        context_features = None
        if self.mode == "context_residual":
            if context is None:
                raise ValueError("context must be provided when hfe_mode='context_residual'.")
            if self.context_detach:
                context = context.detach()
            context_features = self.context_stem(context)
        for idx, (vis_band, ir_band) in enumerate(zip(vis_h, ir_h)):
            if self.mode == "hard":
                mask = (vis_band.abs() >= ir_band.abs()).to(vis_band.dtype)
                outputs.append(mask * vis_band + (1.0 - mask) * ir_band)
            elif self.mode == "soft":
                vis_energy = vis_band.abs() + self.eps
                ir_energy = ir_band.abs() + self.eps
                weight_vis = vis_energy / (vis_energy + ir_energy)
                weight_ir = ir_energy / (vis_energy + ir_energy)
                outputs.append(weight_vis * vis_band + weight_ir * ir_band)
            elif self.mode == "context_residual":
                vis_abs = vis_band.abs()
                ir_abs = ir_band.abs()
                prior_ir = ir_abs / (ir_abs + vis_abs + self.eps)
                prior_ir = prior_ir.clamp(1e-4, 1.0 - 1e-4)
                prior_logit = torch.log(prior_ir / (1.0 - prior_ir))
                assert context_features is not None
                delta = self.band_heads[idx](context_features)
                weight_ir = torch.sigmoid(prior_logit * self.prior_temperature + self.residual_scale * delta)
                outputs.append((1.0 - weight_ir) * vis_band + weight_ir * ir_band)
            else:
                raise ValueError(f"Unsupported HFE mode: {self.mode}")
        return tuple(outputs)  # type: ignore[return-value]


class WMFB(nn.Module):
    def __init__(
        self,
        channels: int,
        backend: str = "mamba_ssm",
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        warm_start: str | None = None,
        hfe_mode: str = "hard",
        hfe_context_cfg: dict[str, Any] | None = None,
        glare_alpha: float = 0.15,
    ):
        super().__init__()
        self.backend = backend
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.glare_alpha = float(glare_alpha)
        if not 0.0 <= self.glare_alpha <= 1.0:
            raise ValueError(f"glare_alpha must be in [0, 1]. Got {glare_alpha}.")
        self.lmfb = LMFB(
            channels,
            backend=backend,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            warm_start=warm_start,
        )
        self.hfe = HFE(mode=hfe_mode, channels=channels, context_cfg=hfe_context_cfg)

    def forward(
        self,
        vis_feat: dict[str, torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        ir_feat: dict[str, torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> dict[str, torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor] | str]:
        vis_ll = vis_feat["ll"]
        ir_ll = ir_feat["ll"]
        vis_h = vis_feat["h"]
        ir_h = ir_feat["h"]
        assert isinstance(vis_ll, torch.Tensor) and isinstance(ir_ll, torch.Tensor)
        assert isinstance(vis_h, tuple) and isinstance(ir_h, tuple)
        glare_mask = vis_feat.get("glare_mask")
        if glare_mask is not None:
            assert isinstance(glare_mask, torch.Tensor)
            if glare_mask.shape[-2:] != vis_ll.shape[-2:]:
                glare_mask = F.interpolate(glare_mask, size=vis_ll.shape[-2:], mode="bilinear", align_corners=False)
            glare_mask = glare_mask.clamp(0.0, 1.0)
            vis_ll = vis_ll * (1.0 - self.glare_alpha * glare_mask)
        fused_ll, vis_deep, ir_deep = self.lmfb(vis_ll, ir_ll)
        fused_h = self.hfe(vis_h, ir_h, context=fused_ll)
        return {
            "scale": str(vis_feat["scale"]),
            "ll": fused_ll,
            "h": fused_h,
            "ll_vis": vis_ll,
            "ll_ir": ir_ll,
            "ll_vis_deep": vis_deep,
            "ll_ir_deep": ir_deep,
        }

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.image import pad_to_multiple, unpad_tensor
from .backbone import DWTBackboneStream, SpatialBackboneStream
from .detail_adapter import DetailAdapter
from .fusion_head import build_fusion_head
from .glare_prior import build_glare_prior
from .neck import SpatialBackboneNeck, IDWTReconstruction
from .range_adapter import SourceGuidedRangeAdapter
from .wmfb import WMFB


class WMFusion(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_dim: int = 64,
        backend: str = "mamba_ssm",
        backbone_type: str = "dwt",
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        warm_start: str | None = None,
        pad_multiple: int = 16,
        hfe_mode: str = "hard",
        hfe_context_cfg: dict[str, Any] | None = None,
        glare_prior_cfg: dict[str, Any] | None = None,
        head_cfg: dict[str, Any] | None = None,
        range_adapter_cfg: dict[str, Any] | None = None,
        detail_adapter_cfg: dict[str, Any] | None = None,
    ):
        super().__init__()
        self.backend = backend
        self.backbone_type = backbone_type
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.pad_multiple = pad_multiple
        self.glare_prior_cfg = dict(glare_prior_cfg or {})
        self.glare_prior = build_glare_prior(self.glare_prior_cfg)
        self.glare_prior_detach = bool(self.glare_prior_cfg.get("detach_mask", True))
        self.glare_apply_to = self.glare_prior_cfg.get("apply_to", "vis_ll")
        self.glare_alpha = float(self.glare_prior_cfg.get("alpha", 0.15))
        if self.glare_prior is not None and self.glare_apply_to != "vis_ll":
            raise ValueError(f"Unsupported glare prior target: {self.glare_apply_to}")
        if backbone_type == "dwt":
            backbone_cls = DWTBackboneStream
            neck_cls = IDWTReconstruction
        elif backbone_type == "spatial":
            backbone_cls = SpatialBackboneStream
            neck_cls = SpatialBackboneNeck
        else:
            raise ValueError(f"Unsupported backbone_type '{backbone_type}'. Expected 'dwt' or 'spatial'.")
        self.vis_backbone = backbone_cls(in_channels=in_channels, base_dim=base_dim, warm_start=warm_start)
        self.ir_backbone = backbone_cls(in_channels=in_channels, base_dim=base_dim, warm_start=warm_start)
        stage_dims = self.vis_backbone.stage_dims
        self.wmfbs = nn.ModuleList(
            [
                WMFB(
                    dim,
                    backend=backend,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    warm_start=warm_start,
                    hfe_mode=hfe_mode,
                    hfe_context_cfg=hfe_context_cfg,
                    glare_alpha=self.glare_alpha,
                )
                for dim in stage_dims
            ]
        )
        self.neck = neck_cls(stage_dims)
        self.head = build_fusion_head(
            stage_dims,
            mid_channels=base_dim,
            out_channels=out_channels,
            head_cfg=head_cfg,
        )
        self.range_adapter_cfg = dict(range_adapter_cfg or {})
        if self.range_adapter_cfg.get("enabled", False):
            self.range_adapter = SourceGuidedRangeAdapter(
                in_channels=self.range_adapter_cfg.get("in_channels", 5),
                hidden_channels=self.range_adapter_cfg.get("hidden_channels", 32),
                beta_init=self.range_adapter_cfg.get("beta_init", 0.02),
                beta_max=self.range_adapter_cfg.get("beta_max", 0.10),
            )
        else:
            self.range_adapter = None
        self.detail_adapter_cfg = dict(detail_adapter_cfg or {})
        if self.detail_adapter_cfg.get("enabled", False):
            self.detail_adapter = DetailAdapter(
                in_channels=self.detail_adapter_cfg.get("in_channels", 11),
                hidden_channels=self.detail_adapter_cfg.get("hidden_channels", 32),
                gamma_init=self.detail_adapter_cfg.get("gamma_init", 0.003),
                gamma_max=self.detail_adapter_cfg.get("gamma_max", 0.03),
            )
        else:
            self.detail_adapter = None

    def forward(
        self,
        ir: torch.Tensor,
        vis: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        if ir.shape != vis.shape:
            raise ValueError(f"IR and VIS tensors must match. Got {ir.shape} and {vis.shape}.")

        original_ir = ir
        original_vis = vis
        ir, padding = pad_to_multiple(ir, self.pad_multiple)
        vis, _ = pad_to_multiple(vis, self.pad_multiple)

        vis_features = self.vis_backbone(vis)
        ir_features = self.ir_backbone(ir)
        if self.glare_prior is not None:
            glare_mask = self.glare_prior(original_vis)
            if self.glare_prior_detach:
                glare_mask = glare_mask.detach()
            if padding != (0, 0, 0, 0):
                glare_mask = F.pad(glare_mask, padding, mode="reflect")
            for vis_feature in vis_features:
                vis_ll = vis_feature["ll"]
                assert isinstance(vis_ll, torch.Tensor)
                vis_feature["glare_mask"] = F.interpolate(
                    glare_mask,
                    size=vis_ll.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ).clamp(0.0, 1.0)

        fused_features = [block(vis_feature, ir_feature) for block, vis_feature, ir_feature in zip(self.wmfbs, vis_features, ir_features)]
        multi_scale = self.neck(fused_features)
        base = self.head(multi_scale)
        if base.shape[-2:] != ir.shape[-2:]:
            base = F.interpolate(base, size=ir.shape[-2:], mode="bilinear", align_corners=False)
        base_fused = unpad_tensor(base, padding)
        adapter_aux = None
        if self.range_adapter is not None:
            sgra_fused, adapter_aux = self.range_adapter(base_fused, original_ir, original_vis, return_aux=True)
        else:
            sgra_fused = base_fused
        detail_aux = None
        if self.detail_adapter is not None:
            fused, detail_aux = self.detail_adapter(sgra_fused, original_ir, original_vis, return_aux=True)
        else:
            fused = sgra_fused
        if return_aux:
            return fused, {"base_fused": base_fused, "sgra_fused": sgra_fused, "adapter_aux": adapter_aux, "detail_aux": detail_aux}
        return fused


def build_model(config: dict[str, Any]) -> WMFusion:
    model_cfg = config.get("model", {})
    return WMFusion(
        in_channels=model_cfg.get("in_channels", 1),
        out_channels=model_cfg.get("out_channels", 1),
        base_dim=model_cfg.get("base_dim", 64),
        backend=model_cfg.get("backend", "mamba_ssm"),
        backbone_type=model_cfg.get("backbone_type", "dwt"),
        d_state=model_cfg.get("d_state", 16),
        d_conv=model_cfg.get("d_conv", 4),
        expand=model_cfg.get("expand", 2),
        warm_start=model_cfg.get("warm_start"),
        pad_multiple=model_cfg.get("pad_multiple", 16),
        hfe_mode=model_cfg.get("hfe_mode", "hard"),
        hfe_context_cfg=model_cfg.get("hfe_context"),
        glare_prior_cfg=model_cfg.get("glare_prior"),
        head_cfg=model_cfg.get("head"),
        range_adapter_cfg=model_cfg.get("range_adapter"),
        detail_adapter_cfg=model_cfg.get("detail_adapter"),
    )

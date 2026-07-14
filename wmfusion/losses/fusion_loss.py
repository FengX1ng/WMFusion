from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.wavelet import DWT2D


def _sobel_kernels(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    kernel_x = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], device=device, dtype=dtype)
    kernel_y = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], device=device, dtype=dtype)
    return kernel_x.view(1, 1, 3, 3), kernel_y.view(1, 1, 3, 3)


def sobel_magnitude(x: torch.Tensor) -> torch.Tensor:
    kernel_x, kernel_y = _sobel_kernels(x.device, x.dtype)
    grad_x = F.conv2d(x, kernel_x, padding=1)
    grad_y = F.conv2d(x, kernel_y, padding=1)
    return torch.sqrt(grad_x.square() + grad_y.square() + 1e-6)


def ssim_score(x: torch.Tensor, y: torch.Tensor, window_size: int = 7) -> torch.Tensor:
    padding = window_size // 2
    mu_x = F.avg_pool2d(x, window_size, stride=1, padding=padding)
    mu_y = F.avg_pool2d(y, window_size, stride=1, padding=padding)
    sigma_x = F.avg_pool2d(x * x, window_size, stride=1, padding=padding) - mu_x.square()
    sigma_y = F.avg_pool2d(y * y, window_size, stride=1, padding=padding) - mu_y.square()
    sigma_xy = F.avg_pool2d(x * y, window_size, stride=1, padding=padding) - mu_x * mu_y
    c1 = 0.01**2
    c2 = 0.03**2
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2) + 1e-6
    )
    return score.mean()


class IVIFFusionLoss(nn.Module):
    def __init__(
        self,
        w_int: float = 1.0,
        w_grad: float = 10.0,
        w_ssim: float = 5.0,
        w_wave: float = 2.0,
        w_wave_ll: float | None = None,
        w_wave_hf: float | None = None,
        intensity_mode: str = "max",
        low_freq_mode: str = "max",
        high_freq_mode: str = "vis",
        ssim_ir_weight: float = 0.5,
        w_contrast: float = 0.0,
        w_dark: float = 0.0,
        w_detail_limit: float = 0.0,
        w_adapter_identity: float = 0.0,
        w_std_soft: float = 0.0,
        w_saturation: float = 0.0,
        saturation_low: float = 0.02,
        saturation_high: float = 0.98,
        w_detail_identity: float = 0.0,
        w_edge_align: float = 0.0,
        w_over_edge: float = 0.0,
        w_local_contrast: float = 0.0,
        local_contrast_patch: int = 32,
        local_contrast_stride: int = 16,
        local_contrast_ratio: float = 0.85,
    ):
        super().__init__()
        self.weights = {
            "intensity": w_int,
            "gradient": w_grad,
            "ssim": w_ssim,
            "wavelet": w_wave,
            "contrast": w_contrast,
            "local_contrast": w_local_contrast,
            "dark": w_dark,
            "detail_limit": w_detail_limit,
            "adapter_identity": w_adapter_identity,
            "std_soft": w_std_soft,
            "saturation": w_saturation,
            "detail_identity": w_detail_identity,
            "edge_align": w_edge_align,
            "over_edge": w_over_edge,
        }
        if not 0.0 <= saturation_low < saturation_high <= 1.0:
            raise ValueError("saturation_low must be >= 0, saturation_high must be <= 1, and low < high")
        self.saturation_low = float(saturation_low)
        self.saturation_high = float(saturation_high)
        self.local_contrast_patch = int(local_contrast_patch)
        self.local_contrast_stride = int(local_contrast_stride)
        self.local_contrast_ratio = float(local_contrast_ratio)
        if self.local_contrast_patch <= 0:
            raise ValueError("local_contrast_patch must be positive")
        if self.local_contrast_stride <= 0:
            raise ValueError("local_contrast_stride must be positive")
        if self.local_contrast_ratio <= 0.0:
            raise ValueError("local_contrast_ratio must be positive")
        self.wavelet_ll_weight = w_wave_ll
        self.wavelet_hf_weight = w_wave_hf
        self.dwt = DWT2D()
        self.intensity_mode = intensity_mode
        self.low_freq_mode = low_freq_mode
        self.high_freq_mode = high_freq_mode
        self.ssim_ir_weight = ssim_ir_weight

    def _high_frequency_target(self, ir_band: torch.Tensor, vis_band: torch.Tensor) -> torch.Tensor:
        if self.high_freq_mode == "vis":
            return vis_band
        if self.high_freq_mode == "abs_max":
            return torch.where(ir_band.abs() >= vis_band.abs(), ir_band, vis_band)
        raise ValueError(f"Unsupported high_freq_mode: {self.high_freq_mode}")

    def contrast_loss(self, fused: torch.Tensor, ir: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
        target = torch.maximum(ir, vis).detach()
        fused_std = fused.std(dim=(2, 3), keepdim=True, unbiased=False)
        target_std = target.std(dim=(2, 3), keepdim=True, unbiased=False)
        loss_std = F.smooth_l1_loss(fused_std, target_std)

        fused_f32 = fused.float()
        ir_f32 = ir.float()
        vis_f32 = vis.float()
        fused_p05 = torch.quantile(fused_f32.flatten(2), 0.05, dim=2).view(-1, 1, 1, 1)
        fused_p95 = torch.quantile(fused_f32.flatten(2), 0.95, dim=2).view(-1, 1, 1, 1)
        ir_p05 = torch.quantile(ir_f32.flatten(2), 0.05, dim=2).view(-1, 1, 1, 1)
        ir_p95 = torch.quantile(ir_f32.flatten(2), 0.95, dim=2).view(-1, 1, 1, 1)
        vis_p05 = torch.quantile(vis_f32.flatten(2), 0.05, dim=2).view(-1, 1, 1, 1)
        vis_p95 = torch.quantile(vis_f32.flatten(2), 0.95, dim=2).view(-1, 1, 1, 1)
        target_p05 = torch.minimum(ir_p05, vis_p05)
        target_p95 = torch.maximum(ir_p95, vis_p95)
        fused_width = fused_p95 - fused_p05
        target_width = target_p95 - target_p05
        loss_range_width = F.relu(0.85 * target_width - fused_width).mean()
        return loss_std + 0.5 * loss_range_width

    def local_contrast_loss(self, fused: torch.Tensor, ir: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
        patch = self.local_contrast_patch
        stride = self.local_contrast_stride
        if fused.shape[-2] < patch or fused.shape[-1] < patch:
            return fused.new_zeros(())

        def patch_std(x: torch.Tensor) -> torch.Tensor:
            patches = F.unfold(x, kernel_size=patch, stride=stride)
            return patches.std(dim=1, unbiased=False)

        fused_std = patch_std(fused)
        ir_std = patch_std(ir.detach())
        vis_std = patch_std(vis.detach())
        target_std = torch.maximum(ir_std, vis_std)
        return F.relu(self.local_contrast_ratio * target_std - fused_std).mean()

    def dark_loss(self, fused: torch.Tensor, ir: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
        fused_f32 = fused.float()
        ir_f32 = ir.float()
        vis_f32 = vis.float()
        fused_p05 = torch.quantile(fused_f32.flatten(2), 0.05, dim=2).view(-1, 1, 1, 1)
        ir_p05 = torch.quantile(ir_f32.flatten(2), 0.05, dim=2).view(-1, 1, 1, 1)
        vis_p05 = torch.quantile(vis_f32.flatten(2), 0.05, dim=2).view(-1, 1, 1, 1)
        target_dark = torch.minimum(ir_p05, vis_p05)
        return F.relu(fused_p05 - target_dark - 0.03).mean()

    def detail_limit_loss(self, fused: torch.Tensor, ir: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
        fused_grad = sobel_magnitude(fused)
        target_grad = torch.maximum(sobel_magnitude(ir), sobel_magnitude(vis))
        return F.relu(fused_grad - 1.2 * target_grad).mean()

    def wavelet_loss(self, fused: torch.Tensor, ir: torch.Tensor, vis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fused_ll, fused_lh, fused_hl, fused_hh = self.dwt(fused)
        vis_ll, vis_lh, vis_hl, vis_hh = self.dwt(vis)
        ir_ll, ir_lh, ir_hl, ir_hh = self.dwt(ir)

        if self.low_freq_mode == "max":
            target_ll = torch.maximum(ir_ll, vis_ll)
        elif self.low_freq_mode == "mean":
            target_ll = 0.5 * ir_ll + 0.5 * vis_ll
        else:
            raise ValueError(f"Unsupported low_freq_mode: {self.low_freq_mode}")
        low_loss = F.l1_loss(fused_ll, target_ll)

        target_lh = self._high_frequency_target(ir_lh, vis_lh)
        target_hl = self._high_frequency_target(ir_hl, vis_hl)
        target_hh = self._high_frequency_target(ir_hh, vis_hh)
        high_loss = F.l1_loss(fused_lh, target_lh) + F.l1_loss(fused_hl, target_hl) + F.l1_loss(fused_hh, target_hh)

        return low_loss, high_loss

    def forward(
        self,
        fused: torch.Tensor,
        ir: torch.Tensor,
        vis: torch.Tensor,
        aux: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if self.intensity_mode == "max":
            target_intensity = torch.maximum(ir, vis)
            loss_intensity = F.l1_loss(fused, target_intensity)
        elif self.intensity_mode == "mean":
            target_intensity = 0.5 * ir + 0.5 * vis
            loss_intensity = F.l1_loss(fused, target_intensity)
        elif self.intensity_mode == "range_l1":
            loss_intensity = F.l1_loss(fused, ir) + F.l1_loss(fused, vis)
        else:
            raise ValueError(f"Unsupported intensity_mode: {self.intensity_mode}")

        target_gradient = torch.maximum(sobel_magnitude(ir), sobel_magnitude(vis))
        loss_gradient = F.l1_loss(sobel_magnitude(fused), target_gradient)

        ir_weight = float(self.ssim_ir_weight)
        vis_weight = 1.0 - ir_weight
        loss_ssim = ir_weight * (1.0 - ssim_score(fused, ir)) + vis_weight * (1.0 - ssim_score(fused, vis))

        loss_wavelet_ll, loss_wavelet_hf = self.wavelet_loss(fused, ir, vis)
        loss_wavelet = loss_wavelet_ll + loss_wavelet_hf
        if self.wavelet_ll_weight is None and self.wavelet_hf_weight is None:
            weighted_wavelet = self.weights["wavelet"] * loss_wavelet
        else:
            wavelet_ll_weight = self.weights["wavelet"] if self.wavelet_ll_weight is None else self.wavelet_ll_weight
            wavelet_hf_weight = self.weights["wavelet"] if self.wavelet_hf_weight is None else self.wavelet_hf_weight
            weighted_wavelet = wavelet_ll_weight * loss_wavelet_ll + wavelet_hf_weight * loss_wavelet_hf
        loss_contrast = self.contrast_loss(fused, ir, vis)
        loss_local_contrast = self.local_contrast_loss(fused, ir, vis)
        loss_dark = self.dark_loss(fused, ir, vis)
        loss_detail_limit = self.detail_limit_loss(fused, ir, vis)
        total = (
            self.weights["intensity"] * loss_intensity
            + self.weights["gradient"] * loss_gradient
            + self.weights["ssim"] * loss_ssim
            + weighted_wavelet
            + self.weights["contrast"] * loss_contrast
            + self.weights["local_contrast"] * loss_local_contrast
            + self.weights["dark"] * loss_dark
            + self.weights["detail_limit"] * loss_detail_limit
        )
        base_fused = None if aux is None else aux.get("base_fused")
        if base_fused is not None:
            loss_adapter_identity = F.l1_loss(fused, base_fused.detach())
            target_std = torch.maximum(ir, vis).detach().std(dim=(2, 3), keepdim=True, unbiased=False)
            fused_std = fused.std(dim=(2, 3), keepdim=True, unbiased=False)
            loss_std_soft = F.relu(0.9 * target_std - fused_std).mean()
            loss_saturation = F.relu(fused - self.saturation_high).mean() + F.relu(self.saturation_low - fused).mean()
            total = (
                total
                + self.weights["adapter_identity"] * loss_adapter_identity
                + self.weights["std_soft"] * loss_std_soft
                + self.weights["saturation"] * loss_saturation
            )
        else:
            loss_adapter_identity = fused.new_zeros(())
            loss_std_soft = fused.new_zeros(())
            loss_saturation = fused.new_zeros(())
        sgra_fused = None if aux is None else aux.get("sgra_fused")
        if sgra_fused is not None:
            loss_detail_identity = F.l1_loss(fused, sgra_fused.detach())
            target_grad = torch.maximum(sobel_magnitude(ir), sobel_magnitude(vis)).detach()
            fused_grad = sobel_magnitude(fused)
            edge_mask = target_grad / (target_grad.mean(dim=(2, 3), keepdim=True) + 1e-6)
            edge_mask = edge_mask.clamp(0, 3) / 3
            loss_edge_align = F.smooth_l1_loss(fused_grad * edge_mask, target_grad * edge_mask)
            loss_over_edge = F.relu(fused_grad - 1.25 * target_grad).mean()
            total = (
                total
                + self.weights["detail_identity"] * loss_detail_identity
                + self.weights["edge_align"] * loss_edge_align
                + self.weights["over_edge"] * loss_over_edge
            )
        else:
            loss_detail_identity = fused.new_zeros(())
            loss_edge_align = fused.new_zeros(())
            loss_over_edge = fused.new_zeros(())
        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_intensity": float(loss_intensity.detach().item()),
            "loss_gradient": float(loss_gradient.detach().item()),
            "loss_ssim": float(loss_ssim.detach().item()),
            "loss_wavelet": float(loss_wavelet.detach().item()),
            "loss_wavelet_ll": float(loss_wavelet_ll.detach().item()),
            "loss_wavelet_hf": float(loss_wavelet_hf.detach().item()),
            "loss_contrast": float(loss_contrast.detach().item()),
            "loss_local_contrast": float(loss_local_contrast.detach().item()),
            "loss_dark": float(loss_dark.detach().item()),
            "loss_detail_limit": float(loss_detail_limit.detach().item()),
            "loss_adapter_identity": float(loss_adapter_identity.detach().item()),
            "loss_std_soft": float(loss_std_soft.detach().item()),
            "loss_saturation": float(loss_saturation.detach().item()),
            "loss_detail_identity": float(loss_detail_identity.detach().item()),
            "loss_edge_align": float(loss_edge_align.detach().item()),
            "loss_over_edge": float(loss_over_edge.detach().item()),
        }
        return total, metrics

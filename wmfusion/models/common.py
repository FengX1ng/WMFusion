from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, kernel: int = 3, stride: int = 1, padding: int | None = None):
        if padding is None:
            padding = kernel // 2
        super().__init__(
            nn.Conv2d(c_in, c_out, kernel, stride, padding, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )


class ChannelLayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)


class Bottleneck(nn.Module):
    def __init__(self, channels: int, shortcut: bool = True):
        super().__init__()
        self.cv1 = ConvBNAct(channels, channels, kernel=3)
        self.cv2 = ConvBNAct(channels, channels, kernel=3)
        self.shortcut = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.shortcut else y


class C2f(nn.Module):
    def __init__(self, c_in: int, c_out: int, repeats: int = 2):
        super().__init__()
        self.cv1 = ConvBNAct(c_in, c_out, kernel=1, padding=0)
        self.blocks = nn.ModuleList([Bottleneck(c_out) for _ in range(repeats)])
        self.cv2 = ConvBNAct(c_out * (repeats + 1), c_out, kernel=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        outputs = [x]
        for block in self.blocks:
            x = block(x)
            outputs.append(x)
        return self.cv2(torch.cat(outputs, dim=1))


def adapt_pretrained_conv_weight(source: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    adapted = source
    if adapted.shape[2:] != target_shape[2:]:
        adapted = F.interpolate(adapted, size=target_shape[2:], mode="bilinear", align_corners=False)

    if adapted.shape[:2] == target_shape[:2]:
        return adapted

    target = source.new_zeros(target_shape)
    out_channels = min(target_shape[0], adapted.shape[0])
    in_channels = min(target_shape[1], adapted.shape[1])
    target[:out_channels, :in_channels] = adapted[:out_channels, :in_channels]
    return target


def maybe_apply_resnet34_stem_init(stem: nn.Module, in_channels: int) -> None:
    try:
        from torchvision.models import ResNet34_Weights, resnet34
    except Exception as exc:  # pragma: no cover - optional path
        warnings.warn(f"ResNet-34 warm start skipped because torchvision is unavailable: {exc}", stacklevel=2)
        return

    try:
        model = resnet34(weights=ResNet34_Weights.DEFAULT)
    except Exception as exc:  # pragma: no cover - optional path
        warnings.warn(f"ResNet-34 warm start skipped because weights could not be loaded: {exc}", stacklevel=2)
        return

    first_conv = None
    first_bn = None
    for module in stem.modules():
        if first_conv is None and isinstance(module, nn.Conv2d):
            first_conv = module
        if first_bn is None and isinstance(module, nn.BatchNorm2d):
            first_bn = module
    if first_conv is None:
        warnings.warn("ResNet-34 warm start skipped because the stem has no convolution layer.", stacklevel=2)
        return

    weight = model.conv1.weight.data
    if in_channels == 1:
        weight = weight.mean(dim=1, keepdim=True)
    elif in_channels != weight.shape[1]:
        warnings.warn(
            f"ResNet-34 warm start skipped because input channels do not match: {in_channels}",
            stacklevel=2,
        )
        return

    conv_weight = adapt_pretrained_conv_weight(weight, first_conv.weight.shape)
    first_conv.weight.data.copy_(conv_weight)

    if first_bn is not None and model.bn1.weight.shape == first_bn.weight.shape:
        first_bn.weight.data.copy_(model.bn1.weight.data)
        first_bn.bias.data.copy_(model.bn1.bias.data)
        first_bn.running_mean.data.copy_(model.bn1.running_mean.data)
        first_bn.running_var.data.copy_(model.bn1.running_var.data)

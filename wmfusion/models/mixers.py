from __future__ import annotations

import torch
import torch.nn as nn


class MambaBackendUnavailable(RuntimeError):
    """Raised when the real Mamba backend is explicitly requested but unavailable."""


def _mamba_install_hint() -> str:
    return (
        "Install a CUDA-compatible PyTorch build first, then install "
        "`causal-conv1d` and `mamba-ssm` with `--no-build-isolation`. "
        "See docs/TRAIN_EXECUTION_AND_SUPERVISION.md for the exact commands."
    )


def _resolve_mamba_cls():
    try:
        from mamba_ssm import Mamba
        return Mamba
    except Exception:
        pass
    try:
        from mamba_ssm.modules.mamba_simple import Mamba
    except Exception as exc:  # pragma: no cover - optional path
        raise MambaBackendUnavailable(
            f"backend='mamba_ssm' was requested, but importing mamba_ssm failed: {exc}. {_mamba_install_hint()}"
        ) from exc
    return Mamba


def _flatten_row_major(x: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = x.shape
    return x.permute(0, 2, 3, 1).reshape(batch, height * width, channels)


def _flatten_col_major(x: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = x.shape
    return x.permute(0, 3, 2, 1).reshape(batch, height * width, channels)


def _restore_col_major(tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
    batch, _, channels = tokens.shape
    return tokens.reshape(batch, width, height, channels).permute(0, 2, 1, 3).reshape(batch, height * width, channels)


class SS2D(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 1):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        mamba_cls = _resolve_mamba_cls()
        self.mambas = nn.ModuleList(
            [mamba_cls(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand) for _ in range(4)]
        )
        self.merge_proj = nn.Linear(d_model * 4, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        seq_lr = _flatten_row_major(x)
        seq_rl = torch.flip(seq_lr, dims=[1])
        seq_tb = _flatten_col_major(x)
        seq_bt = torch.flip(seq_tb, dims=[1])

        outputs = [mamba(sequence) for mamba, sequence in zip(self.mambas, [seq_lr, seq_rl, seq_tb, seq_bt])]
        outputs[1] = torch.flip(outputs[1], dims=[1])
        outputs[3] = torch.flip(outputs[3], dims=[1])
        outputs[2] = _restore_col_major(outputs[2], height, width)
        outputs[3] = _restore_col_major(outputs[3], height, width)

        merged = self.merge_proj(torch.cat(outputs, dim=-1))
        return merged.reshape(batch, height, width, channels).permute(0, 3, 1, 2)


class ConvSS2D(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 1):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        hidden = d_model * expand
        self.block = nn.Sequential(
            nn.Conv2d(d_model, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, d_model, kernel_size=1, bias=False),
            nn.BatchNorm2d(d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class VSSBlock(nn.Module):
    def __init__(self, channels: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.backend = "mamba_ssm"
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        inner_channels = channels * expand
        self.norm = nn.LayerNorm(channels)
        self.in_proj = nn.Linear(channels, inner_channels * 2)
        self.depthwise = nn.Conv2d(inner_channels, inner_channels, kernel_size=3, padding=1, groups=inner_channels)
        self.act = nn.SiLU()
        self.ss2d = SS2D(inner_channels, d_state=d_state, d_conv=d_conv, expand=1)
        self.out_norm = nn.LayerNorm(inner_channels)
        self.out_proj = nn.Linear(inner_channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        batch, channels, height, width = x.shape
        tokens = x.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
        tokens = self.norm(tokens)
        content, gate = self.in_proj(tokens).chunk(2, dim=-1)
        content = content.reshape(batch, height, width, -1).permute(0, 3, 1, 2)
        content = self.act(self.depthwise(content))
        content = self.ss2d(content)
        content = content.permute(0, 2, 3, 1).reshape(batch, height * width, -1)
        content = self.out_norm(content)
        output = self.out_proj(content * self.act(gate))
        output = output.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
        return output + residual


class ConvVSSBlock(nn.Module):
    def __init__(self, channels: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.backend = "conv"
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        inner_channels = channels * expand
        self.norm = nn.LayerNorm(channels)
        self.in_proj = nn.Linear(channels, inner_channels * 2)
        self.depthwise = nn.Conv2d(
            inner_channels,
            inner_channels,
            kernel_size=3,
            padding=1,
            groups=inner_channels,
        )
        self.act = nn.SiLU()
        self.conv_mixer = nn.Sequential(
            nn.Conv2d(inner_channels, inner_channels, kernel_size=3, padding=1, groups=inner_channels, bias=False),
            nn.BatchNorm2d(inner_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(inner_channels, inner_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inner_channels),
        )
        self.out_norm = nn.LayerNorm(inner_channels)
        self.out_proj = nn.Linear(inner_channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        batch, channels, height, width = x.shape

        tokens = x.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
        tokens = self.norm(tokens)

        content, gate = self.in_proj(tokens).chunk(2, dim=-1)
        content = content.reshape(batch, height, width, -1).permute(0, 3, 1, 2)

        content = self.act(self.depthwise(content))
        content = self.conv_mixer(content)

        content = content.permute(0, 2, 3, 1).reshape(batch, height * width, -1)
        content = self.out_norm(content)

        output = self.out_proj(content * self.act(gate))
        output = output.reshape(batch, height, width, channels).permute(0, 3, 1, 2)

        return output + residual


def build_vss_block(
    channels: int,
    backend: str = "mamba_ssm",
    d_state: int = 16,
    d_conv: int = 4,
    expand: int = 2,
    warm_start: str | None = None,
) -> nn.Module:
    del warm_start
    if backend == "mamba_ssm":
        return VSSBlock(channels, d_state=d_state, d_conv=d_conv, expand=expand)
    if backend == "conv":
        return ConvVSSBlock(channels, d_state=d_state, d_conv=d_conv, expand=expand)
    raise ValueError(f"Unsupported backend '{backend}'. Expected 'mamba_ssm' or 'conv'.")

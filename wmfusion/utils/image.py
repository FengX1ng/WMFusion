from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def list_image_files(root: str | Path) -> dict[str, Path]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Image directory does not exist: {root}")
    files: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and is_image_file(path):
            relative = path.relative_to(root)
            key = str(relative.with_suffix(""))
            if key in files:
                raise ValueError(
                    f"Duplicate image stem detected under {root}: '{key}' maps to both "
                    f"{files[key].name} and {path.name}"
                )
            files[key] = path
    return files


def rgb_to_luminance(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[..., 0]
    return 0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2]


def load_image(path: str | Path, force_grayscale: bool = True) -> np.ndarray:
    image = Image.open(path)
    if force_grayscale:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        gray = rgb_to_luminance(array)
        return gray.astype(np.float32)
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return array


def image_to_tensor(image: np.ndarray) -> torch.Tensor:
    if image.ndim == 2:
        return torch.from_numpy(image).unsqueeze(0)
    return torch.from_numpy(image).permute(2, 0, 1)


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    tensor = tensor.detach().cpu().float().clamp(0.0, 1.0)
    if tensor.ndim == 4:
        tensor = tensor[0]
    if tensor.shape[0] == 1:
        return tensor[0].numpy()
    return tensor.permute(1, 2, 0).numpy()


def save_tensor_image(tensor: torch.Tensor, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = tensor_to_image(tensor)
    if array.ndim == 2:
        image = Image.fromarray((array * 255.0).round().astype(np.uint8), mode="L")
    else:
        image = Image.fromarray((array * 255.0).round().astype(np.uint8), mode="RGB")
    image.save(path)


def save_ycbcr_color_fusion(tensor: torch.Tensor, visible_path: str | Path, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = tensor_to_image(tensor)
    if array.ndim == 3:
        array = rgb_to_luminance(array).astype(np.float32)
    fused_y = Image.fromarray((array * 255.0).round().astype(np.uint8), mode="L")

    visible = Image.open(visible_path).convert("RGB")
    if visible.size != fused_y.size:
        visible = visible.resize(fused_y.size, Image.BICUBIC)
    _, cb, cr = visible.convert("YCbCr").split()
    Image.merge("YCbCr", (fused_y, cb, cr)).convert("RGB").save(path)


def paired_crop(
    ir: torch.Tensor,
    vis: torch.Tensor,
    crop_size: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, height, width = ir.shape
    if crop_size <= 0:
        return ir, vis
    pad_h = max(crop_size - height, 0)
    pad_w = max(crop_size - width, 0)
    if pad_h or pad_w:
        padding = (0, pad_w, 0, pad_h)
        ir = F.pad(ir, padding, mode="reflect")
        vis = F.pad(vis, padding, mode="reflect")
        _, height, width = ir.shape
    if height == crop_size and width == crop_size:
        return ir, vis
    max_top = height - crop_size
    max_left = width - crop_size
    if generator is None:
        top = torch.randint(0, max_top + 1, (1,)).item()
        left = torch.randint(0, max_left + 1, (1,)).item()
    else:
        top = torch.randint(0, max_top + 1, (1,), generator=generator).item()
        left = torch.randint(0, max_left + 1, (1,), generator=generator).item()
    return (
        ir[:, top : top + crop_size, left : left + crop_size],
        vis[:, top : top + crop_size, left : left + crop_size],
    )


def paired_random_flip(
    ir: torch.Tensor,
    vis: torch.Tensor,
    p: float = 0.5,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if generator is None:
        horizontal = torch.rand(1).item() < p
        vertical = torch.rand(1).item() < p * 0.5
    else:
        horizontal = torch.rand(1, generator=generator).item() < p
        vertical = torch.rand(1, generator=generator).item() < p * 0.5
    if horizontal:
        ir = torch.flip(ir, dims=[2])
        vis = torch.flip(vis, dims=[2])
    if vertical:
        ir = torch.flip(ir, dims=[1])
        vis = torch.flip(vis, dims=[1])
    return ir, vis


def pad_to_multiple(
    tensor: torch.Tensor,
    multiple: int,
    mode: str = "reflect",
) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    height, width = tensor.shape[-2:]
    pad_h = (multiple - height % multiple) % multiple
    pad_w = (multiple - width % multiple) % multiple
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    if pad_h == 0 and pad_w == 0:
        return tensor, (0, 0, 0, 0)
    return F.pad(tensor, (left, right, top, bottom), mode=mode), (left, right, top, bottom)


def unpad_tensor(tensor: torch.Tensor, padding: tuple[int, int, int, int]) -> torch.Tensor:
    left, right, top, bottom = padding
    height, width = tensor.shape[-2:]
    return tensor[..., top : height - bottom if bottom > 0 else height, left : width - right if right > 0 else width]


def resize_like(tensor: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if tensor.shape[-2:] == reference.shape[-2:]:
        return tensor
    return F.interpolate(tensor, size=reference.shape[-2:], mode="bilinear", align_corners=False)


def moving_average(values: Iterable[float]) -> float:
    values = list(values)
    return float(sum(values) / max(len(values), 1))


def format_seconds(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"

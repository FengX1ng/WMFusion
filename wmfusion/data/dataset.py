from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from ..utils.image import image_to_tensor, list_image_files, load_image, paired_crop, paired_random_flip, resize_like


@dataclass(frozen=True)
class PairSample:
    key: str
    ir_path: Path
    vis_path: Path


@dataclass(frozen=True)
class NamedPairSample:
    dataset_name: str
    key: str
    ir_path: Path
    vis_path: Path


def discover_pairs(ir_dir: str | Path, vis_dir: str | Path) -> list[PairSample]:
    ir_files = list_image_files(ir_dir)
    vis_files = list_image_files(vis_dir)
    ir_keys = set(ir_files)
    vis_keys = set(vis_files)

    missing_in_vis = sorted(ir_keys - vis_keys)
    missing_in_ir = sorted(vis_keys - ir_keys)
    if missing_in_vis or missing_in_ir:
        problems = []
        if missing_in_vis:
            problems.append(f"Missing VIS counterparts for: {missing_in_vis[:5]}")
        if missing_in_ir:
            problems.append(f"Missing IR counterparts for: {missing_in_ir[:5]}")
        raise ValueError("Paired dataset mismatch. " + " | ".join(problems))

    return [PairSample(key=key, ir_path=ir_files[key], vis_path=vis_files[key]) for key in sorted(ir_keys)]


class PairedImageFusionDataset(Dataset):
    def __init__(
        self,
        ir_dir: str | Path,
        vis_dir: str | Path,
        crop_size: int | None = None,
        augment: bool = False,
    ):
        self.samples = discover_pairs(ir_dir, vis_dir)
        self.crop_size = crop_size or 0
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | tuple[int, int]]:
        sample = self.samples[index]
        return _load_sample(sample.ir_path, sample.vis_path, sample.key, self.crop_size, self.augment)


def _load_sample(
    ir_path: Path,
    vis_path: Path,
    name: str,
    crop_size: int,
    augment: bool,
) -> dict[str, torch.Tensor | str | tuple[int, int]]:
    ir = image_to_tensor(load_image(ir_path, force_grayscale=True)).float()
    vis = image_to_tensor(load_image(vis_path, force_grayscale=True)).float()
    original_size = tuple(ir.shape[-2:])
    vis = resize_like(vis.unsqueeze(0), ir.unsqueeze(0)).squeeze(0)

    if crop_size:
        ir, vis = paired_crop(ir, vis, crop_size)
    if augment:
        ir, vis = paired_random_flip(ir, vis)

    return {
        "ir": ir,
        "vis": vis,
        "name": name,
        "original_size": original_size,
    }


def _named_samples(dataset_cfg: dict[str, Any]) -> list[NamedPairSample]:
    dataset_name = str(dataset_cfg["name"])
    return [
        NamedPairSample(dataset_name=dataset_name, key=sample.key, ir_path=sample.ir_path, vis_path=sample.vis_path)
        for sample in discover_pairs(dataset_cfg["ir_dir"], dataset_cfg["vis_dir"])
    ]


class ConcatPairedFusionDataset(Dataset):
    def __init__(
        self,
        datasets: list[dict[str, Any]],
        crop_size: int | None = None,
        augment: bool = False,
    ):
        self.samples = [sample for dataset_cfg in datasets for sample in _named_samples(dataset_cfg)]
        self.crop_size = crop_size or 0
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | tuple[int, int]]:
        sample = self.samples[index]
        return _load_sample(
            sample.ir_path,
            sample.vis_path,
            f"{sample.dataset_name}/{sample.key}",
            self.crop_size,
            self.augment,
        )


class BalancedMixedFusionDataset(Dataset):
    def __init__(
        self,
        datasets: list[dict[str, Any]],
        crop_size: int | None = None,
        augment: bool = False,
        seed: int = 3407,
    ):
        self.crop_size = crop_size or 0
        self.augment = augment
        self.seed = int(seed)
        self.dataset_samples: list[tuple[str, list[NamedPairSample], int]] = []
        for dataset_cfg in datasets:
            samples = _named_samples(dataset_cfg)
            samples_per_epoch = int(dataset_cfg["samples_per_epoch"])
            if samples_per_epoch <= 0:
                raise ValueError(f"samples_per_epoch must be positive for {dataset_cfg['name']}")
            self.dataset_samples.append((str(dataset_cfg["name"]), samples, samples_per_epoch))
        self.indices: list[NamedPairSample] = []
        self.set_epoch(0)

    def __len__(self) -> int:
        return sum(samples_per_epoch for _, _, samples_per_epoch in self.dataset_samples)

    def set_epoch(self, epoch: int) -> None:
        selected: list[NamedPairSample] = []
        for dataset_name, samples, samples_per_epoch in self.dataset_samples:
            if not samples:
                raise ValueError(f"Dataset {dataset_name} has no samples")
            rng = random.Random(f"{self.seed}:{epoch}:{dataset_name}")
            if samples_per_epoch <= len(samples):
                selected.extend(rng.sample(samples, samples_per_epoch))
            else:
                selected.extend(rng.choice(samples) for _ in range(samples_per_epoch))
        rng = random.Random(f"{self.seed}:{epoch}:mixed")
        rng.shuffle(selected)
        self.indices = selected

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | tuple[int, int]]:
        sample = self.indices[index]
        return _load_sample(
            sample.ir_path,
            sample.vis_path,
            f"{sample.dataset_name}/{sample.key}",
            self.crop_size,
            self.augment,
        )

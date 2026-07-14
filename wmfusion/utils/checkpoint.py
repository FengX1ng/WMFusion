from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_checkpoint(state: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
    allow_unsafe: bool = False,
) -> dict[str, Any]:
    load_kwargs = {"map_location": map_location}
    if not allow_unsafe:
        load_kwargs["weights_only"] = True
    return torch.load(Path(path), **load_kwargs)

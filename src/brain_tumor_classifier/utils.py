from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch


def ensure_directory(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(payload: dict | list, path: str | Path) -> None:
    path = Path(path)
    ensure_directory(path.parent)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_checkpoint(path: str | Path, device: torch.device) -> dict:
    return torch.load(Path(path), map_location=device, weights_only=False)


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    class_names: list[str],
    config: dict[str, object],
    architecture: str,
    metrics: dict[str, object],
) -> None:
    path = Path(path)
    ensure_directory(path.parent)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "config": config,
            "architecture": architecture,
            "metrics": metrics,
        },
        path,
    )


def resolve_device(device_name: str | None) -> torch.device:
    if device_name:
        return torch.device(device_name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(slots=True)
class ProjectConfig:
    data_dir: Path = Path("data/raw/brain_tumor_mri")
    output_dir: Path = Path("artifacts")
    architecture: str = "resnet18"
    image_size: int = 224
    batch_size: int = 32
    epochs: int = 15
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    val_split: float = 0.15
    num_workers: int = 0
    seed: int = 42
    pretrained: bool = False
    patience: int = 4

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        for key, value in payload.items():
            if isinstance(value, Path):
                payload[key] = str(value)
        return payload


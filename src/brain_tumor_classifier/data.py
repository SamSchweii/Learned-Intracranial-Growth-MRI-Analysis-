from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(slots=True)
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    class_names: list[str]


def build_train_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.08, contrast=0.08),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_eval_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_rgb_image(image_path: str | Path) -> Image.Image:
    return Image.open(image_path).convert("RGB")


def preprocess_single_image(image: Image.Image, image_size: int) -> torch.Tensor:
    transform = build_eval_transform(image_size)
    return transform(image)


def resolve_dataset_root(data_dir: str | Path) -> Path:
    data_dir = Path(data_dir)
    if (data_dir / "Training").is_dir() and (data_dir / "Testing").is_dir():
        return data_dir

    if data_dir.is_dir():
        nested_matches = [
            child
            for child in sorted(data_dir.iterdir())
            if child.is_dir() and (child / "Training").is_dir() and (child / "Testing").is_dir()
        ]
        if len(nested_matches) == 1:
            return nested_matches[0]

    raise FileNotFoundError(
        f"Expected Kaggle dataset folders under {data_dir}. "
        "The directory must contain Training/ and Testing/, either directly or inside one nested folder."
    )


def _validate_dataset_dirs(data_dir: Path) -> tuple[Path, Path]:
    data_dir = resolve_dataset_root(data_dir)
    training_dir = data_dir / "Training"
    testing_dir = data_dir / "Testing"

    missing = [path for path in (training_dir, testing_dir) if not path.is_dir()]
    if missing:
        formatted = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"Expected Kaggle dataset folders at {formatted}. "
            "Download and extract the dataset under data/raw/brain_tumor_mri."
        )

    return training_dir, testing_dir


def _split_train_val_indices(
    samples: list[tuple[str, int]], val_split: float, seed: int
) -> tuple[list[int], list[int]]:
    grouped_indices: dict[int, list[int]] = defaultdict(list)
    for index, (_, class_index) in enumerate(samples):
        grouped_indices[class_index].append(index)

    rng = random.Random(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []

    for class_index in sorted(grouped_indices):
        class_members = grouped_indices[class_index]
        rng.shuffle(class_members)

        if len(class_members) < 2 or val_split <= 0:
            train_indices.extend(class_members)
            continue

        val_count = max(1, int(round(len(class_members) * val_split)))
        val_count = min(val_count, len(class_members) - 1)

        val_indices.extend(class_members[:val_count])
        train_indices.extend(class_members[val_count:])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def _build_loader(dataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def create_data_bundle(
    data_dir: str | Path,
    image_size: int,
    batch_size: int,
    val_split: float,
    num_workers: int,
    seed: int,
) -> DataBundle:
    data_dir = Path(data_dir)
    training_dir, testing_dir = _validate_dataset_dirs(data_dir)

    reference_dataset = datasets.ImageFolder(training_dir)
    train_indices, val_indices = _split_train_val_indices(
        reference_dataset.samples, val_split=val_split, seed=seed
    )

    train_dataset = datasets.ImageFolder(training_dir, transform=build_train_transform(image_size))
    val_dataset = datasets.ImageFolder(training_dir, transform=build_eval_transform(image_size))
    test_dataset = datasets.ImageFolder(testing_dir, transform=build_eval_transform(image_size))

    if train_dataset.class_to_idx != test_dataset.class_to_idx:
        raise ValueError("Training and testing folders do not share the same class mapping.")

    class_names = list(train_dataset.classes)

    return DataBundle(
        train_loader=_build_loader(
            Subset(train_dataset, train_indices),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        ),
        val_loader=_build_loader(
            Subset(val_dataset, val_indices),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
        test_loader=_build_loader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
        class_names=class_names,
    )


def create_test_loader(
    data_dir: str | Path, image_size: int, batch_size: int, num_workers: int
) -> tuple[DataLoader, list[str]]:
    data_dir = Path(data_dir)
    _, testing_dir = _validate_dataset_dirs(data_dir)
    test_dataset = datasets.ImageFolder(testing_dir, transform=build_eval_transform(image_size))
    return (
        _build_loader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
        list(test_dataset.classes),
    )

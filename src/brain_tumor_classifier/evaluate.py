from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm.auto import tqdm

from brain_tumor_classifier.data import create_test_loader
from brain_tumor_classifier.model import build_model
from brain_tumor_classifier.utils import load_checkpoint, resolve_device, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained brain tumor classifier.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def compute_metrics(confusion: np.ndarray, class_names: list[str]) -> dict[str, object]:
    total = int(confusion.sum())
    accuracy = float(np.trace(confusion) / total) if total else 0.0

    per_class: dict[str, dict[str, float | int]] = {}
    precision_values = []
    recall_values = []
    f1_values = []

    for index, class_name in enumerate(class_names):
        true_positive = int(confusion[index, index])
        false_positive = int(confusion[:, index].sum() - true_positive)
        false_negative = int(confusion[index, :].sum() - true_positive)
        support = int(confusion[index, :].sum())

        precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
        recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
        f1_score = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1_score)

        per_class[class_name] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
            "support": support,
        }

    macro_avg = {
        "precision": float(np.mean(precision_values)) if precision_values else 0.0,
        "recall": float(np.mean(recall_values)) if recall_values else 0.0,
        "f1_score": float(np.mean(f1_values)) if f1_values else 0.0,
    }

    return {
        "accuracy": accuracy,
        "macro_avg": macro_avg,
        "per_class": per_class,
    }


def plot_confusion_matrix(confusion: np.ndarray, class_names: list[str], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(confusion, cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set_xticks(range(len(class_names)), labels=class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), labels=class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Test Confusion Matrix")

    threshold = confusion.max() / 2 if confusion.size else 0
    for row in range(confusion.shape[0]):
        for column in range(confusion.shape[1]):
            value = int(confusion[row, column])
            color = "white" if value > threshold else "black"
            ax.text(column, row, value, ha="center", va="center", color=color)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    data_dir: str | Path | None = None,
    batch_size: int | None = None,
    num_workers: int = 0,
    device_name: str | None = None,
) -> dict[str, object]:
    checkpoint_path = Path(checkpoint_path)
    device = resolve_device(device_name)
    checkpoint = load_checkpoint(checkpoint_path, device=device)
    checkpoint_config = checkpoint.get("config", {})
    data_dir = Path(data_dir or checkpoint_config.get("data_dir", "data/raw/brain_tumor_mri"))
    image_size = int(checkpoint_config.get("image_size", 224))
    batch_size = int(batch_size or checkpoint_config.get("batch_size", 32))
    architecture = checkpoint["architecture"]
    class_names = checkpoint["class_names"]

    model = build_model(
        num_classes=len(class_names),
        architecture=architecture,
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_loader, discovered_classes = create_test_loader(
        data_dir=data_dir,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    if discovered_classes != class_names:
        raise ValueError(
            "The checkpoint class order does not match the dataset class order. "
            f"Checkpoint: {class_names}; Dataset: {discovered_classes}"
        )

    confusion = np.zeros((len(class_names), len(class_names)), dtype=np.int64)

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="test", leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            predictions = logits.argmax(dim=1)

            for actual, predicted in zip(labels.cpu().tolist(), predictions.cpu().tolist()):
                confusion[actual, predicted] += 1

    metrics = compute_metrics(confusion, class_names)

    output_dir = checkpoint_path.parent
    save_json(metrics, output_dir / "test_metrics.json")
    plot_confusion_matrix(confusion, class_names, output_dir / "confusion_matrix.png")

    return {
        "metrics": metrics,
        "confusion_matrix": confusion.tolist(),
        "output_dir": output_dir,
        "class_names": class_names,
        "device": str(device),
    }


def main() -> None:
    args = parse_args()
    result = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device_name=args.device,
    )
    metrics = result["metrics"]
    output_dir = result["output_dir"]

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    for class_name, class_metrics in metrics["per_class"].items():
        print(
            f"{class_name}: precision {class_metrics['precision']:.4f}, "
            f"recall {class_metrics['recall']:.4f}, f1 {class_metrics['f1_score']:.4f}"
        )
    print(f"Saved metrics to {output_dir / 'test_metrics.json'}")


if __name__ == "__main__":
    main()

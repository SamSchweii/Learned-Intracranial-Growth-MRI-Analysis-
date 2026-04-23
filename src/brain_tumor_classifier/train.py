from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

from brain_tumor_classifier.config import ProjectConfig
from brain_tumor_classifier.data import create_data_bundle
from brain_tumor_classifier.engine import run_eval_epoch, run_train_epoch
from brain_tumor_classifier.model import SUPPORTED_ARCHITECTURES, build_model
from brain_tumor_classifier.utils import (
    ensure_directory,
    resolve_device,
    save_checkpoint,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a brain tumor MRI classifier.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/brain_tumor_mri"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--architecture", choices=SUPPORTED_ARCHITECTURES, default="resnet18")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Use ImageNet weights when available. This may require an internet download.",
    )
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def plot_history(history: list[dict[str, float]], output_path: Path) -> None:
    epochs = [entry["epoch"] for entry in history]
    train_loss = [entry["train_loss"] for entry in history]
    val_loss = [entry["val_loss"] for entry in history]
    train_acc = [entry["train_accuracy"] for entry in history]
    val_acc = [entry["val_accuracy"] for entry in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, train_loss, label="Train loss")
    axes[0].plot(epochs, val_loss, label="Val loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy")
    axes[0].legend()

    axes[1].plot(epochs, train_acc, label="Train accuracy")
    axes[1].plot(epochs, val_acc, label="Val accuracy")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def train_classifier(
    config: ProjectConfig,
    device_name: str | None = None,
) -> dict[str, object]:
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    set_seed(config.seed)
    device = resolve_device(device_name)
    run_dir = ensure_directory(config.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S"))

    save_json(config.to_dict(), run_dir / "config.json")

    data_bundle = create_data_bundle(
        data_dir=config.data_dir,
        image_size=config.image_size,
        batch_size=config.batch_size,
        val_split=config.val_split,
        num_workers=config.num_workers,
        seed=config.seed,
    )

    model = build_model(
        num_classes=len(data_bundle.class_names),
        architecture=config.architecture,
        pretrained=config.pretrained,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    history: list[dict[str, float]] = []
    best_val_accuracy = -1.0
    epochs_without_improvement = 0

    print(f"Using device: {device}")
    print(f"Classes: {', '.join(data_bundle.class_names)}")

    for epoch in range(1, config.epochs + 1):
        train_metrics = run_train_epoch(
            model=model,
            loader=data_bundle.train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        val_metrics = run_eval_epoch(
            model=model,
            loader=data_bundle.val_loader,
            criterion=criterion,
            device=device,
            description="val",
        )
        scheduler.step(val_metrics.loss)

        epoch_result = {
            "epoch": epoch,
            "train_loss": train_metrics.loss,
            "train_accuracy": train_metrics.accuracy,
            "val_loss": val_metrics.loss,
            "val_accuracy": val_metrics.accuracy,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(epoch_result)
        save_json(history, run_dir / "history.json")

        print(
            f"Epoch {epoch:02d}/{config.epochs} | "
            f"train loss {train_metrics.loss:.4f} | train acc {train_metrics.accuracy:.4f} | "
            f"val loss {val_metrics.loss:.4f} | val acc {val_metrics.accuracy:.4f}"
        )

        if val_metrics.accuracy > best_val_accuracy:
            best_val_accuracy = val_metrics.accuracy
            epochs_without_improvement = 0
            save_checkpoint(
                run_dir / "best_model.pt",
                model=model,
                class_names=data_bundle.class_names,
                config=config.to_dict(),
                architecture=config.architecture,
                metrics={
                    "epoch": epoch,
                    "train": asdict(train_metrics),
                    "val": asdict(val_metrics),
                },
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config.patience:
            print(f"Early stopping triggered after {epoch} epochs.")
            break

    save_checkpoint(
        run_dir / "last_model.pt",
        model=model,
        class_names=data_bundle.class_names,
        config=config.to_dict(),
        architecture=config.architecture,
        metrics={"history": history},
    )
    plot_history(history, run_dir / "training_curves.png")

    print(f"Artifacts saved to {run_dir}")
    return {
        "run_dir": run_dir,
        "history": history,
        "class_names": data_bundle.class_names,
        "device": str(device),
    }


def main() -> None:
    args = parse_args()
    config = ProjectConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        architecture=args.architecture,
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        val_split=args.val_split,
        num_workers=args.num_workers,
        seed=args.seed,
        pretrained=args.pretrained,
        patience=args.patience,
    )
    train_classifier(config=config, device_name=args.device)


if __name__ == "__main__":
    main()

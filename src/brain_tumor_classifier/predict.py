from __future__ import annotations

import argparse
from pathlib import Path

import torch

from brain_tumor_classifier.data import load_rgb_image, preprocess_single_image
from brain_tumor_classifier.gradcam import GradCAM, overlay_heatmap_on_image
from brain_tumor_classifier.model import build_model, resolve_target_layer
from brain_tumor_classifier.utils import ensure_directory, load_checkpoint, resolve_device, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict one MRI image.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image-path", type=Path, required=True)
    parser.add_argument("--overlay-path", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def predict_image(
    checkpoint_path: str | Path,
    image_path: str | Path,
    overlay_path: str | Path | None = None,
    json_out: str | Path | None = None,
    device_name: str | None = None,
) -> dict[str, object]:
    checkpoint_path = Path(checkpoint_path)
    image_path = Path(image_path)
    overlay_path = Path(overlay_path) if overlay_path is not None else None
    json_out = Path(json_out) if json_out is not None else None
    device = resolve_device(device_name)
    checkpoint = load_checkpoint(checkpoint_path, device=device)
    class_names = checkpoint["class_names"]
    architecture = checkpoint["architecture"]
    image_size = int(checkpoint.get("config", {}).get("image_size", 224))

    model = build_model(
        num_classes=len(class_names),
        architecture=architecture,
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image = load_rgb_image(image_path)
    image_tensor = preprocess_single_image(image, image_size).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(image_tensor)
        probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu()

    predicted_index = int(probabilities.argmax().item())
    predicted_label = class_names[predicted_index]
    confidence = float(probabilities[predicted_index].item())

    ranked_predictions = sorted(
        (
            {"label": class_names[index], "probability": float(probability)}
            for index, probability in enumerate(probabilities.tolist())
        ),
        key=lambda item: item["probability"],
        reverse=True,
    )

    result = {
        "image_path": str(image_path),
        "predicted_label": predicted_label,
        "confidence": confidence,
        "ranked_predictions": ranked_predictions,
    }

    if overlay_path is not None:
        grad_cam = GradCAM(model, resolve_target_layer(model, architecture))
        heatmap, _, _ = grad_cam.generate(image_tensor, class_index=predicted_index)
        overlay = overlay_heatmap_on_image(image, heatmap, alpha=0.35)
        ensure_directory(overlay_path.parent)
        overlay.save(overlay_path)
        grad_cam.close()
        result["overlay_path"] = str(overlay_path)

    if json_out is not None:
        save_json(result, json_out)

    return result


def main() -> None:
    args = parse_args()
    result = predict_image(
        checkpoint_path=args.checkpoint,
        image_path=args.image_path,
        overlay_path=args.overlay_path,
        json_out=args.json_out,
        device_name=args.device,
    )
    print(f"Prediction: {result['predicted_label']} ({result['confidence']:.4f})")
    for item in result["ranked_predictions"]:
        print(f"  {item['label']}: {item['probability']:.4f}")
    if "overlay_path" in result:
        print(f"Saved Grad-CAM overlay to {result['overlay_path']}")
    if args.json_out is not None:
        print(f"Saved prediction JSON to {args.json_out}")


if __name__ == "__main__":
    main()

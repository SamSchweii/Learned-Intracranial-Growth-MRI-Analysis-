from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._forward_handle = target_layer.register_forward_hook(self._store_activations)
        self._backward_handle = target_layer.register_full_backward_hook(self._store_gradients)

    def _store_activations(self, module, inputs, output) -> None:
        del module, inputs
        self.activations = output.detach()

    def _store_gradients(self, module, grad_input, grad_output) -> None:
        del module, grad_input
        self.gradients = grad_output[0].detach()

    def generate(
        self, image_tensor: torch.Tensor, class_index: int | None = None
    ) -> tuple[np.ndarray, torch.Tensor, int]:
        self.model.eval()
        logits = self.model(image_tensor)
        if class_index is None:
            class_index = int(logits.argmax(dim=1).item())

        self.model.zero_grad(set_to_none=True)
        logits[:, class_index].sum().backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam,
            size=image_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        cam = cam.squeeze().detach().cpu()
        cam -= cam.min()
        cam /= cam.max().clamp(min=1e-8)
        return cam.numpy(), logits.detach(), class_index

    def close(self) -> None:
        self._forward_handle.remove()
        self._backward_handle.remove()


def overlay_heatmap_on_image(
    image: Image.Image, heatmap: np.ndarray, alpha: float = 0.35
) -> Image.Image:
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1.")

    resized_heatmap = Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
        image.size, resample=Image.BILINEAR
    )
    heatmap_array = np.asarray(resized_heatmap).astype(np.float32) / 255.0
    color_map = colormaps["jet"](heatmap_array)[..., :3]

    image_array = np.asarray(image).astype(np.float32) / 255.0
    overlay = np.clip((1 - alpha) * image_array + alpha * color_map, 0.0, 1.0)
    return Image.fromarray((overlay * 255).astype(np.uint8))


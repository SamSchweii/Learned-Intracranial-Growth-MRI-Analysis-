from __future__ import annotations

import torch.nn as nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet18_Weights,
    efficientnet_b0,
    resnet18,
)

SUPPORTED_ARCHITECTURES = ("resnet18", "efficientnet_b0")


def build_model(num_classes: int, architecture: str, pretrained: bool) -> nn.Module:
    if architecture == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if architecture == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model

    choices = ", ".join(SUPPORTED_ARCHITECTURES)
    raise ValueError(f"Unsupported architecture '{architecture}'. Choose from: {choices}.")


def resolve_target_layer(model: nn.Module, architecture: str) -> nn.Module:
    if architecture == "resnet18":
        return model.layer4[-1]

    if architecture == "efficientnet_b0":
        return model.features[-1]

    raise ValueError(f"Unsupported architecture '{architecture}'.")


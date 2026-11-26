from __future__ import annotations

import torch.nn as nn
from torchvision import models

from .config import SUPPORTED_ARCHITECTURES


def build_model(
    architecture: str,
    num_classes: int,
    pretrained: bool = False,
) -> nn.Module:
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"Unsupported architecture {architecture!r}; choose from "
            f"{', '.join(SUPPORTED_ARCHITECTURES)}."
        )
    if num_classes < 2:
        raise ValueError("At least two classes are required")

    if architecture == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model

    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model

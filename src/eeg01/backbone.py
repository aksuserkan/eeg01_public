"""Second backbone control (docs/reports/preregistration_effb0.md): EfficientNet-B0 in place of ResNet18.

Run name 'effb0_{method}'. The input is the unchanged image cache of '{method}' (cache/{method}/clean); only the network
differs. The 1D-ResNet baseline has no image input and is not part of this control.
"""
from __future__ import annotations

import torch.nn as nn

PREFIX = "effb0_"
METHODS = ["connectogram", "nvg", "hvg", "rp", "stft"]


def is_effb0(name: str) -> bool:
    return name.startswith(PREFIX)


def cache_method(name: str) -> str:
    """Image cache of a run name: 'effb0_nvg' -> 'nvg'; other names unchanged."""
    if not is_effb0(name):
        return name
    m = name.removeprefix(PREFIX)
    assert m in METHODS, f"{name}: EfficientNet-B0 control is defined for image inputs only"
    return m


def build_efficientnet_b0(n_classes: int, dropout: float, pretrained: bool = True) -> nn.Module:
    """torchvision EfficientNet-B0 (ImageNet IMAGENET1K_V1), full fine-tune. The head is replaced as in ResNet18:
    Dropout(p = train.dropout) + Linear(1280, n_classes). Stochastic depth (0.2) is the torchvision default."""
    import torchvision
    w = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.efficientnet_b0(weights=w)
    m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier[1].in_features, n_classes))
    return m

"""Model factory for lightweight weather image classification backbones."""

from typing import Callable, Optional, Tuple

import torch
from torch import nn
from torchvision import models


try:
    from torchvision.models import (
        EfficientNet_B0_Weights,
        MobileNet_V3_Large_Weights,
        MobileNet_V3_Small_Weights,
        ResNet18_Weights,
    )
except ImportError:
    EfficientNet_B0_Weights = None
    MobileNet_V3_Large_Weights = None
    MobileNet_V3_Small_Weights = None
    ResNet18_Weights = None


def _safe_build_model(
    builder: Callable,
    weights_enum: Optional[object],
    use_pretrained: bool,
) -> Tuple[nn.Module, bool]:
    """Build a torchvision model and fall back when pretrained weights fail."""
    if use_pretrained:
        try:
            if weights_enum is not None:
                model = builder(weights=weights_enum.DEFAULT)
            else:
                model = builder(pretrained=True)
            return model, True
        except Exception as exc:
            print(
                "[Warning] Pretrained weights could not be loaded. "
                f"Falling back to random initialization. Reason: {exc}"
            )

    try:
        model = builder(weights=None)
    except TypeError:
        model = builder(pretrained=False)
    return model, False


def _replace_classifier(model: nn.Module, model_name: str, num_classes: int) -> nn.Module:
    """Replace the final classification layer for the target class count."""
    if model_name.startswith("mobilenet_v3"):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if model_name == "efficientnet_b0":
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if model_name == "resnet18":
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(
        f"Unsupported model_name: {model_name}. "
        "Use mobilenet_v3_large, mobilenet_v3_small, efficientnet_b0, or resnet18."
    )


def freeze_backbone_layers(model: nn.Module, model_name: str, num_layers: int) -> int:
    """Freeze the first N feature blocks and return the number of frozen params."""
    if num_layers <= 0:
        return 0

    if model_name.startswith("mobilenet_v3") or model_name == "efficientnet_b0":
        blocks = list(model.features.children())
    elif model_name == "resnet18":
        blocks = [model.conv1, model.bn1, model.layer1, model.layer2, model.layer3, model.layer4]
    else:
        blocks = []

    frozen_params = 0
    for block in blocks[:num_layers]:
        for param in block.parameters():
            param.requires_grad = False
            frozen_params += param.numel()
    return frozen_params


def build_model(
    model_name: str,
    num_classes: int,
    use_pretrained: bool = True,
    freeze_layers: int = 0,
) -> nn.Module:
    """Create a classification model for the selected backbone."""
    model_name = model_name.lower()

    if model_name == "mobilenet_v3_large":
        model, pretrained_loaded = _safe_build_model(
            models.mobilenet_v3_large,
            MobileNet_V3_Large_Weights,
            use_pretrained,
        )
    elif model_name == "mobilenet_v3_small":
        model, pretrained_loaded = _safe_build_model(
            models.mobilenet_v3_small,
            MobileNet_V3_Small_Weights,
            use_pretrained,
        )
    elif model_name == "efficientnet_b0":
        model, pretrained_loaded = _safe_build_model(
            models.efficientnet_b0,
            EfficientNet_B0_Weights,
            use_pretrained,
        )
    elif model_name == "resnet18":
        model, pretrained_loaded = _safe_build_model(
            models.resnet18,
            ResNet18_Weights,
            use_pretrained,
        )
    else:
        raise ValueError(
            f"Unsupported model_name: {model_name}. "
            "Use mobilenet_v3_large, mobilenet_v3_small, efficientnet_b0, or resnet18."
        )

    model = _replace_classifier(model, model_name, num_classes)
    frozen_params = freeze_backbone_layers(model, model_name, freeze_layers)
    print(
        f"Model: {model_name}, num_classes: {num_classes}, "
        f"pretrained_loaded: {pretrained_loaded}, frozen_params: {frozen_params}"
    )
    return model

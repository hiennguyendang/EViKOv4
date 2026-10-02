"""Feature-only adapters for the 3D CNN backbones used by MoCo."""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from densenet.src.model import DenseNet, generate_model as generate_densenet
from efficientnet.src.model import EfficientNet3D
from mobilenetv2.src.model import MobileNetV2
from resnet18.src.model import generate_model as generate_resnet


BACKBONE_ALIASES = {
    "densenet": "densenet121",
    "densenet121": "densenet121",
    "resnet": "resnet18",
    "resnet18": "resnet18",
    "mobilenet": "mobilenetv2",
    "mobilenetv2": "mobilenetv2",
    "efficientnet": "efficientnet-b0",
    "efficientnet_b0": "efficientnet-b0",
    "efficientnet-b0": "efficientnet-b0",
}


def normalize_backbone(name: str) -> str:
    try:
        return BACKBONE_ALIASES[str(name).lower()]
    except KeyError as exc:
        supported = ", ".join(sorted(set(BACKBONE_ALIASES.values())))
        raise ValueError(f"unsupported MoCo backbone {name!r}; use one of {supported}") from exc


class FeatureEncoder(nn.Module):
    """Common contract consumed by the MoCo wrapper and transfer runner."""

    backbone_name: str
    feature_dim: int

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)


class DenseNetFeatureEncoder(FeatureEncoder):
    """Reuse the supervised 3D DenseNet topology without its classifier."""

    backbone_name = "densenet121"

    def __init__(self, depth: int = 121, **kwargs) -> None:
        super().__init__()
        # Small custom topologies are used by the unit tests and local smoke;
        # normal runs use the canonical depth-specific constructor.
        custom_keys = {"block_config", "growth_rate", "num_init_features", "bn_size"}
        if custom_keys.intersection(kwargs):
            self.backbone = DenseNet(**kwargs)
        else:
            self.backbone = generate_densenet(
                model_depth=depth,
                num_classes=kwargs.pop("num_classes", 5),
                **kwargs,
            )
        self.backbone_name = f"densenet{depth}"
        self.feature_dim = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Identity()

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone.features(x)
        features = F.relu(features, inplace=False)
        return F.adaptive_avg_pool3d(features, (1, 1, 1)).flatten(1)


class ResNetFeatureEncoder(FeatureEncoder):
    """Feature-only wrapper around the existing 3D ResNet implementation."""

    backbone_name = "resnet18"

    def __init__(self, depth: int = 18, **kwargs) -> None:
        super().__init__()
        kwargs = dict(kwargs)
        kwargs.pop("num_classes", None)
        self.backbone = generate_resnet(model_depth=depth, n_classes=5, **kwargs)
        self.backbone_name = f"resnet{depth}"
        self.feature_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.relu(self.backbone.bn1(self.backbone.conv1(x)))
        if not self.backbone.no_max_pool:
            x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        return self.backbone.avgpool(x).flatten(1)


class MobileNetV2FeatureEncoder(FeatureEncoder):
    """Feature-only wrapper around the existing 3D MobileNetV2."""

    backbone_name = "mobilenetv2"

    def __init__(self, **kwargs) -> None:
        super().__init__()
        kwargs = dict(kwargs)
        kwargs.pop("num_classes", None)
        self.backbone = MobileNetV2(num_classes=5, in_channels=1, **kwargs)
        self.feature_dim = self.backbone.last_channel
        self.backbone.classifier = nn.Identity()

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.features(x)
        return F.adaptive_avg_pool3d(x, (1, 1, 1)).flatten(1)


class EfficientNetB0FeatureEncoder(FeatureEncoder):
    """Feature-only wrapper around the existing 3D EfficientNet family."""

    backbone_name = "efficientnet-b0"

    def __init__(self, model_name: str = "efficientnet-b0", **kwargs) -> None:
        super().__init__()
        kwargs = dict(kwargs)
        kwargs.pop("num_classes", None)
        self.backbone = EfficientNet3D.from_name(
            model_name,
            override_params={"num_classes": 5, "include_top": False, **kwargs},
            in_channels=1,
        )
        self.backbone_name = model_name
        self.feature_dim = self.backbone._conv_head.out_channels

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.extract_features(x)
        return F.adaptive_avg_pool3d(x, (1, 1, 1)).flatten(1)


def build_feature_encoder(
    backbone: str = "densenet121",
    encoder_kwargs: Mapping | None = None,
) -> FeatureEncoder:
    """Build one of the existing 3D CNNs under a shared feature contract."""

    name = normalize_backbone(backbone)
    kwargs = dict(encoder_kwargs or {})
    if name == "densenet121":
        depth = int(kwargs.pop("depth", 121))
        return DenseNetFeatureEncoder(depth=depth, **kwargs)
    if name == "resnet18":
        depth = int(kwargs.pop("depth", 18))
        return ResNetFeatureEncoder(depth=depth, **kwargs)
    if name == "mobilenetv2":
        return MobileNetV2FeatureEncoder(**kwargs)
    if name == "efficientnet-b0":
        model_name = kwargs.pop("model_name", name)
        return EfficientNetB0FeatureEncoder(model_name=model_name, **kwargs)
    raise AssertionError(f"unhandled normalized backbone: {name}")


def feature_encoder_config(backbone: str, encoder_kwargs: Mapping | None = None) -> dict:
    """Return JSON-friendly construction metadata for checkpoint provenance."""

    return {
        "backbone": normalize_backbone(backbone),
        "encoder_kwargs": dict(encoder_kwargs or {}),
    }

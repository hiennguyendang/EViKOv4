"""SSL-initialized DenseNet transfer models using the common benchmark runner."""

from __future__ import annotations

from pathlib import Path
import hashlib

import torch
import torch.nn as nn

from densenet_MoCo.src.backbones import build_feature_encoder, normalize_backbone
from densenet_MoCo.src.model import DenseNetFeatureEncoder


class SSLDenseNetTransfer(nn.Module):
    """DenseNet classifier initialized from an ``encoder_q_only`` MoCo artifact."""

    def __init__(
        self,
        ssl_checkpoint: str,
        mode: str = "full",
        unfreeze_last_n: int = 1,
        num_classes: int = 5,
    ):
        super().__init__()
        if mode not in {"frozen", "partial", "full"}:
            raise ValueError(f"unsupported transfer mode: {mode}")
        if unfreeze_last_n <= 0:
            raise ValueError("unfreeze_last_n must be positive")
        if num_classes <= 1:
            raise ValueError("num_classes must be greater than one")
        checkpoint = Path(ssl_checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"SSL checkpoint not found: {checkpoint}")

        self.encoder = DenseNetFeatureEncoder(num_classes=num_classes)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload.get("method") != "moco_v2_encoder_q":
            raise ValueError("expected a MoCo encoder_q_only artifact")
        self.encoder.load_state_dict(payload["encoder_q"], strict=True)
        self.classifier = nn.Linear(self.encoder.feature_dim, num_classes)
        self.ssl_checkpoint = str(checkpoint)
        self.ssl_checkpoint_sha256 = self._sha256(checkpoint)
        self.ssl_source_checkpoint_sha256 = payload.get("source_checkpoint_sha256")
        self.transfer_mode = mode
        self.unfreeze_last_n = int(unfreeze_last_n)
        self._configure_trainability()

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _feature_prefixes(self):
        blocks = [
            name for name, _ in self.encoder.backbone.features.named_children()
            if name.startswith("denseblock")
        ]
        return tuple(blocks[-self.unfreeze_last_n:] + ["norm5"])

    def _configure_trainability(self) -> None:
        for parameter in self.encoder.parameters():
            parameter.requires_grad = self.transfer_mode == "full"
        for parameter in self.classifier.parameters():
            parameter.requires_grad = True

        if self.transfer_mode == "partial":
            prefixes = self._feature_prefixes()
            for name, parameter in self.encoder.backbone.features.named_parameters():
                parameter.requires_grad = any(name.startswith(prefix) for prefix in prefixes)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.transfer_mode == "frozen":
            self.encoder.eval()
        elif self.transfer_mode == "partial":
            # Frozen BatchNorm statistics must not change during transfer.
            prefixes = self._feature_prefixes()
            for name, module in self.encoder.backbone.features.named_modules():
                if isinstance(module, nn.BatchNorm3d) and not any(
                    name.startswith(prefix) for prefix in prefixes
                ):
                    module.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder.forward_features(x))


class SSLFeatureTransfer(nn.Module):
    """Generic MoCo transfer wrapper for the supported 3D CNN backbones."""

    def __init__(
        self,
        ssl_checkpoint: str,
        backbone: str,
        encoder_kwargs: dict | None = None,
        mode: str = "full",
        unfreeze_last_n: int = 1,
        num_classes: int = 5,
    ):
        super().__init__()
        if mode not in {"frozen", "partial", "full"}:
            raise ValueError(f"unsupported transfer mode: {mode}")
        if unfreeze_last_n <= 0:
            raise ValueError("unfreeze_last_n must be positive")
        checkpoint = Path(ssl_checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"SSL checkpoint not found: {checkpoint}")

        self.backbone = normalize_backbone(backbone)
        self.encoder = build_feature_encoder(self.backbone, encoder_kwargs)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload.get("method") != "moco_v2_encoder_q":
            raise ValueError("expected a MoCo encoder_q_only artifact")
        saved_backbone = normalize_backbone(payload.get("backbone", "densenet121"))
        if saved_backbone != self.backbone:
            raise ValueError(
                f"MoCo checkpoint backbone {saved_backbone!r} does not match "
                f"requested transfer backbone {self.backbone!r}"
            )
        if int(payload.get("feature_dim", -1)) != self.encoder.feature_dim:
            raise ValueError("encoder feature dimension does not match checkpoint")
        self.encoder.load_state_dict(payload["encoder_q"], strict=True)
        self.classifier = nn.Linear(self.encoder.feature_dim, num_classes)
        self.ssl_checkpoint = str(checkpoint)
        self.ssl_checkpoint_sha256 = self._sha256(checkpoint)
        self.ssl_source_checkpoint_sha256 = payload.get("source_checkpoint_sha256")
        self.transfer_mode = mode
        self.unfreeze_last_n = int(unfreeze_last_n)
        self._configure_trainability()

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _feature_prefixes(self) -> tuple[str, ...]:
        if self.backbone == "densenet121":
            blocks = [
                name for name, _ in self.encoder.backbone.features.named_children()
                if name.startswith("denseblock")
            ]
            return tuple(
                f"backbone.features.{name}"
                for name in blocks[-self.unfreeze_last_n:] + ["norm5"]
            )
        if self.backbone == "resnet18":
            stages = ["layer1", "layer2", "layer3", "layer4"]
            return tuple(f"backbone.{name}" for name in stages[-self.unfreeze_last_n:])
        if self.backbone == "mobilenetv2":
            names = [name for name, _ in self.encoder.backbone.features.named_children()]
            return tuple(
                f"backbone.features.{name}" for name in names[-self.unfreeze_last_n:]
            )
        if self.backbone == "efficientnet-b0":
            names = [name for name, _ in self.encoder.backbone.named_children()]
            return tuple(
                f"backbone.{name}"
                for name in names[-self.unfreeze_last_n:] + ["_conv_head", "_bn1"]
            )
        raise AssertionError(f"unhandled transfer backbone: {self.backbone}")

    def _configure_trainability(self) -> None:
        for parameter in self.encoder.parameters():
            parameter.requires_grad = self.transfer_mode == "full"
        for parameter in self.classifier.parameters():
            parameter.requires_grad = True

        if self.transfer_mode == "partial":
            prefixes = self._feature_prefixes()
            for name, parameter in self.encoder.named_parameters():
                parameter.requires_grad = any(
                    name == prefix or name.startswith(prefix + ".")
                    for prefix in prefixes
                )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.transfer_mode == "frozen":
            self.encoder.eval()
        elif self.transfer_mode == "partial":
            # Frozen BatchNorm statistics must not change during transfer.
            for module in self.encoder.modules():
                if isinstance(module, nn.BatchNorm3d) and not any(
                    parameter.requires_grad for parameter in module.parameters()
                ):
                    module.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder.forward_features(x))


def build_model(cfg):
    if not cfg.ssl_checkpoint:
        raise ValueError("--ssl_checkpoint is required for SSL transfer")
    backbone = normalize_backbone(cfg.model_kwargs.get("backbone", "densenet121"))
    if backbone == "densenet121":
        return SSLDenseNetTransfer(
            cfg.ssl_checkpoint,
            mode=cfg.transfer_mode,
            unfreeze_last_n=cfg.unfreeze_last_n,
            num_classes=cfg.num_classes,
        )
    encoder_kwargs = dict(cfg.model_kwargs)
    encoder_kwargs.pop("backbone", None)
    return SSLFeatureTransfer(
        cfg.ssl_checkpoint,
        backbone=backbone,
        encoder_kwargs=encoder_kwargs,
        mode=cfg.transfer_mode,
        unfreeze_last_n=cfg.unfreeze_last_n,
        num_classes=cfg.num_classes,
    )

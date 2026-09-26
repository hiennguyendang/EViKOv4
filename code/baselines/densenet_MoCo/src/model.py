"""DenseNet-3D feature encoder and MoCo v2 wrapper."""

from __future__ import annotations

import copy
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from densenet.src.model import DenseNet


class DenseNetFeatureEncoder(nn.Module):
    """Reuse the supervised DenseNet topology without its classifier."""

    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.backbone = DenseNet(**kwargs)
        self.feature_dim = self.backbone.classifier.in_features
        # The SSL encoder must expose features only; do not optimize an unused
        # classifier copied from the supervised implementation.
        self.backbone.classifier = nn.Identity()

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone.features(x)
        features = F.relu(features, inplace=False)
        return F.adaptive_avg_pool3d(features, (1, 1, 1)).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)


class FrozenDenseNetHead(nn.Module):
    """Frozen query encoder with the original five-class DenseNet head."""

    def __init__(self, num_classes: int = 5, encoder_kwargs: dict | None = None) -> None:
        super().__init__()
        self.encoder = DenseNetFeatureEncoder(**dict(encoder_kwargs or {}))
        self.classifier = nn.Linear(self.encoder.feature_dim, num_classes)
        self.freeze_encoder()

    def freeze_encoder(self) -> None:
        self.encoder.eval()
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False

    def train(self, mode: bool = True):
        # Keep BatchNorm3d frozen even when the downstream head enters train().
        super().train(mode)
        self.encoder.eval()
        self.classifier.train(mode)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.encoder.forward_features(x)
        return self.classifier(features)

    def trainable_parameters(self) -> Iterable[nn.Parameter]:
        yield from self.classifier.parameters()


class MLPProjector(nn.Module):
    """MoCo v2 two-layer projection head."""

    def __init__(self, input_dim: int, hidden_dim: int = 1024, output_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MoCoV2(nn.Module):
    """Single-GPU MoCo v2 with an EMA key encoder and FIFO queue."""

    def __init__(
        self,
        encoder_kwargs: dict | None = None,
        projection_dim: int = 128,
        projector_hidden_dim: int = 1024,
        queue_size: int = 4096,
        temperature: float = 0.2,
        momentum: float = 0.999,
    ) -> None:
        super().__init__()
        if queue_size <= 0:
            raise ValueError("queue_size must be positive")
        if projection_dim <= 0 or projector_hidden_dim <= 0:
            raise ValueError("projector dimensions must be positive")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")

        encoder_kwargs = dict(encoder_kwargs or {})
        self.encoder_q = DenseNetFeatureEncoder(**encoder_kwargs)
        self.encoder_k = copy.deepcopy(self.encoder_q)
        feature_dim = self.encoder_q.feature_dim
        self.projector_q = MLPProjector(feature_dim, projector_hidden_dim, projection_dim)
        self.projector_k = copy.deepcopy(self.projector_q)

        self.projection_dim = projection_dim
        self.queue_size = queue_size
        self.temperature = float(temperature)
        self.momentum = float(momentum)
        self.register_buffer("queue", F.normalize(torch.randn(projection_dim, queue_size), dim=0))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self._freeze_key_branch()

    def _freeze_key_branch(self) -> None:
        for module in (self.encoder_k, self.projector_k):
            for parameter in module.parameters():
                parameter.requires_grad = False

    @torch.no_grad()
    def initialize_key_from_query(self) -> None:
        self.encoder_k.load_state_dict(self.encoder_q.state_dict())
        self.projector_k.load_state_dict(self.projector_q.state_dict())
        self._freeze_key_branch()

    @torch.no_grad()
    def momentum_update(self, momentum: float | None = None) -> None:
        """EMA-update parameters only; key BatchNorm buffers update on forward."""

        coefficient = self.momentum if momentum is None else float(momentum)
        if not 0.0 <= coefficient < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        for query_parameter, key_parameter in zip(
            self.encoder_q.parameters(), self.encoder_k.parameters()
        ):
            key_parameter.data.mul_(coefficient).add_(query_parameter.data, alpha=1.0 - coefficient)
        for query_parameter, key_parameter in zip(
            self.projector_q.parameters(), self.projector_k.parameters()
        ):
            key_parameter.data.mul_(coefficient).add_(query_parameter.data, alpha=1.0 - coefficient)

    def query_parameters(self) -> Iterable[nn.Parameter]:
        yield from self.encoder_q.parameters()
        yield from self.projector_q.parameters()

    def forward(
        self, view_q: torch.Tensor, view_k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return InfoNCE logits, labels, normalized query and key embeddings."""

        query_features = self.encoder_q.forward_features(view_q)
        query = F.normalize(self.projector_q(query_features), dim=1)

        # no_grad still permits key BatchNorm running-statistics updates while
        # preventing key activations and parameters from entering autograd.
        with torch.no_grad():
            key_features = self.encoder_k.forward_features(view_k)
            key = F.normalize(self.projector_k(key_features), dim=1)

        positive_logits = torch.sum(query * key, dim=1, keepdim=True)
        negative_logits = query @ self.queue.clone().detach()
        logits = torch.cat([positive_logits, negative_logits], dim=1)
        logits = logits / self.temperature
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        return logits, labels, query, key

    @torch.no_grad()
    def dequeue_and_enqueue(self, keys: torch.Tensor) -> None:
        """Append detached normalized keys and wrap the FIFO pointer."""

        keys = F.normalize(keys.detach().float(), dim=1)
        batch_size = keys.shape[0]
        if keys.ndim != 2 or keys.shape[1] != self.projection_dim:
            raise ValueError(
                f"expected keys (B,{self.projection_dim}), got {tuple(keys.shape)}"
            )
        if batch_size > self.queue_size:
            keys = keys[-self.queue_size :]
            batch_size = self.queue_size

        pointer = int(self.queue_ptr.item())
        end = pointer + batch_size
        if end <= self.queue_size:
            self.queue[:, pointer:end] = keys.T
        else:
            first = self.queue_size - pointer
            self.queue[:, pointer:] = keys[:first].T
            self.queue[:, : batch_size - first] = keys[first:].T
        self.queue_ptr[0] = (pointer + batch_size) % self.queue_size

    @property
    def queue_pointer(self) -> int:
        return int(self.queue_ptr.item())

    def model_config(self) -> dict:
        return {
            "feature_dim": self.encoder_q.feature_dim,
            "projection_dim": self.projection_dim,
            "projector_hidden_dim": self.projector_q.net[0].out_features,
            "queue_size": self.queue_size,
            "temperature": self.temperature,
            "momentum": self.momentum,
        }

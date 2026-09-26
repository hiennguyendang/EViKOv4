"""MoCo v2 SSL training loop."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from .model import FrozenDenseNetHead, MoCoV2


@dataclass
class StepResult:
    loss: float
    query_shape: tuple[int, ...]
    key_shape: tuple[int, ...]
    logits_shape: tuple[int, ...]


@dataclass
class ClassificationMetrics:
    loss: float
    accuracy: float
    count: int


def run_ssl_step(
    model: MoCoV2,
    optimizer: torch.optim.Optimizer,
    view_q: torch.Tensor,
    view_k: torch.Tensor,
    device: torch.device,
    autocast_context: Optional[Callable[[], object]] = None,
    grad_clip: float | None = None,
) -> StepResult:
    """Run one MoCo update and enqueue keys after the optimizer step."""

    view_q = view_q.to(device, non_blocking=True)
    view_k = view_k.to(device, non_blocking=True)
    model.train()
    model.momentum_update()
    optimizer.zero_grad(set_to_none=True)
    context = autocast_context() if autocast_context is not None else nullcontext()
    if context is None:
        context = nullcontext()
    with context:
        logits, labels, query, key = model(view_q, view_k)
        loss = F.cross_entropy(logits, labels)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite MoCo loss: {loss.detach().item()}")
    loss.backward()
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(list(model.query_parameters()), grad_clip)
    optimizer.step()
    model.dequeue_and_enqueue(key)
    return StepResult(
        loss=float(loss.detach().cpu()),
        query_shape=tuple(query.shape),
        key_shape=tuple(key.shape),
        logits_shape=tuple(logits.shape),
    )


def train_downstream_epoch(
    model: FrozenDenseNetHead,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    autocast_context: Optional[Callable[[], object]] = None,
) -> ClassificationMetrics:
    """Train only the classifier while the encoder stays eval/frozen."""

    model.train()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        context = autocast_context() if autocast_context is not None else nullcontext()
        if context is None:
            context = nullcontext()
        with context:
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite downstream loss: {loss.detach().item()}")
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach()) * labels.numel()
        total_correct += int((logits.detach().argmax(dim=1) == labels).sum())
        total_count += labels.numel()
    return ClassificationMetrics(
        loss=total_loss / max(total_count, 1),
        accuracy=total_correct / max(total_count, 1),
        count=total_count,
    )


@torch.no_grad()
def evaluate_downstream(
    model: FrozenDenseNetHead,
    loader,
    device: torch.device,
    autocast_context: Optional[Callable[[], object]] = None,
) -> ClassificationMetrics:
    """Evaluate the frozen encoder plus head without changing BN buffers."""

    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        context = autocast_context() if autocast_context is not None else nullcontext()
        if context is None:
            context = nullcontext()
        with context:
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
        total_loss += float(loss.detach()) * labels.numel()
        total_correct += int((logits.argmax(dim=1) == labels).sum())
        total_count += labels.numel()
    return ClassificationMetrics(
        loss=total_loss / max(total_count, 1),
        accuracy=total_correct / max(total_count, 1),
        count=total_count,
    )

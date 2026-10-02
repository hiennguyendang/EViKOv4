"""Explicit MoCo checkpoint save/load helpers."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .model import FrozenFeatureHead, MoCoV2


def capture_rng_state(loader=None) -> dict[str, Any]:
    """Capture process and DataLoader-generator RNG state for resume."""

    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    generator = getattr(loader, "generator", None)
    if generator is not None:
        state["loader_generator"] = generator.get_state()
    return state


def restore_rng_state(state: dict[str, Any] | None, loader=None) -> None:
    """Restore RNG streams captured by :func:`capture_rng_state`."""

    if not state:
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch") is not None:
        torch_state = state["torch"]
        if isinstance(torch_state, torch.Tensor):
            torch_state = torch_state.detach().to(device="cpu", dtype=torch.uint8).contiguous()
        torch.set_rng_state(torch_state)
    if state.get("cuda") is not None and torch.cuda.is_available():
        cuda_states = [
            value.detach().to(device="cpu", dtype=torch.uint8).contiguous()
            if isinstance(value, torch.Tensor) else value
            for value in state["cuda"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)
    generator = getattr(loader, "generator", None)
    if generator is not None and state.get("loader_generator") is not None:
        loader_state = state["loader_generator"]
        if isinstance(loader_state, torch.Tensor):
            loader_state = loader_state.detach().to(device="cpu", dtype=torch.uint8).contiguous()
        generator.set_state(loader_state)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(
    path: str | Path,
    model: MoCoV2,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
    config: dict[str, Any],
    scheduler: Any = None,
    scaler: Any = None,
    rng_state: Any = None,
) -> None:
    payload = {
        "schema_version": 1,
        "method": "moco_v2",
        "epoch": int(epoch),
        "global_step": int(global_step),
        "encoder_q": model.encoder_q.state_dict(),
        "encoder_k": model.encoder_k.state_dict(),
        "projector_q": model.projector_q.state_dict(),
        "projector_k": model.projector_k.state_dict(),
        "queue": model.queue.detach().float().cpu(),
        "queue_ptr": model.queue_pointer,
        "queue_update_count": int(global_step),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "ema": {
            "momentum": model.momentum,
            "schedule": "constant",
            "current_value": model.momentum,
        },
        "moco_config": model.model_config(),
        "config": config,
        "rng_state": rng_state,
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, target)


def load_checkpoint(
    path: str | Path,
    model: MoCoV2,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    scaler: Any = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if payload.get("schema_version") != 1 or payload.get("method") != "moco_v2":
        raise ValueError("unsupported MoCo checkpoint schema")
    expected = model.model_config()
    saved = payload.get("moco_config", {})
    for key in ("backbone", "feature_dim", "projection_dim", "projector_hidden_dim", "queue_size"):
        if key == "backbone" and key not in saved:
            # Checkpoints written before the multi-backbone extension were
            # DenseNet-only artifacts.
            saved[key] = "densenet121"
        if saved.get(key) != expected[key]:
            raise ValueError(f"checkpoint mismatch for {key}: {saved.get(key)} != {expected[key]}")

    model.encoder_q.load_state_dict(payload["encoder_q"])
    model.encoder_k.load_state_dict(payload["encoder_k"])
    model.projector_q.load_state_dict(payload["projector_q"])
    model.projector_k.load_state_dict(payload["projector_k"])
    if tuple(payload["queue"].shape) != tuple(model.queue.shape):
        raise ValueError("checkpoint queue shape does not match model")
    model.queue.copy_(payload["queue"].to(model.queue.device))
    model.queue_ptr[0] = int(payload["queue_ptr"]) % model.queue_size
    model._freeze_key_branch()
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    return payload


def save_encoder_q_only(path: str | Path, model: MoCoV2, source_checkpoint: str | Path) -> None:
    source = Path(source_checkpoint)
    payload = {
        "schema_version": 1,
        "method": "moco_v2_encoder_q",
        "backbone": model.backbone,
        "encoder_config": model.model_config(),
        "encoder_q": model.encoder_q.state_dict(),
        "feature_dim": model.encoder_q.feature_dim,
        "source_checkpoint": str(source),
        "source_checkpoint_sha256": sha256_file(source),
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, target)


def load_encoder_q_only(
    path: str | Path,
    model: FrozenFeatureHead,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load only the SSL query encoder into the frozen downstream model."""

    payload = torch.load(path, map_location=map_location, weights_only=False)
    if payload.get("method") != "moco_v2_encoder_q":
        raise ValueError("not an encoder_q_only MoCo artifact")
    saved_backbone = payload.get("backbone", "densenet121")
    model_backbone = getattr(model.encoder, "backbone_name", None)
    if model_backbone and saved_backbone != model_backbone:
        raise ValueError(
            f"encoder backbone does not match downstream model: "
            f"{saved_backbone!r} != {model_backbone!r}"
        )
    if int(payload.get("feature_dim", -1)) != model.encoder.feature_dim:
        raise ValueError("encoder feature dimension does not match downstream head")
    model.encoder.load_state_dict(payload["encoder_q"])
    model.freeze_encoder()
    return payload


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")

"""Checkpoint / resume DÙNG CHUNG — trích nguyên văn từ notebook.

Lưu TOÀN BỘ state_dict (đủ để load lại độc lập). best.pt = theo early_stop_metric.
"""

import os
import logging
import random
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple
import numpy as np
import torch


class TrainingState:
    """Theo dõi lịch sử train (dùng cho plot + resume)."""

    def __init__(self):
        self.val_acc_max = 0.0
        self.val_kappa_max = 0.0
        self.current_epoch = 0
        self.epoch_since_improvement = 0
        self.val_loss = 0
        self.train_loss_history = []
        self.train_acc_history = []
        self.val_loss_history = []
        self.val_acc_history = []
        self.val_kappa_history = []
        self.lr_history = []
        self.best_epoch = 0
        self.best_model_path = None


def count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def validate_full_finetune_model(model):
    """Fail closed unless every model parameter will be trained and checkpointed."""
    if not bool(getattr(model, "full_finetune", False)):
        raise RuntimeError("full fine-tuning was requested but the model did not enable it")
    parameters = list(model.parameters())
    frozen = [name for name, parameter in model.named_parameters() if not parameter.requires_grad]
    if frozen:
        raise RuntimeError(f"full fine-tuning model has frozen parameters: {frozen[:8]}")
    if not parameters:
        raise RuntimeError("full fine-tuning model has no parameters")
    if bool(getattr(model, "checkpoint_trainable_only", False)):
        raise RuntimeError("full fine-tuning cannot use trainable-only model checkpoints")
    return sum(parameter.numel() for parameter in parameters)


def validate_optimizer_covers_model(model, optimizer):
    """Check that optimizer parameter groups contain every trainable tensor once."""
    required = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    actual_list = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]
    actual = {id(parameter) for parameter in actual_list}
    if len(actual_list) != len(actual):
        raise RuntimeError("optimizer contains duplicate parameter entries")
    missing = required - actual
    extra = actual - required
    if missing or extra:
        raise RuntimeError(
            f"optimizer/model parameter mismatch: missing={len(missing)} extra={len(extra)}"
        )


def save_trainable_parameters(model, save_path):
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    sd = {k: v.cpu() for k, v in model.state_dict().items() if k in names}
    torch.save(sd, save_path)
    return os.path.getsize(save_path) / (1024 ** 2)


def atomic_save(obj: Any, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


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
    """Restore captured RNG state; worker-local RNG streams remain best effort."""

    if not state:
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch") is not None:
        torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    generator = getattr(loader, "generator", None)
    if generator is not None and state.get("loader_generator") is not None:
        generator.set_state(state["loader_generator"])


def save_checkpoint(model, optimizer, scheduler, epoch, train_loss, val_loss,
                    train_metrics, val_metrics, save_path, state=None,
                    additional_info=None, rng_state=None,
                    include_optimizer_state=True) -> str:
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    # Large frozen PEFT backbones need not be duplicated in every checkpoint:
    # they are rebuilt from pretrained_path before adapter/head weights load.
    # This behavior is opt-in so historical baseline checkpoints stay unchanged.
    partial_model_state = bool(getattr(model, "checkpoint_trainable_only", False))
    model_state = model.state_dict()
    if partial_model_state:
        names = set(trainable)
        sd = OrderedDict(
            (n, p.detach().cpu().clone()) for n, p in model_state.items() if n in names
        )
    else:
        sd = OrderedDict((n, p.detach().cpu().clone()) for n, p in model_state.items())
    ckpt = {
        "epoch": epoch, "model_state_dict": sd,
        "partial_model_state": partial_model_state,
        "optimizer_state_dict": optimizer.state_dict() if include_optimizer_state else None,
        "scheduler_state_dict": (
            scheduler.state_dict() if scheduler and include_optimizer_state else None
        ),
        "train_loss": train_loss, "val_loss": val_loss,
        "train_metrics": train_metrics, "val_metrics": val_metrics,
        "trainable_param_names": trainable,
        "rng_state": rng_state,
    }
    if state is not None:
        ckpt["state"] = state.__dict__ if hasattr(state, "__dict__") else state
    if additional_info is not None:
        ckpt["additional_info"] = additional_info
    extra_state = getattr(model, "checkpoint_extra_state", None)
    if callable(extra_state):
        ckpt["model_extra_state"] = extra_state()
    atomic_save(ckpt, save_path)
    return save_path


def load_checkpoint(model, checkpoint_path, device=torch.device("cpu"),
                    strict=True, verbose=True) -> Tuple[torch.nn.Module, Dict]:
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    for k in sd:
        sd[k] = sd[k].to(device)
    partial_model_state = bool(ckpt.get("partial_model_state", False))
    missing, unexpected = model.load_state_dict(
        sd, strict=(strict and not partial_model_state)
    )
    if partial_model_state:
        saved = set(sd)
        required = {name for name, p in model.named_parameters() if p.requires_grad}
        absent_trainable = sorted(required - saved)
        if absent_trainable or unexpected:
            raise RuntimeError(
                "Invalid trainable-only checkpoint: "
                f"missing trainable={absent_trainable[:8]} unexpected={unexpected[:8]}"
            )
    extra_loader = getattr(model, "load_checkpoint_extra_state", None)
    extra = ckpt.get("model_extra_state")
    if callable(extra_loader):
        if extra is None and bool(getattr(model, "requires_checkpoint_extra_state", False)):
            raise RuntimeError("checkpoint is missing model-specific extra state")
        if extra is not None:
            extra_loader(extra)
    if verbose:
        logging.info(f"Loaded checkpoint epoch {ckpt.get('epoch', '?')} "
                     f"({len(sd)} tensors, partial={partial_model_state}, "
                     f"missing={len(missing)}, unexpected={len(unexpected)})")
    return model, ckpt


def resume_training(model, optimizer, scheduler, checkpoint_path, device, loader=None):
    model, ckpt = load_checkpoint(model, checkpoint_path, device, strict=True, verbose=True)
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    for ps in optimizer.state.values():
        for k, v in ps.items():
            if isinstance(v, torch.Tensor):
                ps[k] = v.to(device)
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    start_epoch = ckpt["epoch"] + 1
    state = ckpt.get("state", {})
    restore_rng_state(ckpt.get("rng_state"), loader)
    logging.info(f"Resuming training from epoch {start_epoch}")
    return model, optimizer, scheduler, start_epoch, state

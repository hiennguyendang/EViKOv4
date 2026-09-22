#!/usr/bin/env python3
"""Machine-local I-JEPA contract smoke.

This is an admission test, not a scientific result: it uses random protocol-
shaped tensors, but exercises the real checkpoint, patch geometry, BF16 path,
physical batch, backward pass, optimizer step and trainable-only state reload.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

import torch
from torch import nn

_HERE = os.path.dirname(os.path.abspath(__file__))
_BASELINE_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _BASELINE_ROOT)
sys.path.insert(0, os.path.dirname(_BASELINE_ROOT))

from ijepa.src.model import IJEPAForClassification


def variant_kwargs(variant: str) -> dict:
    common = {
        "num_classes": 5,
        "conv_dim": 16,
        "window": 12,
        "dropout_adapter": 0.3,
    }
    if variant == "linear":
        return {**common, "adapter_mode": "none", "dense_mix": "concat"}
    if variant == "densebus_concat":
        return {**common, "adapter_mode": "densebus", "dense_mix": "concat"}
    if variant == "densebus_weighted_sum":
        return {**common, "adapter_mode": "densebus", "dense_mix": "weighted_sum"}
    if variant == "densebus_concat_davpt_b2_c050":
        return {
            **common,
            "adapter_mode": "densebus",
            "dense_mix": "concat",
            "prompt_mode": "davpt",
            "num_prompts": 5,
            "guided_prompts": 5,
            "use_prompt_ml": True,
            "ml_beta": 0.05,
            "ml_lambda": 0.05,
            "ml_pool": "mean",
            "ml_last_n": 1,
            "task_grad_to_prompt": True,
        }
    if variant == "no_adapter_davpt_b2_c050":
        return {
            **common,
            "adapter_mode": "none",
            "dense_mix": "concat",
            "prompt_mode": "davpt",
            "num_prompts": 5,
            "guided_prompts": 5,
            "use_prompt_ml": True,
            "ml_beta": 0.05,
            "ml_lambda": 0.05,
            "ml_pool": "mean",
            "ml_last_n": 1,
            "task_grad_to_prompt": True,
        }
    raise ValueError(f"unknown variant: {variant}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pretrained_path",
        default=os.environ.get(
            "EVK_IJEPA", "/network-volume/pretrained/mri_vit_base_R1_flip-3_ep300.pth.tar"
        ),
    )
    parser.add_argument(
        "--variant",
        choices=[
            "linear",
            "densebus_concat",
            "densebus_weighted_sum",
            "densebus_concat_davpt_b2_c050",
            "no_adapter_davpt_b2_c050",
        ],
        default="densebus_concat",
    )
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    device = torch.device(args.device)

    model = IJEPAForClassification(
        pretrained_path=args.pretrained_path,
        **variant_kwargs(args.variant),
    ).to(device)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("smoke model has no trainable parameters")
    optimizer = torch.optim.Adam(trainable, lr=1e-4)
    images = torch.randn(args.batch, 1, 120, 160, 160, device=device)
    labels = torch.arange(args.batch, device=device) % 5
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(images)
        task_loss = nn.CrossEntropyLoss()(logits.float(), labels)
        ml = model.ml_loss_components(labels)["total"] if model.use_prompt_ml else logits.new_zeros(())
        loss = task_loss + ml
    if not torch.isfinite(loss):
        raise RuntimeError(f"non-finite smoke loss: {loss.item()}")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    # Verify the exact trainable-only checkpoint contract used by the common
    # runner without duplicating the frozen 1.5GB encoder.
    trainable_names = {name for name, p in model.named_parameters() if p.requires_grad}
    state = {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if name in trainable_names
    }
    fresh = IJEPAForClassification(
        pretrained_path=args.pretrained_path,
        **variant_kwargs(args.variant),
    ).to(device)
    missing, unexpected = fresh.load_state_dict(state, strict=False)
    required = {
        name for name, p in fresh.named_parameters() if p.requires_grad
    }
    if set(state) != required or unexpected or not required.issubset(set(state)):
        raise RuntimeError(
            f"trainable-only reload mismatch: saved={len(state)} required={len(required)} "
            f"missing={missing[:4]} unexpected={unexpected[:4]}"
        )
    result = {
        "variant": args.variant,
        "batch": args.batch,
        "device": str(device),
        "loss": float(loss.detach().cpu()),
        "task_loss": float(task_loss.detach().cpu()),
        "ml_loss": float(ml.detach().cpu()),
        "logits_shape": list(logits.shape),
        "trainable_params": sum(p.numel() for p in trainable),
        "checkpoint_trainable_tensors": len(state),
        "pretrain_load_audit": model.pretrain_load_audit,
    }
    if device.type == "cuda":
        result["peak_alloc_gb"] = torch.cuda.max_memory_allocated(device) / 1024**3
        result["peak_reserved_gb"] = torch.cuda.max_memory_reserved(device) / 1024**3
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()

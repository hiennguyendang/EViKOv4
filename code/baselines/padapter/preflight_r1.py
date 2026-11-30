"""Synthetic B8 BF16 admission check; it does not read MRI or save a model."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
BASELINES = ROOT / "code" / "baselines"
sys.path.insert(0, str(BASELINES))
sys.path.insert(0, str(ROOT / "code"))

from padapter.src.model import Native3DINOPAdapter


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained_path", required=True)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if args.batch != 8:
        parser.error("the shared R1 campaign admission batch is fixed at 8")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("B8 R1 admission requires CUDA with BF16 support")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda")
    model = Native3DINOPAdapter(args.pretrained_path).to(device).train()
    audit = model.pretrain_load_audit
    if audit.get("backbone_random_fallback") or audit.get("missing_keys") or audit.get("unexpected_keys"):
        raise RuntimeError(f"strict 3DINO load audit failed: {audit}")

    images = torch.randn(args.batch, 1, 120, 160, 160, device=device)
    targets = torch.arange(args.batch, device=device) % 5
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-4
    )
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(images)
        loss = F.cross_entropy(logits.float(), targets)
    loss.backward()

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    grad_tensors = [parameter.grad for parameter in trainable if parameter.grad is not None]
    if tuple(logits.shape) != (args.batch, 5):
        raise RuntimeError(f"unexpected logits shape: {tuple(logits.shape)}")
    if not torch.isfinite(logits).all() or not torch.isfinite(loss):
        raise RuntimeError("non-finite logits or loss")
    if len(grad_tensors) != len(trainable):
        raise RuntimeError(f"missing trainable gradients: {len(grad_tensors)}/{len(trainable)}")
    if not all(torch.isfinite(grad).all() for grad in grad_tensors):
        raise RuntimeError("non-finite PAdapter gradients")

    print(json.dumps({
        "status": "PASS",
        "batch": args.batch,
        "input_shape": list(images.shape),
        "logits_shape": list(logits.shape),
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
        "gradient_tensors": len(grad_tensors),
        "loss": float(loss.detach().cpu()),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "pretrained_load_audit": audit,
    }, indent=2, default=str))


if __name__ == "__main__":
    main()

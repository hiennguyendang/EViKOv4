"""Fail-closed BF16 B8 preflight for Phase-1 generator G1 runs 7 and 8.

These two runs are intentionally no-base: M=5 attention-pool prompts, no
semantic ML proxy/loss, and a CLS-only classifier.  The manifest verifies this
structurally before any launcher is allowed to create the runs.
"""

import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import torch
import torch.nn.functional as F


ROOT = "/network-volume/hungph-data/evk"
CODE = f"{ROOT}/code"
sys.path[:0] = [CODE]

from eviko_conv.factory import build_eviko_model
from eviko_conv.run_config import RunConfig


OUT = os.environ.get(
    "PHASE1_G1_PREFLIGHT_OUT",
    f"{ROOT}/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/"
    "phase1_phase2_20260814/preflight/phase1_generator_g1",
)
DINO = "/network-volume/hungph-data/pretrained/3dino_vit_weights.pth"


def now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    temporary = f"{path}.tmp.{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def source_sha256():
    digest = hashlib.sha256()
    paths = []
    for base, _, files in os.walk(f"{CODE}/eviko_conv"):
        paths.extend(os.path.join(base, name) for name in files if name.endswith(".py"))
    for path in sorted(paths):
        digest.update(path.encode())
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def log(message):
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with open(f"{OUT}/preflight.log", "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def build_spec(name, context, no_share):
    run_cfg = RunConfig(
        backbone="vit_3dino", loss_type="focal", pretrained_path=DINO,
        train_bs=8, num_workers=8, seed=42,
    ).validate()
    model, adapter_cfg = build_eviko_model(
        run_cfg, dp=16, dense_mode="full", dense_mix="weighted_sum",
        use_adapter=True, use_vpt=True, vpt_len=5, vpt_ctx=context,
        vpt_share_up=not no_share, vpt_pool="attn", vpt_mode="context",
        vpt_base_mode="no_base", use_ml=False,
    )
    return model, {
        "name": name,
        "backbone": "native_3dino_vit_large_24",
        "adapter": "dense/full/weighted_sum/W24/dp16",
        "source": context,
        "decoder": "no_share" if no_share else "share",
        "base_mode": "no_base",
        "num_prompts": 5,
        "ml_loss": False,
        "head": "cls_only",
        "dim": adapter_cfg.dim,
        "depth": adapter_cfg.depth,
    }


def finite(label, value):
    if not torch.isfinite(value).all():
        raise RuntimeError(f"non-finite {label}")


def dry_run(name, context, no_share):
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model, specification = build_spec(name, context, no_share)
    model = model.to(device).train()
    if model.vpt_gen.P_base is not None:
        raise RuntimeError("no-base preflight found P_base")
    if any(layer.bias is not None for layer in model.vpt_gen.W_gen):
        raise RuntimeError("no-base preflight found generator bias")
    if model.use_ml:
        raise RuntimeError("no-base preflight enables ML loss")
    # InflatedViT exposes the embedding width through its CLS tensor, not an
    # ``embed_dim`` attribute.  This remains a structural CLS-only assertion
    # without assuming a timm-specific backbone API.
    if model.head.fc.in_features != model.backbone.cls_token.shape[-1]:
        raise RuntimeError("G1 must use a CLS-only classifier head")

    images = torch.rand(8, 1, 120, 160, 160, device=device)
    labels = torch.arange(8, device=device) % 5
    model.reset_generator_stats()
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(images)
        loss = F.cross_entropy(logits.float(), labels)
    finite("logits", logits)
    finite("loss", loss)
    loss.backward()
    model.capture_generator_gradients()
    gradient_tensors = 0
    for parameter in model.parameters():
        if parameter.requires_grad and parameter.grad is not None:
            finite("gradient", parameter.grad)
            gradient_tensors += 1
    if gradient_tensors == 0:
        raise RuntimeError("no trainable gradients")
    torch.cuda.synchronize(device)
    result = {
        **specification,
        "input_shape": [8, 1, 120, 160, 160],
        "logits_shape": list(logits.shape),
        "loss": float(loss.detach().cpu()),
        "finite_logits_loss_gradients": True,
        "trainable_gradient_tensors": gradient_tensors,
        "generator_diagnostics": model.generator_diagnostics(),
        "pretrain_load_audit": getattr(model.backbone, "pretrain_load_audit", None),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }
    del model, images, labels, logits, loss
    torch.cuda.empty_cache()
    return result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for B8 BF16 generator preflight")
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/preflight.log", "w").close()
    manifest = {
        "status": "RUNNING", "started_at": now(), "batch": 8,
        "checkpoint": {"path": DINO, "bytes": os.path.getsize(DINO), "sha256": sha256(DINO)},
        "source_sha256": source_sha256(), "runs": {}, "block_reason": None,
    }
    atomic_json(f"{OUT}/manifest.json", manifest)
    try:
        for spec in (
            ("phase1_run7_attnpool_pre_share_no_base", "prebus", False),
            ("phase1_run8_attnpool_both_noshare_no_base", "dualbus_gated", True),
        ):
            log(f"START {spec[0]}")
            manifest["runs"][spec[0]] = dry_run(*spec)
            atomic_json(f"{OUT}/manifest.json", manifest)
            log(f"PASS {spec[0]}")
    except Exception as exc:
        manifest["status"] = "BLOCKED"
        manifest["block_reason"] = f"{type(exc).__name__}: {exc}"
        manifest["finished_at"] = now()
        atomic_json(f"{OUT}/manifest.json", manifest)
        log(f"BLOCKED {manifest['block_reason']}")
        raise
    manifest["status"] = "PASS"
    manifest["finished_at"] = now()
    atomic_json(f"{OUT}/manifest.json", manifest)
    with open(f"{OUT}/PASS", "w", encoding="utf-8") as handle:
        handle.write("PASS\n")
    log("PASS Phase-1 generator G1 preflight")


if __name__ == "__main__":
    main()

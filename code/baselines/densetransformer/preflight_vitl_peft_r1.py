"""Batch-8 BF16 admission for the 2026-11 ViT-L/16 PEFT campaign.

This is an operational preflight, not a scientific training run. It strictly
loads the requested pretrained checkpoint and performs one forward/backward
pass for each of the six exact PEFT/prompt combinations before the queue starts.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F


HERE = Path(__file__).resolve().parent
BASELINES = HERE.parent
CODE = BASELINES.parent
sys.path.insert(0, str(BASELINES))
sys.path.insert(0, str(HERE))

from common.config import Config
from src.model import build_model


ARCH = {
    "dim": 1024,
    "depth": 24,
    "heads": 16,
    "mlp_dim": 4096,
    "dim_head": 64,
}
BASE_MODEL = {
    **ARCH,
    "image_size": 160,
    "image_patch_size": 16,
    "frames": 120,
    "frame_patch_size": 12,
    "channels": 1,
    "pool": "cls",
    "freeze_vit": True,
    "pos_embed_strategy": "original",
    "patch_embed_strategy": "center_weighted",
    "patch_rgb_reduce": "sum",
    "adapter_mode": "identity",
    "pre_adapter_mode": "identity",
    "post_adapter_mode": "identity",
    "window": 0,
    "dense_mix": "concat",
    "prompt_mode": "none",
    "num_prompts": 5,
    "guided_prompts": 5,
    "use_prompt_ml": False,
    "ml_beta": 0.05,
    "ml_lambda": 0.05,
    "ml_margin": 0.1,
    "ml_alpha": 32.0,
    "ml_pool": "mean",
    "ml_layers": "last1",
    "task_grad_to_prompt": True,
    "last_prompt_to_head": False,
    "dvpt_num_prompts": 50,
    "dvpt_latent_dim": 20,
    "peft_mode": "none",
    "adaptformer_down_dim": 64,
    "convpass_dim": 16,
    "head_type": "softmax",
    "validation_selected_only": True,
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def source_fingerprint() -> dict:
    paths = [
        HERE / "src" / "model.py",
        HERE / "train.py",
        HERE / "preflight_vitl_peft_r1.py",
        BASELINES / "common" / "config.py",
        BASELINES / "common" / "data.py",
        BASELINES / "common" / "engine.py",
        BASELINES / "common" / "runner.py",
    ]
    files = [{"path": str(path), "sha256": sha256_file(path)} for path in paths]
    aggregate = hashlib.sha256(
        "\n".join(f"{row['sha256']}  {row['path']}" for row in files).encode()
    ).hexdigest()
    return {"aggregate_sha256": aggregate, "files": files}


def variants() -> list[tuple[str, str, str]]:
    return [
        ("adaptformer", "adaptformer", "none"),
        ("convpass", "convpass", "none"),
        ("dvpt", "none", "dvpt"),
        ("davpt_b2", "none", "davpt"),
        ("adaptformer_davpt_b2", "adaptformer", "davpt"),
        ("convpass_davpt_b2", "convpass", "davpt"),
    ]


def build_kwargs(peft_mode: str, prompt_mode: str) -> dict:
    kwargs = dict(BASE_MODEL)
    kwargs["peft_mode"] = peft_mode
    kwargs["prompt_mode"] = prompt_mode
    if prompt_mode == "davpt":
        kwargs.update(
            {
                "use_prompt_ml": True,
                "ml_beta": 0.05,
                "ml_lambda": 0.05,
                "ml_margin": 0.1,
                "ml_alpha": 32.0,
                "ml_pool": "mean",
                "ml_layers": "last1",
                "last_prompt_to_head": False,
            }
        )
    if prompt_mode == "dvpt":
        kwargs["dvpt_num_prompts"] = 50
        kwargs["dvpt_latent_dim"] = 20
    return kwargs


def verify_load_audit(model) -> dict:
    audit = getattr(model, "pretrain_load_audit", None)
    if not isinstance(audit, dict) or not audit:
        raise RuntimeError("ViT loader did not produce pretrain_load_audit")
    if audit.get("backbone_random_fallback", True):
        raise RuntimeError("ViT loader reports random-initialized backbone fallback")
    required = audit.get("required_backbone_target_key_count")
    loaded = audit.get("required_backbone_target_keys_loaded")
    if required is None or loaded != required:
        raise RuntimeError(f"incomplete ViT load: required={required} loaded={loaded}")
    if audit.get("unexpected_keys"):
        raise RuntimeError(f"unexpected pretrained keys: {audit['unexpected_keys'][:12]}")
    # Newly initialized PEFT modules, prompt tensors and the KL head are
    # expected in missing_keys; the required-backbone count above is the
    # strict check that no pretrained ViT tensor was omitted.
    return audit


def run_variant(name: str, peft_mode: str, prompt_mode: str, checkpoint: str,
                batch_size: int, device: torch.device) -> dict:
    kwargs = build_kwargs(peft_mode, prompt_mode)
    cfg = Config(
        pretrained_path=checkpoint,
        mode="ordinal",
        model_kwargs=kwargs,
    )
    model = build_model(cfg)
    audit = verify_load_audit(model)
    trainable_params = sum(parameter.numel() for parameter in model.parameters()
                           if parameter.requires_grad)
    if trainable_params <= 0:
        raise RuntimeError(f"{name}: no trainable parameters")
    model = model.to(device)
    model.train()
    labels = torch.arange(batch_size, device=device, dtype=torch.long) % 5
    images = torch.rand(batch_size, 1, 120, 160, 160, device=device)
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(images)
        loss = F.cross_entropy(logits.float(), labels)
        if getattr(model, "use_prompt_ml", False):
            loss = loss + model.ml_loss(labels)
    if not torch.isfinite(logits).all() or not torch.isfinite(loss):
        raise RuntimeError(f"{name}: non-finite logits or loss")
    loss.backward()
    gradient_count = 0
    for parameter_name, parameter in model.named_parameters():
        if parameter.requires_grad and parameter.grad is not None:
            if not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"{name}: non-finite gradient at {parameter_name}")
            gradient_count += 1
    if gradient_count == 0:
        raise RuntimeError(f"{name}: backward produced no trainable gradients")
    torch.cuda.synchronize(device)
    result = {
        "status": "PASS",
        "model_kwargs": kwargs,
        "trainable_params": trainable_params,
        "trainable_gradient_tensor_count": gradient_count,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "elapsed_seconds": time.monotonic() - started,
        "load_audit": {
            key: audit.get(key)
            for key in (
                "checkpoint_format", "source_key_count", "mapped_source_key_count",
                "loaded_target_key_count", "required_backbone_target_key_count",
                "required_backbone_target_keys_loaded", "unexpected_keys",
            )
        },
        "newly_initialized_target_key_count": len(audit.get("missing_keys", [])),
        "newly_initialized_target_key_examples": audit.get("missing_keys", [])[:20],
    }
    del loss, logits, images, labels, model, cfg
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_path", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    checkpoint = Path(args.pretrained_path).resolve()
    out_dir = Path(args.out_dir).resolve()
    manifest_path = out_dir / "manifest.json"
    if args.batch != 8:
        raise ValueError("R1 admission is fixed to physical batch 8")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for ViT-L batch-8 admission")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not report BF16 support")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing ViT-L checkpoint: {checkpoint}")
    if manifest_path.exists():
        raise FileExistsError(
            f"refusing to overwrite existing preflight manifest: {manifest_path}; "
            "review the old attempt and choose a fresh output directory"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "campaign": "20gb_vitl_peft_r1_20261113",
        "status": "RUNNING",
        "started_at": utc_now(),
        "architecture": ARCH,
        "batch_size": args.batch,
        "precision": "bfloat16",
        "checkpoint": {
            "path": str(checkpoint),
            "file_size_bytes": checkpoint.stat().st_size,
            "sha256": sha256_file(checkpoint),
        },
        "source": source_fingerprint(),
        "variants": {},
        "block_reason": None,
    }
    atomic_json(manifest_path, manifest)

    device = torch.device("cuda")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    try:
        for name, peft_mode, prompt_mode in variants():
            print(f"PREFLIGHT_START {name}", flush=True)
            manifest["variants"][name] = run_variant(
                name, peft_mode, prompt_mode, str(checkpoint), args.batch, device
            )
            atomic_json(manifest_path, manifest)
            result = manifest["variants"][name]
            print(
                f"PREFLIGHT_PASS {name} trainable={result['trainable_params']} "
                f"peak_allocated={result['peak_allocated_bytes'] / 1024**3:.3f} GiB",
                flush=True,
            )
    except Exception as exc:
        manifest["status"] = "BLOCKED_ADMISSION" if isinstance(
            exc, torch.cuda.OutOfMemoryError
        ) else "FAILED"
        manifest["block_reason"] = f"{type(exc).__name__}: {exc}"
        manifest["finished_at"] = utc_now()
        atomic_json(manifest_path, manifest)
        raise

    manifest["status"] = "PASS"
    manifest["finished_at"] = utc_now()
    atomic_json(manifest_path, manifest)
    print(f"PREFLIGHT_PASS_ALL manifest={manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

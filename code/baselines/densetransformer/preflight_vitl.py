"""Strict ViT-L ImageNet-21k load and BF16 preflight for DenseTransformer.

This is intentionally a pre-launch check: a non-zero exit means the caller
must mark every ViT-L run blocked rather than attempting a random-init run.
"""

import argparse
import contextlib
import hashlib
import json
import os
import shlex
import sys
import time
from datetime import datetime, timezone

import torch
import torch.nn.functional as F


_HERE = os.path.dirname(os.path.abspath(__file__))
_BASELINES = os.path.dirname(_HERE)
_CODE = os.path.dirname(_BASELINES)
sys.path.insert(0, _BASELINES)
sys.path.insert(0, _HERE)

from common.config import Config
from src.model import build_model


ARCH = {
    "dim": 1024,
    "depth": 24,
    "heads": 16,
    "mlp_dim": 4096,
    "dim_head": 64,
}
PROJECT_GAUSSIAN = {
    "patch_embed_strategy": "center_weighted",
    "patch_rgb_reduce": "sum",
    "pos_embed_strategy": "original",
}
DENSE_WINDOW = 24  # ViT-L full detected depth; W12 is only the ViT-B default.


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_fingerprint():
    paths = [
        os.path.join(_HERE, "src", "model.py"),
        os.path.join(_HERE, "train.py"),
        os.path.join(_HERE, "preflight_vitl.py"),
        os.path.join(_BASELINES, "common", "config.py"),
        os.path.join(_BASELINES, "common", "runner.py"),
    ]
    rows = []
    for path in paths:
        rows.append({"path": path, "sha256": sha256_file(path)})
    aggregate = hashlib.sha256(
        "\n".join(f"{row['sha256']}  {row['path']}" for row in rows).encode()
    ).hexdigest()
    return {"aggregate_sha256": aggregate, "files": rows}


def atomic_json(path, value):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


class AuditLogger:
    def __init__(self, path):
        self.path = path

    def write(self, message):
        line = f"[{utc_now()}] {message}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def finite_or_raise(name, value):
    if not torch.isfinite(value).all():
        nonfinite = int((~torch.isfinite(value)).sum().detach().cpu())
        raise RuntimeError(f"non-finite {name}: count={nonfinite}")


def run_batch(model, batch_size, device):
    """Run the exact 120×160×160 volume shape through BF16 forward/backward."""
    labels = torch.arange(batch_size, device=device) % 5
    images = torch.rand(batch_size, 1, 120, 160, 160, device=device)
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(images)
        loss = F.cross_entropy(logits.float(), labels)
    finite_or_raise("logits", logits)
    finite_or_raise("loss", loss)
    loss.backward()

    trainable_grad_tensors = 0
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and parameter.grad is not None:
            finite_or_raise(f"gradient {name}", parameter.grad)
            trainable_grad_tensors += 1
    if trainable_grad_tensors == 0:
        raise RuntimeError("backward produced no trainable gradients")
    torch.cuda.synchronize(device)
    elapsed = time.monotonic() - started
    result = {
        "batch_size": batch_size,
        "input_shape": list(images.shape),
        "logits_shape": list(logits.shape),
        "loss": float(loss.detach().cpu()),
        "finite_logits": True,
        "finite_loss": True,
        "finite_trainable_gradients": True,
        "trainable_gradient_tensor_count": trainable_grad_tensors,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "elapsed_seconds": elapsed,
    }
    del labels, images, logits, loss
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    return result


def build_vitl(pretrained_path, dense_mix, dense_weight_init="legacy_uniform",
               dense_history_init_mass=0.2, dense_history_decay=0.8):
    model_kwargs = {
        **ARCH,
        **PROJECT_GAUSSIAN,
        "conv_dim": 16,
        "window": DENSE_WINDOW,
        "dropout_adapter": 0.3,
        "dense_mix": dense_mix,
        "dense_weight_init": dense_weight_init,
        "dense_history_init_mass": dense_history_init_mass,
        "dense_history_decay": dense_history_decay,
        "dense_token_scope": "all",
        "down_style": "legacy_two_stage",
        "conv_style": "single",
        "activation_style": "legacy",
        "bus_tap": "post_dropout",
        "prompt_mode": "none",
        "freeze_vit": True,
    }
    cfg = Config(pretrained_path=pretrained_path, mode="ordinal", model_kwargs=model_kwargs)
    return build_model(cfg), model_kwargs


def run_variant(pretrained_path, dense_mix, requested_batch, device, logger,
                dense_weight_init="legacy_uniform", dense_history_init_mass=0.2,
                dense_history_decay=0.8):
    model, model_kwargs = build_vitl(
        pretrained_path, dense_mix, dense_weight_init,
        dense_history_init_mass, dense_history_decay,
    )
    audit = getattr(model, "pretrain_load_audit", None)
    if not audit:
        raise RuntimeError("loader did not create pretrain_load_audit")
    if audit["backbone_random_fallback"]:
        raise RuntimeError("loader reports a random-initialized backbone fallback")
    if audit["required_backbone_target_key_count"] != audit["required_backbone_target_keys_loaded"]:
        raise RuntimeError("not every represented backbone parameter was loaded")
    if audit["unexpected_keys"]:
        raise RuntimeError(f"unexpected target keys after load: {audit['unexpected_keys']}")

    torch.cuda.empty_cache()
    model = model.to(device)
    model.train()
    logger.write(
        f"{dense_mix}/{dense_weight_init}: load PASS source={audit['source_key_count']} "
        f"mapped/loaded={audit['mapped_source_key_count']}/{audit['loaded_target_key_count']} "
        f"missing={len(audit['missing_keys'])} unexpected={len(audit['unexpected_keys'])}"
    )
    dry_runs = []
    try:
        # B1 catches architecture/autocast failures before the protocol B8 test.
        dry_runs.append(run_batch(model, 1, device))
        if requested_batch != 1:
            dry_runs.append(run_batch(model, requested_batch, device))
    finally:
        del model
        torch.cuda.empty_cache()
    return {"model_kwargs": model_kwargs, "load_audit": audit, "bf16_dry_runs": dry_runs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pretrained_path",
        default="/network-volume/hungph-data/pretrained/vit_large_patch16_224_orig_in21k.pth",
    )
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--csv_path", default="/network-volume/hungph-data/data/unified_xray_mri_label.csv")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--self_recency_only", action="store_true")
    parser.add_argument("--dense_history_init_mass", type=float, default=0.2)
    parser.add_argument("--dense_history_decay", type=float, default=0.8)
    args = parser.parse_args()

    if args.batch < 1:
        raise ValueError("--batch must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the mandatory BF16 preflight")
    if not os.path.isfile(args.pretrained_path):
        raise FileNotFoundError(f"missing required ViT-L checkpoint: {args.pretrained_path}")
    if not os.path.isfile(args.csv_path):
        raise FileNotFoundError(f"missing data CSV for manifest: {args.csv_path}")

    os.makedirs(args.out_dir, exist_ok=True)
    manifest_path = os.path.join(args.out_dir, "manifest.json")
    log_path = os.path.join(args.out_dir, "preflight.log")
    with open(log_path, "w", encoding="utf-8"):
        pass
    logger = AuditLogger(log_path)
    command = " ".join(shlex.quote(arg) for arg in sys.argv)
    manifest = {
        "schema_version": 1,
        "status": "RUNNING",
        "started_at": utc_now(),
        "command": command,
        "architecture": ARCH,
        "dense_window": DENSE_WINDOW,
        "gaussian_inflation": PROJECT_GAUSSIAN,
        "checkpoint": {
            "path": args.pretrained_path,
            "file_size_bytes": os.path.getsize(args.pretrained_path),
            "sha256": sha256_file(args.pretrained_path),
            "required_format": "bare_state_dict",
        },
        "data": {"csv_path": args.csv_path, "sha256": sha256_file(args.csv_path)},
        "source": source_fingerprint(),
        "requested_protocol_batch": args.batch,
        "variants": {},
        "block_reason": None,
    }
    atomic_json(manifest_path, manifest)
    logger.write(
        f"START ViT-L preflight checkpoint_sha256={manifest['checkpoint']['sha256']} "
        f"bytes={manifest['checkpoint']['file_size_bytes']} B={args.batch}"
    )

    device = torch.device("cuda")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    try:
        variants = (
            [("weighted_sum_self_recency", "weighted_sum", "self_recency_softmax")]
            if args.self_recency_only else
            [("weighted_sum", "weighted_sum", "legacy_uniform"), ("concat", "concat", "legacy_uniform")]
        )
        for name, dense_mix, dense_weight_init in variants:
            logger.write(f"START {name} BF16 dry-run")
            variant = run_variant(
                args.pretrained_path, dense_mix, args.batch, device, logger,
                dense_weight_init=dense_weight_init,
                dense_history_init_mass=args.dense_history_init_mass,
                dense_history_decay=args.dense_history_decay,
            )
            manifest["variants"][name] = variant
            atomic_json(manifest_path, manifest)
            logger.write(
                f"PASS {name} B1_peak={variant['bf16_dry_runs'][0]['peak_allocated_bytes']} "
                f"B{args.batch}_peak={variant['bf16_dry_runs'][-1]['peak_allocated_bytes']}"
            )
    except Exception as exc:
        manifest["status"] = "BLOCKED"
        manifest["block_reason"] = f"{type(exc).__name__}: {exc}"
        manifest["finished_at"] = utc_now()
        atomic_json(manifest_path, manifest)
        logger.write(f"BLOCKED {manifest['block_reason']}")
        raise

    manifest["status"] = "PASS"
    manifest["finished_at"] = utc_now()
    manifest["block_reason"] = None
    atomic_json(manifest_path, manifest)
    with open(os.path.join(args.out_dir, "PASS"), "w", encoding="utf-8") as handle:
        handle.write(f"{manifest['checkpoint']['sha256']}\n")
    logger.write("PASS ViT-L preflight complete; no random backbone fallback was possible")


if __name__ == "__main__":
    main()

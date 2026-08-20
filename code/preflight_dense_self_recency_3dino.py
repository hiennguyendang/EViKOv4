"""Fail-closed native-3DINO BF16 preflight for self+recency DenseBus runs."""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import torch
import torch.nn.functional as F


ROOT = "/network-volume/hungph-data/evk"
CODE = f"{ROOT}/code"
BASELINES = f"{CODE}/baselines"
sys.path[:0] = [CODE, BASELINES]

from common.config import Config
from densetransformer_3dino.src.model import build_model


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


def finite(name, value):
    if not torch.isfinite(value).all():
        raise RuntimeError(f"non-finite {name}")


def initial_row(self_logit, history_logits, layer_idx, temperature=1.0):
    if layer_idx == 0:
        return {"self": 1.0, "history": []}
    alpha = torch.softmax(
        torch.cat([self_logit[layer_idx:layer_idx + 1], history_logits[layer_idx, :layer_idx]]) / temperature, dim=0
    ).detach().cpu()
    return {"self": float(alpha[0]), "history": [float(v) for v in alpha[1:]]}


def fixed_mean_row(layer_idx):
    if layer_idx == 0:
        return {"self": None, "history": []}
    return {"self": None, "history": [1.0 / layer_idx] * layer_idx}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_path", default=f"{ROOT}/../pretrained/3dino_vit_weights.pth")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--dense_mix", choices=["self_recency", "mean", "explore_commit"], default="self_recency")
    parser.add_argument("--history_mass", type=float, default=0.2)
    parser.add_argument("--history_decay", type=float, default=0.8)
    parser.add_argument("--schedule_history_start_mass", type=float, default=0.4)
    args = parser.parse_args()
    if args.batch < 1:
        raise ValueError("--batch must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not os.path.isfile(args.pretrained_path):
        raise FileNotFoundError(args.pretrained_path)

    os.makedirs(args.out_dir, exist_ok=True)
    manifest_path = f"{args.out_dir}/manifest.json"
    manifest = {
        "status": "RUNNING",
        "started_at": now(),
        "checkpoint": {
            "path": args.pretrained_path,
            "file_size_bytes": os.path.getsize(args.pretrained_path),
            "sha256": sha256(args.pretrained_path),
        },
        "dense_mix": args.dense_mix,
        "dense_weight_init": "self_recency_softmax" if args.dense_mix in {"self_recency", "explore_commit"} else "not_applicable",
        "dense_history_init_mass": args.history_mass,
        "dense_schedule_history_start_mass": args.schedule_history_start_mass,
        "dense_history_decay": args.history_decay,
        "requested_protocol_batch": args.batch,
        "block_reason": None,
    }
    atomic_json(manifest_path, manifest)

    cfg = Config(pretrained_path=args.pretrained_path, mode="ordinal", model_kwargs={
        "conv_dim": 16,
        "window": 0,
        "dropout_adapter": 0.3,
        "dense_mix": "weighted_sum" if args.dense_mix in {"self_recency", "explore_commit"} else "mean",
        "dense_weight_init": "self_recency_softmax" if args.dense_mix in {"self_recency", "explore_commit"} else "legacy_uniform",
        "dense_history_init_mass": args.history_mass,
        "dense_history_decay": args.history_decay,
        "dense_scalar_schedule": "explore_commit" if args.dense_mix == "explore_commit" else "none",
        "dense_scalar_lr_mult": 10.0 if args.dense_mix == "explore_commit" else 1.0,
        "dense_schedule_warmup_epochs": 10,
        "dense_temperature_start": 2.0 if args.dense_mix == "explore_commit" else 1.0,
        "dense_temperature_end": 0.5 if args.dense_mix == "explore_commit" else 1.0,
        "dense_schedule_history_start_mass": args.schedule_history_start_mass,
        "adapter_mode": "v3_legacy_exact",
        "prompt_mode": "none",
    })
    try:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        device = torch.device("cuda")
        model = build_model(cfg)
        if args.dense_mix == "explore_commit":
            model.set_dense_scalar_schedule(0, 30)
        audit = getattr(model, "pretrain_load_audit", None)
        if not audit:
            raise RuntimeError("missing native-3DINO load audit")
        if audit.get("backbone_random_fallback"):
            raise RuntimeError("native-3DINO loader reported random backbone fallback")
        manifest["pretrain_load_audit"] = audit
        if args.dense_mix in {"self_recency", "explore_commit"}:
            effective = model.effective_dense_weight_logits()
            pre_W = effective["pre_W"] if effective is not None else model.pre_dense_W
            post_W = effective["post_W"] if effective is not None else model.post_dense_W
            pre_self = effective["pre_self"] if effective is not None else model.pre_dense_self_logit
            post_self = effective["post_self"] if effective is not None else model.post_dense_self_logit
            temperature = 1.0 if effective is None else effective["temperature"]
            manifest["initial_alpha"] = {
                "pre": [initial_row(pre_self, pre_W, l, temperature) for l in range(model.depth)],
                "post": [initial_row(post_self, post_W, l, temperature) for l in range(model.depth)],
            }
        else:
            manifest["fixed_mean_alpha"] = {
                "pre": [fixed_mean_row(l) for l in range(model.depth)],
                "post": [fixed_mean_row(l) for l in range(model.depth)],
            }
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model = model.to(device).train()
        images = torch.rand(args.batch, 1, 120, 160, 160, device=device)
        labels = torch.arange(args.batch, device=device) % 5
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(images)
            loss = F.cross_entropy(logits.float(), labels)
        finite("logits", logits)
        finite("loss", loss)
        loss.backward()
        gradients = 0
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and parameter.grad is not None:
                finite(f"gradient {name}", parameter.grad)
                gradients += 1
        if gradients == 0:
            raise RuntimeError("backward produced no trainable gradients")
        torch.cuda.synchronize(device)
        manifest.update({
            "input_shape": list(images.shape),
            "logits_shape": list(logits.shape),
            "loss": float(loss.detach().cpu()),
            "finite_logits_loss_gradients": True,
            "trainable_gradient_tensors": gradients,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            "status": "PASS",
            "finished_at": now(),
        })
        atomic_json(manifest_path, manifest)
        with open(f"{args.out_dir}/PASS", "w", encoding="utf-8") as handle:
            handle.write(f"{manifest['checkpoint']['sha256']}\n")
    except Exception as exc:
        manifest.update({"status": "BLOCKED", "block_reason": f"{type(exc).__name__}: {exc}", "finished_at": now()})
        atomic_json(manifest_path, manifest)
        raise


if __name__ == "__main__":
    main()

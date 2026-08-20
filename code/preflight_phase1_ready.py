"""BF16 preflight for every Phase-1 run that is ready after the ViT-L W24 gate.

The script deliberately fails closed: no launcher may consume its PASS marker
unless every listed model performed a finite B8 forward/backward from the
specified checkpoint.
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
BASELINES = f"{CODE}/baselines"
sys.path[:0] = [CODE, BASELINES]

from common.config import Config
from densetransformer.src.model import build_model as build_dense
from densetransformer_3dino.src.model import build_model as build_3dino


OUT = f"{ROOT}/output/server_compare/hungph/protocol_bs8_amp_nw8_seed42/phase1_phase2_20260814/preflight/phase1_ready_v2"
VITB = "/network-volume/hungph-data/pretrained/vit_base_patch16_224_in21k.pth"
VITL = "/network-volume/hungph-data/pretrained/vit_large_patch16_224_orig_in21k.pth"
DINO = "/network-volume/hungph-data/pretrained/3dino_vit_weights.pth"


def now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def log(message):
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with open(f"{OUT}/preflight.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def dense_cfg(path, *, dim, depth, heads, mlp_dim, window, dense_mix):
    return Config(pretrained_path=path, mode="ordinal", model_kwargs={
        "dim": dim, "depth": depth, "heads": heads, "mlp_dim": mlp_dim, "dim_head": 64,
        "conv_dim": 16, "window": window, "dropout_adapter": 0.3,
        "dense_mix": dense_mix, "dense_token_scope": "all",
        "down_style": "legacy_two_stage", "conv_style": "single",
        "activation_style": "legacy", "bus_tap": "post_dropout",
        "pre_adapter_mode": "conv_channel", "post_adapter_mode": "conv_spatial",
        "patch_embed_strategy": "center_weighted", "patch_rgb_reduce": "sum",
        "pos_embed_strategy": "original", "prompt_mode": "davpt",
        "num_prompts": 3, "guided_prompts": 3, "use_prompt_ml": True,
        "ml_beta": 0.05, "ml_lambda": 0.05, "ml_pool": "mean", "ml_layers": "last3",
        "task_grad_to_prompt": True, "last_prompt_to_head": True,
    })


def dino_cfg(path, *, prompt):
    return Config(pretrained_path=path, mode="ordinal", model_kwargs={
        "adapter_mode": "none", "window": 0, "dense_mix": "concat",
        "prompt_mode": "davpt" if prompt else "none",
        "num_prompts": 3, "guided_prompts": 3,
        "use_prompt_ml": bool(prompt), "ml_beta": 0.05, "ml_lambda": 0.05,
        "ml_pool": "mean", "ml_last_n": 3, "task_grad_to_prompt": True,
        "prompt_head_mode": "concat" if prompt else "cls",
    })


def finite(name, tensor):
    if not torch.isfinite(tensor).all():
        raise RuntimeError(f"non-finite {name}")


def dry_run(name, build, cfg):
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = build(cfg).to(device)
    model.train()
    images = torch.rand(8, 1, 120, 160, 160, device=device)
    labels = torch.arange(8, device=device) % 5
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(images)
        loss = F.cross_entropy(logits.float(), labels)
        if getattr(model, "use_prompt_ml", False):
            loss = loss + model.ml_loss(labels)
    finite("logits", logits)
    finite("loss", loss)
    loss.backward()
    gradients = 0
    for param in model.parameters():
        if param.requires_grad and param.grad is not None:
            finite("trainable gradient", param.grad)
            gradients += 1
    if not gradients:
        raise RuntimeError("no trainable gradients")
    torch.cuda.synchronize(device)
    result = {
        "model_kwargs": cfg.model_kwargs,
        "pretrain_load_audit": getattr(model, "pretrain_load_audit", None),
        "input_shape": [8, 1, 120, 160, 160],
        "logits_shape": list(logits.shape),
        "loss": float(loss.detach().cpu()),
        "finite_logits_loss_gradients": True,
        "trainable_gradient_tensors": gradients,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }
    del model, images, labels, logits, loss
    torch.cuda.empty_cache()
    log(f"PASS {name} B8 peak={result['peak_allocated_bytes']}")
    return result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/preflight.log", "w").close()
    manifest = {
        "status": "RUNNING", "started_at": now(), "batch": 8,
        "checkpoints": {p: {"bytes": os.path.getsize(p), "sha256": file_hash(p)} for p in (VITB, VITL, DINO)},
        "runs": {}, "block_reason": None,
    }
    write_json(f"{OUT}/manifest.json", manifest)
    specs = [
        ("run1_vitb_g2", build_dense, dense_cfg(VITB, dim=768, depth=12, heads=12, mlp_dim=3072, window=12, dense_mix="concat")),
        ("run4_vitl_w24_concat_g2", build_dense, dense_cfg(VITL, dim=1024, depth=24, heads=16, mlp_dim=4096, window=24, dense_mix="concat")),
        ("run5_3dino_head_only", build_3dino, dino_cfg(DINO, prompt=False)),
        ("run6_3dino_davpt_only_g2", build_3dino, dino_cfg(DINO, prompt=True)),
    ]
    try:
        for name, build, cfg in specs:
            log(f"START {name}")
            manifest["runs"][name] = dry_run(name, build, cfg)
            write_json(f"{OUT}/manifest.json", manifest)
    except Exception as exc:
        manifest["status"] = "BLOCKED"
        manifest["block_reason"] = f"{type(exc).__name__}: {exc}"
        manifest["finished_at"] = now()
        write_json(f"{OUT}/manifest.json", manifest)
        log(f"BLOCKED {manifest['block_reason']}")
        raise
    manifest["status"] = "PASS"
    manifest["finished_at"] = now()
    write_json(f"{OUT}/manifest.json", manifest)
    with open(f"{OUT}/PASS", "w") as f:
        f.write("PASS\n")
    log("PASS Phase-1 ready preflight")


if __name__ == "__main__":
    main()

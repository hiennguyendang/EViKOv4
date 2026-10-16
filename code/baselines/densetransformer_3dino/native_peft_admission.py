"""One-epoch, no-test BF16/checkpoint-resume admission for native 3DINO PEFT."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
from focal_loss.focal_loss import FocalLoss

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))

from common.checkpoint import TrainingState, resume_training
from common.config import Config
from common.data import build_dataloaders, seed_everything
from common.engine import train
from common.runner import _setup_logging, build_optimizer_scheduler
from densetransformer_3dino.src.native_peft import (
    build_adaptformer_model,
    build_convpass_model,
    build_dvpt_model,
    build_evp_fft_model,
    build_lora_model,
    build_ssf_model,
    build_vpt_model,
)


BUILDERS = {
    "vpt_3dino": build_vpt_model,
    "lora_3dino": build_lora_model,
    "adaptformer_3dino": build_adaptformer_model,
    "dvpt_3dino": build_dvpt_model,
    "evp_fft_3dino": build_evp_fft_model,
    "ssf_3dino": build_ssf_model,
    "convpass_3dino": build_convpass_model,
}


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def method_kwargs(args) -> dict:
    result = {"model_variant": args.model_variant, "validation_selected_only": True}
    if args.model_variant == "vpt_3dino":
        result.update({"num_prompts": args.peft_num_prompts or 8,
                       "prompt_dim": args.vpt_prompt_dim,
                       "prompt_dropout": args.vpt_prompt_dropout})
    elif args.model_variant == "lora_3dino":
        result.update({"lora_r": args.lora_r, "lora_alpha": args.lora_alpha})
    elif args.model_variant == "adaptformer_3dino":
        result["adapter_down_dim"] = args.adaptformer_down_dim
    elif args.model_variant == "dvpt_3dino":
        result.update({"num_prompts": args.peft_num_prompts or 50,
                       "latent_dim": args.dvpt_latent_dim})
    elif args.model_variant == "evp_fft_3dino":
        result.update({"scale_factor": args.evp_scale_factor,
                       "freq_nums": args.evp_freq_nums,
                       "input_type": "fft"})
    elif args.model_variant == "convpass_3dino":
        result["conv_dim"] = args.conv_dim
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-variant", choices=sorted(BUILDERS), required=True)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, required=True)
    parser.add_argument("--concurrent-sessions", type=int, default=1)
    parser.add_argument("--conv-dim", "--conv_dim", dest="conv_dim", type=int, default=16)
    parser.add_argument("--peft-num-prompts", "--peft_num_prompts", dest="peft_num_prompts", type=int, default=None)
    parser.add_argument("--vpt-prompt-dim", "--vpt_prompt_dim", dest="vpt_prompt_dim", type=int, default=64)
    parser.add_argument("--vpt-prompt-dropout", "--vpt_prompt_dropout", dest="vpt_prompt_dropout", type=float, default=0.0)
    parser.add_argument("--lora-r", "--lora_r", dest="lora_r", type=int, default=4)
    parser.add_argument("--lora-alpha", "--lora_alpha", dest="lora_alpha", type=int, default=4)
    parser.add_argument("--adaptformer-down-dim", "--adaptformer_down_dim", dest="adaptformer_down_dim", type=int, default=64)
    parser.add_argument("--dvpt-latent-dim", "--dvpt_latent_dim", dest="dvpt_latent_dim", type=int, default=20)
    parser.add_argument("--evp-scale-factor", "--evp_scale_factor", dest="evp_scale_factor", type=int, default=4)
    parser.add_argument("--evp-freq-nums", "--evp_freq_nums", dest="evp_freq_nums", type=float, default=0.25)
    args = parser.parse_args()

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("admission requires CUDA with BF16 support")
    for path in (args.pretrained, args.csv):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    if not Path(args.data_root).is_dir():
        raise FileNotFoundError(args.data_root)
    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(
        path.name != "command.txt" for path in out_dir.iterdir()
    ):
        raise FileExistsError(f"refusing to overwrite non-empty admission folder: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    _setup_logging(str(out_dir))

    kwargs = method_kwargs(args)
    cfg = Config(
        csv_path=args.csv,
        data_root=args.data_root,
        data_pipeline="ijepa_r1",
        pretrained_path=args.pretrained,
        out_dir=str(out_dir),
        mode="ordinal",
        epochs=30,
        stop_after_epoch=1,
        train_bs=8,
        eval_bs=4,
        num_workers=args.num_workers,
        lr=1e-4,
        max_lr=3e-4,
        pct_start=0.2,
        patience=10,
        min_epochs_before_early_stop=25,
        grad_clip=1.0,
        weight_decay=0.0,
        focal_gamma=1.2,
        seed=args.seed,
        early_stop_metric="accuracy",
        amp=True,
        model_kwargs=kwargs,
    )

    seed_everything(args.seed)
    device = "cuda"
    loader_started = time.monotonic()
    train_loader, val_loader, _ = build_dataloaders(cfg)
    loader_build_seconds = time.monotonic() - loader_started
    model = BUILDERS[args.model_variant](cfg).to(device)
    audit = getattr(model, "pretrain_load_audit", {})
    source_meta = audit.get("source_meta", {}) if isinstance(audit, dict) else {}
    if (source_meta.get("dim"), source_meta.get("depth")) != (1024, 24):
        raise RuntimeError(f"unexpected native 3DINO architecture metadata: {source_meta}")
    if audit.get("backbone_random_fallback") or audit.get("missing_keys") or audit.get("unexpected_keys"):
        raise RuntimeError(f"native 3DINO pretrained-load audit failed: {audit}")
    if not bool(getattr(model, "checkpoint_trainable_only", False)):
        raise RuntimeError("PEFT model must save only trainable parameters for safe resume storage")
    backbone_trainables = {
        name for name, parameter in model.backbone.named_parameters()
        if parameter.requires_grad
    }
    if args.model_variant == "lora_3dino":
        # LoRA wraps each frozen QKV projection inside the backbone module, so
        # the injected A/B matrices are named below backbone even though the
        # pretrained projection itself must remain frozen.
        expected_lora = {
            f"blocks.{index}.attn.qkv.{branch}.weight"
            for index in range(int(source_meta["depth"]))
            for branch in ("a_q", "b_q", "a_v", "b_v")
        }
        if backbone_trainables != expected_lora:
            unexpected = sorted(backbone_trainables - expected_lora)
            missing = sorted(expected_lora - backbone_trainables)
            raise RuntimeError(
                "native LoRA frozen-backbone audit failed: "
                f"unexpected trainable backbone parameters={unexpected[:12]}, "
                f"missing LoRA parameters={missing[:12]}"
            )
    elif backbone_trainables:
        raise RuntimeError(
            "frozen native 3DINO backbone unexpectedly has trainable parameters: "
            f"{sorted(backbone_trainables)[:12]}"
        )
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable_params <= 0:
        raise RuntimeError("PEFT model has no trainable parameters")

    criterion = FocalLoss(gamma=cfg.focal_gamma)
    optimizer, scheduler = build_optimizer_scheduler(model, cfg, len(train_loader))
    if len(optimizer.param_groups) != 1:
        raise RuntimeError("expected one Adam parameter group for this PEFT probe")

    torch.cuda.reset_peak_memory_stats()
    train_started = time.monotonic()
    state = train(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        device, cfg, TrainingState(),
    )
    train_seconds = time.monotonic() - train_started
    if state.current_epoch != 0:
        raise RuntimeError(
            f"expected exactly one completed admission epoch; got {state.current_epoch + 1}"
        )
    last_path = out_dir / "last.pt"
    if not last_path.is_file() or last_path.stat().st_size == 0:
        raise RuntimeError("one-epoch admission did not write last.pt")
    saved = torch.load(last_path, map_location="cpu", weights_only=False)
    if not saved.get("partial_model_state", False):
        raise RuntimeError("last.pt contains a full backbone; trainable-only checkpoint contract failed")
    expected_trainables = {name for name, p in model.named_parameters() if p.requires_grad}
    if set(saved.get("trainable_param_names", ())) != expected_trainables:
        raise RuntimeError("checkpoint trainable-parameter manifest differs from the model")
    scheduler_last_epoch = scheduler.last_epoch
    scheduler_last_lr = scheduler.get_last_lr()

    peak_allocated_gb = torch.cuda.max_memory_allocated() / 1024**3
    peak_reserved_gb = torch.cuda.max_memory_reserved() / 1024**3
    del saved, optimizer, scheduler, model
    gc.collect()
    torch.cuda.empty_cache()

    # Rebuild the frozen backbone from the declared checkpoint and prove that
    # trainable weights, Adam moments and OneCycle state can be resumed.
    resumed_model = BUILDERS[args.model_variant](cfg).to(device)
    resumed_optimizer, resumed_scheduler = build_optimizer_scheduler(
        resumed_model, cfg, len(train_loader)
    )
    resumed_model, resumed_optimizer, resumed_scheduler, resume_epoch, resume_state = resume_training(
        resumed_model, resumed_optimizer, resumed_scheduler,
        str(last_path), device, loader=train_loader,
    )
    if resume_epoch != 1 or not resumed_optimizer.state:
        raise RuntimeError(
            f"checkpoint resume failed: resume_epoch={resume_epoch}, "
            f"optimizer_states={len(resumed_optimizer.state)}"
        )
    if resumed_scheduler.last_epoch != scheduler_last_epoch:
        raise RuntimeError(
            f"scheduler resume mismatch: {resumed_scheduler.last_epoch} != {scheduler_last_epoch}"
        )
    if resumed_scheduler.get_last_lr() != scheduler_last_lr:
        raise RuntimeError("scheduler LR state changed on resume")

    result = {
        "status": "PASS",
        "model_variant": args.model_variant,
        "model_kwargs": kwargs,
        "seed": args.seed,
        "concurrent_sessions": args.concurrent_sessions,
        "data_pipeline": cfg.data_pipeline,
        "csv_path": str(Path(args.csv).resolve()),
        "csv_sha256": sha256_file(args.csv),
        "data_root": str(Path(args.data_root).resolve()),
        "pretrained_path": str(Path(args.pretrained).resolve()),
        "pretrained_sha256": sha256_file(args.pretrained),
        "train_batch": cfg.train_bs,
        "eval_batch": cfg.eval_bs,
        "train_workers": cfg.num_workers,
        "eval_workers": max(1, cfg.num_workers // 2),
        "bf16_amp": cfg.amp,
        "epochs_completed": state.current_epoch + 1,
        "resume_epoch": resume_epoch,
        "optimizer_state_tensors": len(resumed_optimizer.state),
        "scheduler_last_epoch": resumed_scheduler.last_epoch,
        "trainable_params": trainable_params,
        "checkpoint_bytes": last_path.stat().st_size,
        "peak_allocated_gb": peak_allocated_gb,
        "peak_reserved_gb": peak_reserved_gb,
        "loader_build_seconds": loader_build_seconds,
        "one_epoch_train_and_validation_seconds": train_seconds,
        "best_val_accuracy": state.val_acc_max,
        "best_val_qwk": state.val_kappa_max,
        "test_split_evaluated": False,
        "pretrained_load_audit": audit,
        "resume_state_epoch": resume_state.get("current_epoch") if isinstance(resume_state, dict) else None,
    }
    (out_dir / "admission_summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

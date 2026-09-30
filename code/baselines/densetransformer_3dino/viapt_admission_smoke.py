"""Train-only, one-epoch admission run for 3DINO no-adapter ViaPT C3 + ML."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from focal_loss.focal_loss import FocalLoss

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))

from common.config import Config
from common.data import CustomDataset, seed_everything, seed_worker
from common.engine import train_one_epoch
from common.runner import (
    _fit_viapt_train_only_pca,
    _initialize_semantic_mapping,
    build_optimizer_scheduler,
)
from densetransformer_3dino.src.viapt_model import build_viapt_model
from ijepa.data import build_transforms


def main() -> int:
    parser = argparse.ArgumentParser("ViaPT C3 train-only admission smoke")
    parser.add_argument("--csv_path", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--pretrained_path", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--train_bs", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--viapt_pca_dim", type=int, default=128)
    parser.add_argument("--viapt_pca_max_samples", type=int, default=2048)
    args = parser.parse_args()

    out = Path(args.out_dir)
    allowed_existing = {
        "command.txt", "run_provenance.json", "dataset_manifest.json",
        "source.sha256", "return_code.txt", "admission.stdout.log",
    }
    if out.exists():
        unexpected = [path.name for path in out.iterdir()
                      if path.name not in allowed_existing]
        if unexpected or (out / "admission.json").exists():
            raise RuntimeError(f"refusing to overwrite prior ViaPT smoke output: {unexpected}")
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=out / "training_log.txt", level=logging.INFO,
        format="%(asctime)s - %(message)s", force=True,
    )
    (out / "scope.txt").write_text(
        "Train-only admission smoke: fits ViaPT PCA, initializes the static "
        "metric-proxy mapping, and completes one full training epoch. The "
        "validation and test splits are not loaded.\n"
    )
    torch.set_num_threads(4)
    seed_everything(args.seed)

    frame = pd.read_csv(args.csv_path)
    if not {"subset", "mri_path", "kl_grade"}.issubset(frame.columns):
        raise RuntimeError("R1 CSV requires subset, mri_path, and kl_grade columns")
    split = frame["subset"].astype(str).str.strip().str.lower()
    train_frame = frame.loc[split == "train"].reset_index(drop=True)
    if train_frame.empty:
        raise RuntimeError("CSV contains no train rows")

    train_transform, _ = build_transforms()
    train_dataset = CustomDataset(train_frame, args.data_root, train_transform, mode="ordinal")
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.train_bs,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=False,
    )
    model_kwargs = {
        "model_variant": "viapt_c3",
        "adapter_mode": "none",
        "prompt_mode": "davpt",
        "num_prompts": 5,
        "guided_prompts": 2,
        "use_prompt_ml": True,
        "ml_beta": 0.05,
        "ml_lambda": 0.05,
        "ml_margin": 0.1,
        "ml_alpha": 32.0,
        "ml_pool": "mean",
        "ml_last_n": 1,
        "task_grad_to_prompt": True,
        "last_prompt_to_head": False,
        "prompt_head_mode": "cls",
        "viapt_mode": "c3",
        "viapt_instance_prompts": 3,
        "viapt_pca_dim": args.viapt_pca_dim,
        "viapt_pca_max_samples": args.viapt_pca_max_samples,
        "viapt_sample_mode": "fixed",
        "viapt_kl_beta": 0.01,
        "viapt_ml_layer_policy": "first_block_static_domain_proxies",
    }
    cfg = Config(
        csv_path=args.csv_path,
        data_root=args.data_root,
        data_pipeline="ijepa_r1",
        out_dir=str(out),
        pretrained_path=args.pretrained_path,
        mode="ordinal",
        epochs=30,
        train_bs=args.train_bs,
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
        model_kwargs=model_kwargs,
    )
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("ViaPT admission requires CUDA with BF16 support")
    device = "cuda"
    os.environ.setdefault("DAVPT_MAPPING_WORKERS", str(args.num_workers))

    model = build_viapt_model(cfg).to(device)
    _fit_viapt_train_only_pca(model, train_loader, device, True, cfg)
    _initialize_semantic_mapping(model, train_loader, device, True, cfg)
    criterion = FocalLoss(gamma=cfg.focal_gamma)
    optimizer, scheduler = build_optimizer_scheduler(model, cfg, len(train_loader))
    model.set_viapt_epoch(1)
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    train_loss, train_metrics = train_one_epoch(
        model, train_loader, criterion, optimizer, scheduler, device,
        epoch=0, num_classes=cfg.num_classes, grad_clip=cfg.grad_clip, amp=True,
    )

    gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    if not gradients or any(grad is None for grad in gradients):
        missing = [name for name, param in model.named_parameters()
                   if param.requires_grad and param.grad is None]
        raise RuntimeError(f"ViaPT smoke left trainable parameters without gradients: {missing[:10]}")
    if any(not torch.isfinite(grad).all() for grad in gradients):
        raise RuntimeError("ViaPT smoke produced non-finite gradients")
    if not torch.isfinite(torch.tensor(train_loss)):
        raise RuntimeError(f"ViaPT smoke produced a non-finite loss: {train_loss}")

    result = {
        "status": "PASS",
        "kind": "train_only_admission_smoke",
        "epochs_completed": 1,
        "steps": len(train_loader),
        "train_rows": len(train_dataset),
        "validation_loaded": False,
        "test_loaded": False,
        "train_loss": float(train_loss),
        "train_metrics": train_metrics,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "gradient_tensors": len(gradients),
        "peak_vram_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "peak_vram_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
        "viapt_pca": model.viapt_pca_info,
        "static_metric_proxies": 2,
        "metric_layers": [0],
        "elapsed_seconds": time.time() - started,
        "config": vars(cfg),
    }
    with (out / "admission.json").open("w") as handle:
        json.dump(result, handle, indent=2, default=str)
        handle.write("\n")
    print(
        f"[PASS] ViaPT train-only smoke: one epoch, steps={len(train_loader)}, "
        f"loss={train_loss:.6f}, peak_reserved={result['peak_vram_reserved_gib']:.2f} GiB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise

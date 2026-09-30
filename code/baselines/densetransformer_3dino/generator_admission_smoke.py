"""One-train-epoch admission smoke for the 3DINO no-adapter generator.

This intentionally builds only the train split and never evaluates validation
or test data. It is an infrastructure gate, not a reported experiment.
"""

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
from common.runner import _fit_generator_train_only_pca, build_optimizer_scheduler
from common.engine import train_one_epoch
from densetransformer_3dino.src.generator import build_generator_model
from ijepa.data import build_transforms


def main() -> int:
    parser = argparse.ArgumentParser("3DINO generator train-only admission smoke")
    parser.add_argument("--csv_path", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--pretrained_path", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--train_bs", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generator_rank", type=int, default=128)
    parser.add_argument("--generator_pca_dim", type=int, default=128)
    parser.add_argument("--generator_pca_max_samples", type=int, default=2048)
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
            raise RuntimeError(
                f"refusing to overwrite a prior smoke result in {out}: "
                f"{unexpected or ['admission.json']}"
            )
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=out / "training_log.txt", level=logging.INFO,
        format="%(asctime)s - %(message)s", force=True,
    )
    (out / "scope.txt").write_text(
        "Admission smoke only. Reads the train split for PCA fitting and one "
        "complete training epoch. Validation and test splits are not loaded.\n"
    )
    torch.set_num_threads(4)
    seed_everything(args.seed)

    frame = pd.read_csv(args.csv_path)
    if "subset" in frame.columns:
        split = frame["subset"].astype(str).str.strip().str.lower()
        frame = frame.loc[split == "train"].reset_index(drop=True)
    if frame.empty:
        raise RuntimeError("CSV contains no train rows")
    if "kl_grade" not in frame or "mri_path" not in frame:
        raise RuntimeError("train CSV requires mri_path and kl_grade columns")

    train_transform, _ = build_transforms()
    train_dataset = CustomDataset(frame, args.data_root, train_transform, mode="ordinal")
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
        model_kwargs={
            "model_variant": "generator_litegru",
            "generator_prompt_count": 5,
            "generator_rank": args.generator_rank,
            "generator_pca_dim": args.generator_pca_dim,
            "generator_pca_max_samples": args.generator_pca_max_samples,
            "adapter_mode": "none",
            "prompt_mode": "none",
        },
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Generator admission requires CUDA with BF16 support")

    model = build_generator_model(cfg).to(device)
    _fit_generator_train_only_pca(model, train_loader, device, True, cfg)
    criterion = FocalLoss(gamma=cfg.focal_gamma)
    optimizer, scheduler = build_optimizer_scheduler(model, cfg, len(train_loader))
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    train_loss, train_metrics = train_one_epoch(
        model, train_loader, criterion, optimizer, scheduler, device,
        epoch=0, num_classes=cfg.num_classes, grad_clip=cfg.grad_clip, amp=True,
    )

    gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    if not gradients or any(grad is None for grad in gradients):
        raise RuntimeError("one-epoch smoke left a trainable parameter without a gradient")
    if any(not torch.isfinite(grad).all() for grad in gradients):
        raise RuntimeError("one-epoch smoke produced a non-finite gradient")
    if not torch.isfinite(torch.tensor(train_loss)):
        raise RuntimeError(f"non-finite one-epoch loss: {train_loss}")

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
        "generator_pca": model.generator_pca_info,
        "elapsed_seconds": time.time() - started,
        "config": vars(cfg),
    }
    with (out / "admission.json").open("w") as handle:
        json.dump(result, handle, indent=2, default=str)
        handle.write("\n")
    print(
        f"[PASS] generator train-only smoke: one epoch, steps={len(train_loader)}, "
        f"loss={train_loss:.6f}, peak_reserved={result['peak_vram_reserved_gib']:.2f} GiB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BaseException:
        traceback.print_exc()
        raise

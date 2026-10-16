"""CLI for the DenseNet-3D + MoCo v2 local smoke and SSL run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from densenet_MoCo.src.checkpoint import (
    capture_rng_state,
    load_checkpoint,
    load_encoder_q_only,
    restore_rng_state,
    save_checkpoint,
    save_encoder_q_only,
    sha256_file,
    write_json,
)
from densenet_MoCo.src.data import build_ssl_dataloader
from densenet_MoCo.src.data import build_downstream_dataloaders
from densenet_MoCo.src.engine import (
    evaluate_downstream,
    run_ssl_step,
    train_downstream_epoch,
)
from densenet_MoCo.src.memory import PeakMemoryTracker
from densenet_MoCo.src.model import FrozenFeatureHead, MoCoV2
from densenet_MoCo.src.backbones import normalize_backbone
from densenet_MoCo.src.preflight import run_preflight
from baselines.common.early_stopping import should_early_stop


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("ssl", "downstream"), default="ssl")
    parser.add_argument(
        "--backbone",
        choices=("densenet121", "resnet18", "mobilenetv2", "efficientnet-b0", "efficientnet_b0"),
        default="densenet121",
        help="3D CNN encoder used by MoCo; densenet121 preserves the legacy default",
    )
    parser.add_argument("--depth", type=int, choices=(18,), default=18,
                        help="ResNet depth; the planned transfer baseline is ResNet18")
    parser.add_argument("--width_mult", type=float, default=1.0)
    parser.add_argument("--sample_size", type=int, default=224)
    parser.add_argument("--model_name", default="efficientnet-b0")
    parser.add_argument(
        "--train_csv", "--csv_path", dest="train_csv", required=True,
        help="separate train CSV or unified CSV containing a subset column",
    )
    parser.add_argument("--val_csv", default=None)
    parser.add_argument("--test_csv", default=None)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--data_pipeline", choices=("legacy_torchio", "ijepa_r1"),
                        default="legacy_torchio")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--ssl_checkpoint", default=None)
    parser.add_argument("--resume", action="store_true",
                        help="resume SSL from OUT_DIR/last.pt or --resume_checkpoint")
    parser.add_argument("--resume_checkpoint", default=None)
    parser.add_argument("--input_size", nargs=3, type=int, default=None)
    parser.add_argument("--train_bs", type=int, default=8)
    parser.add_argument("--eval_bs", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min_epochs_before_early_stop", type=int, default=25,
                        help="do not early-stop before this one-based epoch")
    parser.add_argument("--early_stop_metric", choices=("accuracy", "val_loss"), default="accuracy")
    parser.add_argument("--queue_size", type=int, default=4096)
    parser.add_argument("--projection_dim", type=int, default=128)
    parser.add_argument("--projector_hidden_dim", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--momentum", type=float, default=0.999)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true")
    return parser.parse_args()


def backbone_config(args: argparse.Namespace) -> tuple[str, dict]:
    """Map CLI knobs to the feature-encoder factory and record them in metadata."""

    backbone = normalize_backbone(args.backbone)
    if backbone == "densenet121":
        return backbone, {"num_classes": 5}
    if backbone == "resnet18":
        return backbone, {"depth": args.depth, "num_classes": 5}
    if backbone == "mobilenetv2":
        return backbone, {
            "width_mult": args.width_mult,
            "sample_size": args.sample_size,
            "num_classes": 5,
        }
    if backbone == "efficientnet-b0":
        return backbone, {"model_name": args.model_name, "num_classes": 5}
    raise AssertionError(f"unhandled backbone: {backbone}")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def hash_manifest(csv_path: Path, data_root: Path) -> str:
    digest = hashlib.sha256()
    for line in csv_path.read_bytes().splitlines():
        digest.update(line + b"\n")
    for relative_path in sorted(
        line.split(",")[-1].strip().strip('"')
        for line in csv_path.read_text(encoding="utf-8").splitlines()[1:]
        if line.strip()
    ):
        path = data_root / relative_path
        digest.update(relative_path.encode("utf-8"))
        if path.is_file():
            digest.update(str(path.stat().st_size).encode("ascii"))
    return digest.hexdigest()


def source_hash(package_root: Path) -> str:
    digest = hashlib.sha256()
    source_roots = [package_root]
    baselines_root = package_root.parent
    for sibling in ("densenet", "resnet18", "mobilenetv2", "efficientnet"):
        source_roots.append(baselines_root / sibling / "src")
    for root in source_roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            digest.update(str(path.relative_to(baselines_root)).encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


def environment_info(device: torch.device) -> dict:
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        info.update(
            {
                "gpu_name": torch.cuda.get_device_name(device),
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                "device_index": device.index,
            }
        )
    return info


def _config_dict(args: argparse.Namespace, device: torch.device, amp_enabled: bool) -> dict:
    config = vars(args).copy()
    config["input_size"] = list(args.input_size) if args.input_size else None
    config["amp_effective"] = amp_enabled
    config["device"] = str(device)
    return config


def _build_autocast_context(device: torch.device, amp_enabled: bool):
    return lambda: (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if amp_enabled
        else None
    )


def _memory_dict(tracker: PeakMemoryTracker | None) -> dict:
    if tracker is None:
        return {
            "allocated_bytes": 0,
            "reserved_bytes": 0,
            "allocated_gb": 0.0,
            "reserved_gb": 0.0,
        }
    return tracker.stop().as_dict()


def run_ssl(args: argparse.Namespace, device: torch.device, preflight: dict) -> None:
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.train_csv)
    data_root = Path(args.data_root)
    package_root = Path(__file__).resolve().parent
    loader = build_ssl_dataloader(
        train_csv=csv_path,
        data_root=data_root,
        batch_size=args.train_bs,
        num_workers=args.num_workers,
        seed=args.seed,
        target_shape=tuple(args.input_size) if args.input_size else None,
        pin_memory=device.type == "cuda",
        data_pipeline=args.data_pipeline,
    )
    backbone, encoder_kwargs = backbone_config(args)
    model = MoCoV2(
        backbone=backbone,
        encoder_kwargs=encoder_kwargs,
        projection_dim=args.projection_dim,
        projector_hidden_dim=args.projector_hidden_dim,
        queue_size=args.queue_size,
        temperature=args.temperature,
        momentum=args.momentum,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.query_parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    start_epoch = 0
    step_count = 0
    resume_path = Path(args.resume_checkpoint) if args.resume_checkpoint else output_dir / "last.pt"
    if args.resume:
        if not resume_path.is_file():
            raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")
        payload = load_checkpoint(
            resume_path, model, optimizer=optimizer, map_location=device
        )
        start_epoch = int(payload["epoch"]) + 1
        step_count = int(payload.get("global_step", 0))
        restore_rng_state(payload.get("rng_state"), loader)
        if start_epoch >= args.epochs:
            raise ValueError(
                f"resume checkpoint is already at epoch {start_epoch}; "
                f"requested horizon is {args.epochs}"
            )
    amp_enabled = bool(args.amp and device.type == "cuda")
    if amp_enabled and not torch.cuda.is_bf16_supported():
        print("WARNING: BF16 is unsupported; using FP32 for this run.", flush=True)
        amp_enabled = False
    autocast_context = _build_autocast_context(device, amp_enabled)
    memory_tracker = PeakMemoryTracker(device) if device.type == "cuda" else None
    if memory_tracker is not None:
        memory_tracker.start()
    log_path = output_dir / "training_log.txt"
    last_path = output_dir / "last.pt"
    final_path = output_dir / "final.pt"
    losses = []
    started = time.perf_counter()
    log_mode = "a" if args.resume and start_epoch > 0 else "w"
    with log_path.open(log_mode, encoding="utf-8") as log:
        for epoch in range(start_epoch, args.epochs):
            for view_q, view_k in loader:
                step_count += 1
                result = run_ssl_step(
                    model, optimizer, view_q, view_k, device, autocast_context
                )
                losses.append(result.loss)
                line = json.dumps({
                    "epoch": epoch,
                    "step": step_count,
                    "loss": result.loss,
                    "query_shape": result.query_shape,
                    "key_shape": result.key_shape,
                    "logits_shape": result.logits_shape,
                    "queue_ptr": model.queue_pointer,
                })
                print(line, flush=True)
                log.write(line + "\n")
                log.flush()
                if args.max_steps is not None and step_count >= args.max_steps:
                    break
            save_checkpoint(
                last_path, model, optimizer, epoch, step_count, config={
                    **_config_dict(args, device, amp_enabled),
                    "data_contract": "two independent views from one MRI",
                }, rng_state=capture_rng_state(loader)
            )
            if args.max_steps is not None and step_count >= args.max_steps:
                break

    memory = _memory_dict(memory_tracker)
    config = _config_dict(args, device, amp_enabled)
    config["data_contract"] = "two independent views from one MRI"
    save_checkpoint(
        last_path, model, optimizer, epoch, step_count, config,
        rng_state=capture_rng_state(loader)
    )
    save_checkpoint(
        final_path, model, optimizer, epoch, step_count, config,
        rng_state=capture_rng_state(loader)
    )
    encoder_path = output_dir / "encoder_q_only.pt"
    save_encoder_q_only(encoder_path, model, final_path)
    meta = {
        "model_name": f"{backbone}_moco",
        "method": "moco_v2",
        "model_kwargs": {"backbone": backbone, **encoder_kwargs},
        "moco_config": model.model_config(),
        "config": config,
        "seed": args.seed,
        "trainable_parameters": sum(p.numel() for p in model.query_parameters()),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "parameter_count_scope": "trainable=query encoder+projector; total=query+EMA key branches; buffers excluded",
        "environment": environment_info(device),
        "preflight": preflight,
        "data": {
            "train_csv": str(csv_path),
            "csv_sha256": sha256_file(csv_path),
            "dataset_manifest_sha256": hash_manifest(csv_path, data_root),
            "train_count": len(loader.dataset),
            "data_root": str(data_root),
        },
        "source": {
            "source_sha256": source_hash(package_root),
            "package_root": str(package_root),
            "included_backbone_sources": ["densenet", "resnet18", "mobilenetv2", "efficientnet"],
        },
        "peak_vram": memory,
        "runtime": {
            "steps": step_count,
            "mean_loss": float(np.mean(losses)) if losses else None,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "selected_checkpoint": {
            "name": "final.pt", "path": str(final_path),
            "sha256": sha256_file(final_path), "epoch": epoch,
        },
    }
    write_json(output_dir / "preflight.json", preflight)
    write_json(output_dir / "meta.json", meta)
    write_json(output_dir / "checkpoint_manifest.json", {
        "final.pt": sha256_file(final_path),
        "last.pt": sha256_file(last_path),
        "encoder_q_only.pt": sha256_file(encoder_path),
    })
    print(json.dumps(meta["peak_vram"], indent=2), flush=True)
    print(f"SSL_DONE output={output_dir} steps={step_count}", flush=True)


def run_downstream(args: argparse.Namespace, device: torch.device, preflight: dict) -> None:
    if not args.ssl_checkpoint:
        raise ValueError("--ssl_checkpoint is required for --stage downstream")
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target_shape = tuple(args.input_size) if args.input_size else None
    train_loader, val_loader, test_loader = build_downstream_dataloaders(
        manifest_csv=args.train_csv,
        val_csv=args.val_csv,
        test_csv=args.test_csv,
        data_root=args.data_root,
        train_batch_size=args.train_bs,
        eval_batch_size=args.eval_bs,
        num_workers=args.num_workers,
        seed=args.seed,
        target_shape=target_shape,
        pin_memory=device.type == "cuda",
    )
    backbone, encoder_kwargs = backbone_config(args)
    model = FrozenFeatureHead(
        backbone=backbone,
        num_classes=5,
        encoder_kwargs=encoder_kwargs,
    ).to(device)
    load_encoder_q_only(args.ssl_checkpoint, model, map_location=device)
    model.freeze_encoder()
    optimizer = torch.optim.AdamW(
        model.trainable_parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    amp_enabled = bool(args.amp and device.type == "cuda")
    if amp_enabled and not torch.cuda.is_bf16_supported():
        print("WARNING: BF16 is unsupported; using FP32 for this run.", flush=True)
        amp_enabled = False
    autocast_context = _build_autocast_context(device, amp_enabled)
    memory_tracker = PeakMemoryTracker(device) if device.type == "cuda" else None
    if memory_tracker is not None:
        memory_tracker.start()
    best_score = float("-inf")
    best_epoch = -1
    best_path = output_dir / "best.pt"
    log_path = output_dir / "training_log.txt"
    history = []
    with log_path.open("w", encoding="utf-8") as log:
        for epoch in range(args.epochs):
            train_metrics = train_downstream_epoch(
                model, train_loader, optimizer, device, autocast_context
            )
            val_metrics = evaluate_downstream(model, val_loader, device, autocast_context)
            score = val_metrics.accuracy if args.early_stop_metric == "accuracy" else -val_metrics.loss
            record = {
                "epoch": epoch,
                "train_loss": train_metrics.loss,
                "train_accuracy": train_metrics.accuracy,
                "val_loss": val_metrics.loss,
                "val_accuracy": val_metrics.accuracy,
            }
            history.append(record)
            line = json.dumps(record)
            print(line, flush=True)
            log.write(line + "\n")
            if score > best_score:
                best_score = score
                best_epoch = epoch
                torch.save({
                    "stage": "downstream",
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "ssl_checkpoint": str(args.ssl_checkpoint),
                    "val_metrics": record,
                }, best_path)
            stale_epochs = epoch - best_epoch
            if should_early_stop(
                current_epoch=epoch + 1,
                stale_epochs=stale_epochs,
                patience=args.patience,
                min_epochs_before_early_stop=args.min_epochs_before_early_stop,
            ):
                break

    if best_path.is_file():
        best_payload = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best_payload["model"])
    test_metrics = evaluate_downstream(model, test_loader, device, autocast_context)
    final_path = output_dir / "final.pt"
    torch.save({
        "stage": "downstream",
        "epoch": best_epoch,
        "model": model.state_dict(),
        "ssl_checkpoint": str(args.ssl_checkpoint),
        "test_metrics": test_metrics.__dict__,
    }, final_path)
    memory = _memory_dict(memory_tracker)
    config = _config_dict(args, device, amp_enabled)
    config["data_contract"] = (
        f"frozen {backbone} encoder_q plus trainable "
        f"Linear({model.encoder.feature_dim},5) head"
    )
    meta = {
        "model_name": f"{backbone}_moco_downstream",
        "method": "moco_v2_frozen_head",
        "model_kwargs": {"backbone": backbone, **encoder_kwargs},
        "config": config,
        "seed": args.seed,
        "environment": environment_info(device),
        "preflight": preflight,
        "frozen_encoder": True,
        "trainable_parameters": sum(p.numel() for p in model.trainable_parameters()),
        "ssl_checkpoint": {
            "path": str(args.ssl_checkpoint),
            "sha256": sha256_file(args.ssl_checkpoint),
        },
        "peak_vram": memory,
        "history": history,
        "selected_checkpoint": {
            "name": "best.pt", "path": str(best_path),
            "sha256": sha256_file(best_path), "epoch": best_epoch,
        },
        "test_metrics": test_metrics.__dict__,
    }
    write_json(output_dir / "preflight.json", preflight)
    write_json(output_dir / "meta.json", meta)
    write_json(output_dir / "checkpoint_manifest.json", {
        "best.pt": sha256_file(best_path), "final.pt": sha256_file(final_path)
    })
    print(json.dumps(test_metrics.__dict__, indent=2), flush=True)
    print(f"DOWNSTREAM_DONE output={output_dir} best_epoch={best_epoch}", flush=True)


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.train_bs <= 0 or args.eval_bs <= 0:
        raise ValueError("epochs, train_bs and eval_bs must be positive")
    if args.max_steps is not None and args.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if args.stage == "downstream" and args.max_steps is not None:
        raise ValueError("--max_steps is only supported for the SSL stage")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    seed_everything(args.seed)
    preflight = run_preflight(
        manifest_csv=args.train_csv,
        data_root=args.data_root,
        stage=args.stage,
        val_csv=args.val_csv,
        test_csv=args.test_csv,
        ssl_checkpoint=args.ssl_checkpoint,
        data_pipeline=args.data_pipeline,
        require_cuda=device.type == "cuda",
    )
    print(json.dumps(preflight, indent=2), flush=True)
    if args.stage == "ssl":
        run_ssl(args, device, preflight)
    else:
        run_downstream(args, device, preflight)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Backfill checkpoint-consistent macro OvR AUC for completed hungph runs.

The live table selects whichever of best_acc.pt and best_kappa.pt has higher
test accuracy.  This script evaluates exactly that checkpoint, writes AUC into
the matching nested result, and stores probabilities so AUC never needs a
second GPU pass for that run.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import importlib
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score


ROOT = Path("/network-volume/hungph-data/evk")
CODE = ROOT / "code"
RUN_ROOT = ROOT / "output/server_compare/hungph/protocol_bs8_amp_nw8_seed42"
CSV = "/network-volume/hungph-data/data/unified_xray_mri_label.csv"
DATA = "/network-volume/hungph-data/data/SAG_3D_DESS_v2_full/MRI_Numpy/"

sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "baselines"))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_name(f".{path.name}.auc.tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str))
    tmp.replace(path)


def selected_checkpoint(metrics: dict) -> tuple[str, str, dict] | None:
    candidates = []
    for tag, filename in (("test_best_acc", "best_acc.pt"),
                          ("test_best_kappa", "best_kappa.pt")):
        result = metrics.get(tag)
        if isinstance(result, dict) and isinstance(result.get("accuracy"), (int, float)):
            candidates.append((tag, filename, result))
    if not candidates:
        return None
    # Stable tie break: best_acc is listed first.
    return max(candidates, key=lambda x: x[2]["accuracy"])


def macro_auc(labels: np.ndarray, probs: np.ndarray) -> float:
    return float(roc_auc_score(
        labels, probs, labels=np.arange(probs.shape[1]),
        multi_class="ovr", average="macro",
    ))


def amp_context(enabled: bool, device: torch.device):
    return (torch.autocast("cuda", dtype=torch.bfloat16)
            if enabled and device.type == "cuda" else nullcontext())


@torch.no_grad()
def infer_softmax(model, loader, device, amp: bool):
    labels, probs = [], []
    model.eval()
    for x, y in loader:
        with amp_context(amp, device):
            logits = model(x.to(device))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        labels.append(y.numpy())
    probs = np.vstack(probs)
    labels = np.concatenate(labels)
    return labels, probs


def backfill_baseline(run_dir: Path, metrics_path: Path, meta: dict,
                      tag: str, ckpt_name: str, expected_acc: float,
                      device: torch.device) -> tuple[float, np.ndarray, np.ndarray]:
    from common.checkpoint import load_checkpoint
    from common.config import Config
    from common.data import build_dataloaders

    cfg_data = dict(meta.get("config", {}))
    cfg_data["model_kwargs"] = meta.get("model_kwargs", {})
    allowed = {f.name for f in dataclasses.fields(Config)}
    cfg = Config(**{k: v for k, v in cfg_data.items() if k in allowed})
    # Evaluation does not need worker concurrency and must not compete for the
    # server's measured eight-CPU quota.
    cfg.num_workers = 0
    package = meta["model_name"]
    build_model = importlib.import_module(f"{package}.src.model").build_model
    _, _, test_loader = build_dataloaders(cfg)
    model = build_model(cfg).to(device)
    # Older baseline checkpoints predate the non-parameter semantic buffers
    # added for DA-VPT.  They do not affect ordinary inference (and are not
    # trainable weights), so strict loading would incorrectly reject otherwise
    # compatible checkpoints during this read-only AUC backfill.
    load_checkpoint(model, str(run_dir / ckpt_name), device, strict=False, verbose=False)
    labels, probs = infer_softmax(model, test_loader, device, bool(cfg.amp))
    observed = accuracy_score(labels, probs.argmax(1))
    if abs(observed - expected_acc) > 1e-6:
        raise RuntimeError(
            f"{run_dir}: rebuilt {tag} accuracy {observed:.8f} != artifact {expected_acc:.8f}"
        )
    return macro_auc(labels, probs), labels, probs


def backfill_eviko(run_dir: Path, meta: dict, tag: str, ckpt_name: str,
                   expected_acc: float, device: torch.device):
    import pandas as pd
    from eviko_conv.data import build_loaders
    from eviko_conv.heads import corn_class_probs_from_logits
    from eviko_conv.run_config import RunConfig
    from eviko_conv.viz import _rebuild

    cfg = RunConfig(
        backbone=meta["backbone"], head_type=meta["head_type"],
        loss_type=meta["loss_type"], pool=meta["pool"],
        num_classes=meta["num_classes"], out_dir=str(run_dir),
        csv_path=CSV, data_root=DATA,
    )
    cfg.pretrained_path = meta.get("pretrained_path")
    cfg.use_adapter = meta.get("use_adapter", True)
    cfg.num_workers = 0
    cfg.eval_bs = 4
    cfg.validate()
    model, _ = _rebuild(meta, cfg)
    ckpt = torch.load(run_dir / ckpt_name, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model = model.to(device).eval()
    df = pd.read_csv(cfg.csv_path)
    _, _, test_loader, _ = build_loaders(df, cfg)
    labels, probs = [], []
    with torch.no_grad():
        for x, y in test_loader:
            with amp_context(bool(meta.get("amp", False)), device):
                logits = model(x.to(device))
            class_probs = (corn_class_probs_from_logits(logits.float())
                           if cfg.head_type == "corn"
                           else torch.softmax(logits.float(), dim=1))
            labels.append(y.numpy())
            probs.append(class_probs.cpu().numpy())
    labels, probs = np.concatenate(labels), np.vstack(probs)
    observed = accuracy_score(labels, probs.argmax(1))
    if abs(observed - expected_acc) > 1e-6:
        raise RuntimeError(
            f"{run_dir}: rebuilt {tag} accuracy {observed:.8f} != artifact {expected_acc:.8f}"
        )
    return macro_auc(labels, probs), labels, probs


def completed_runs(root: Path):
    for meta_path in sorted(root.rglob("meta.json")):
        run_dir = meta_path.parent
        baseline_metrics = run_dir / "test_evaluation/test_metrics.json"
        eviko_metrics = run_dir / "test_metrics.json"
        if baseline_metrics.is_file():
            yield run_dir, baseline_metrics, "baseline"
        elif eviko_metrics.is_file():
            yield run_dir, eviko_metrics, "eviko"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=RUN_ROOT)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    jobs = []
    for run_dir, metrics_path, kind in completed_runs(args.root):
        metrics = read_json(metrics_path)
        selected = selected_checkpoint(metrics)
        if selected is None:
            continue
        tag, ckpt_name, result = selected
        if not args.force and isinstance(result.get("auc_macro"), (int, float)):
            continue
        # Legacy baseline full evaluation corresponds to best_acc.pt. Reuse it
        # only when best_acc is the selected checkpoint.
        if (kind == "baseline" and tag == "test_best_acc" and not args.force
                and isinstance(metrics.get("auc_macro"), (int, float))):
            if args.dry_run:
                print(f"[WOULD COPY] {run_dir.name}: legacy best_acc AUC={metrics['auc_macro']:.6f}")
            else:
                result["auc_macro"] = float(metrics["auc_macro"])
                atomic_json(metrics_path, metrics)
                print(f"[COPY] {run_dir.name}: AUC={result['auc_macro']:.6f} (legacy best_acc)")
            continue
        jobs.append((run_dir, metrics_path, kind, tag, ckpt_name, float(result["accuracy"])))

    print(f"[AUC] {len(jobs)} checkpoint evaluations required")
    if args.dry_run:
        for run_dir, _, kind, tag, ckpt, _ in jobs:
            print(f"  {kind:8s} {tag:16s} {ckpt:14s} {run_dir}")
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    failures = []
    for i, (run_dir, metrics_path, kind, tag, ckpt_name, expected_acc) in enumerate(jobs, 1):
        print(f"[AUC {i}/{len(jobs)}] {kind} {run_dir.name} / {ckpt_name}", flush=True)
        try:
            meta = read_json(run_dir / "meta.json")
            if kind == "baseline":
                auc, labels, probs = backfill_baseline(
                    run_dir, metrics_path, meta, tag, ckpt_name, expected_acc, device)
            else:
                auc, labels, probs = backfill_eviko(
                    run_dir, meta, tag, ckpt_name, expected_acc, device)
            metrics = read_json(metrics_path)
            metrics[tag]["auc_macro"] = auc
            atomic_json(metrics_path, metrics)
            np.savez_compressed(
                run_dir / "selected_test_predictions.npz",
                labels=labels, probs=probs, checkpoint=ckpt_name,
            )
            print(f"  -> macro OvR AUC={auc:.6f}", flush=True)
        except Exception as exc:
            failures.append((str(run_dir), repr(exc)))
            print(f"  !! {exc}", flush=True)
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    import update_hungph_results
    update_hungph_results.main()
    if failures:
        print("[AUC] failures:")
        for path, error in failures:
            print(f"  {path}: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

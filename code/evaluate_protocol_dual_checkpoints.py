#!/usr/bin/env python3
"""Full test evaluation for every surviving best_acc/best_kappa pair.

Each checkpoint gets an isolated artifact directory under ``test_evaluation``:

  best_acc/{test_metrics.json,confusion.png,per_class.csv,predictions.npz}
  best_kappa/{test_metrics.json,confusion.png,per_class.csv,predictions.npz}

The legacy aggregate ``test_evaluation/test_metrics.json`` is read only.
Directories explicitly parked under ``deleted_runs_*`` are never discovered.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import importlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


ROOT = Path("/network-volume/hungph-data/evk")
CODE = ROOT / "code"
DEFAULT_ROOT = ROOT / "output/server_compare/hungph/protocol_bs8_amp_nw8_seed42"
PROGRESS = DEFAULT_ROOT / "dual_checkpoint_evaluation_progress.json"

sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "baselines"))

from focal_loss.focal_loss import FocalLoss  # noqa: E402
from common.config import Config  # noqa: E402
from common.data import build_dataloaders, seed_everything  # noqa: E402
from common.engine import evaluate_model  # noqa: E402
from common.ordinal import CoralLoss, CornLoss  # noqa: E402
from common.runner import (  # noqa: E402
    FocalOrdinalLoss,
    OrdinalCELoss,
    _initialize_semantic_mapping,
)
from common.viz import plot_confusion_matrix_detailed  # noqa: E402


CHECKPOINTS = (
    ("best_acc", "best_acc.pt", "test_best_acc"),
    ("best_kappa", "best_kappa.pt", "test_best_kappa"),
)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(json_safe(value), indent=2, sort_keys=True))
    os.replace(tmp, path)


def active_training_under(root: Path) -> list[str]:
    hits: list[str] = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        except OSError:
            continue
        if "densetransformer_3dino.train" in cmd and str(root) in cmd:
            hits.append(f"{proc.name}: {cmd.strip()}")
    return hits


def excluded(run_dir: Path, root: Path) -> bool:
    relative = run_dir.relative_to(root)
    return any(part.startswith("deleted_runs_") for part in relative.parts)


def discover(root: Path) -> list[Path]:
    result: list[Path] = []
    for best_acc in root.rglob("best_acc.pt"):
        run_dir = best_acc.parent
        if excluded(run_dir, root):
            continue
        if (run_dir / "best_kappa.pt").is_file() and (run_dir / "meta.json").is_file():
            result.append(run_dir)
    return sorted(set(result))


def artifact_complete(run_dir: Path, tag: str) -> bool:
    artifact_dir = run_dir / "test_evaluation" / tag
    return all((artifact_dir / name).is_file() for name in (
        "test_metrics.json",
        "confusion.png",
        "per_class.csv",
        "predictions.npz",
        "checkpoint_manifest.json",
    ))


def config_from_meta(meta: dict[str, Any], run_dir: Path, workers: int) -> Config:
    cfg_data = dict(meta.get("config", {}))
    cfg_data["model_kwargs"] = meta.get("model_kwargs", {})
    allowed = {field.name for field in dataclasses.fields(Config)}
    cfg = Config(**{key: value for key, value in cfg_data.items() if key in allowed})
    cfg.out_dir = str(run_dir)
    cfg.num_workers = workers
    return cfg


def build_criterion(cfg: Config) -> nn.Module:
    loss_type = getattr(cfg, "loss_type", "focal")
    if loss_type == "ordinal_ce":
        return OrdinalCELoss()
    if loss_type == "ce":
        criterion = nn.CrossEntropyLoss()
        criterion.expects_logits = True
        return criterion
    if loss_type == "focal_ordinal":
        return FocalOrdinalLoss(
            gamma=cfg.focal_gamma,
            ordinal_weight=getattr(cfg, "ordinal_weight", 0.1),
        )
    if loss_type == "coral":
        return CoralLoss(cfg.num_classes)
    if loss_type == "corn":
        return CornLoss(cfg.num_classes)
    return FocalLoss(gamma=cfg.focal_gamma)


def configure_semantic_cache(run_dir: Path, meta: dict[str, Any]) -> None:
    provenance = read_json(run_dir / "launcher_provenance.json")
    for env_name, key in (
        ("SOURCE_SHA256", "source_sha256"),
        ("CSV_SHA256", "csv_sha256"),
        ("DINO_SHA256", "pretrained_sha256"),
    ):
        value = provenance.get(key)
        if value:
            os.environ[env_name] = str(value)
    os.environ["DAVPT_SEMANTIC_CACHE_DIR"] = str(
        DEFAULT_ROOT / "davpt_3dino_w24" / "semantic_cache"
    )


def write_per_class_csv(path: Path, results: dict[str, Any], classes: int) -> None:
    import csv

    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("class", "accuracy", "precision", "recall", "f1", "support", "auc"),
        )
        writer.writeheader()
        for index in range(classes):
            key = f"KL_{index}"
            per_class = results.get("per_class_metrics", {}).get(key, {})
            writer.writerow({
                "class": f"KL {index}",
                "accuracy": results.get("per_class_accuracy", {}).get(key),
                "precision": per_class.get("precision"),
                "recall": per_class.get("recall"),
                "f1": per_class.get("f1"),
                "support": per_class.get("support"),
                "auc": results.get("auc_per_class", {}).get(key),
            })
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def legacy_source_hash(meta: dict[str, Any]) -> str:
    package = str(meta.get("model_name", ""))
    candidates = [
        CODE / "baselines" / package / "src" / "model.py",
        CODE / "baselines" / package / "model.py",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return sha256_file(candidate)
    return "unavailable_legacy"


def load_checkpoint_checked(model: nn.Module, checkpoint_path: Path) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["model_state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    absent_trainable = sorted(trainable - set(state))
    if absent_trainable:
        raise RuntimeError(f"missing trainable checkpoint keys: {absent_trainable[:12]}")
    if unexpected:
        raise RuntimeError(f"unexpected checkpoint keys: {unexpected[:12]}")
    if not checkpoint.get("partial_model_state", False):
        allowed_suffixes = (
            "prompt_class_mask",
            "semantic_centers",
            "semantic_centers_valid",
        )
        disallowed = [name for name in missing if not name.endswith(allowed_suffixes)]
        if disallowed:
            raise RuntimeError(f"disallowed missing checkpoint keys: {disallowed[:12]}")
    return checkpoint


def validate_results(
    run_dir: Path,
    tag_key: str,
    results: dict[str, Any],
    predictions: dict[str, np.ndarray],
) -> dict[str, Any]:
    labels = np.asarray(predictions["labels"])
    predicted = np.asarray(predictions["predictions"])
    probs = np.asarray(predictions["probs"])
    matrix = np.asarray(results["confusion_matrix"])
    expected_support = np.asarray([636, 296, 440, 214, 50])
    if len(labels) != 1636 or int(matrix.sum()) != 1636:
        raise RuntimeError(f"test cardinality mismatch labels={len(labels)} confusion={matrix.sum()}")
    if not np.array_equal(matrix.sum(axis=1), expected_support):
        raise RuntimeError(f"confusion support mismatch: {matrix.sum(axis=1).tolist()}")
    if not np.array_equal(probs.argmax(axis=1), predicted):
        raise RuntimeError("argmax(probabilities) differs from stored predictions")

    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import label_binarize

    binary = label_binarize(labels, classes=np.arange(5))
    auc = float(np.mean([
        roc_auc_score(binary[:, index], probs[:, index]) for index in range(5)
    ]))
    if abs(auc - float(results["auc_macro"])) > 1e-12:
        raise RuntimeError(f"macro AUC mismatch recomputed={auc} result={results['auc_macro']}")

    legacy = read_json(run_dir / "test_evaluation" / "test_metrics.json").get(tag_key)
    comparisons: dict[str, Any] = {}
    if isinstance(legacy, dict):
        for metric in ("accuracy", "kappa"):
            if isinstance(legacy.get(metric), (int, float)):
                delta = abs(float(legacy[metric]) - float(results[metric]))
                comparisons[metric] = {
                    "legacy": float(legacy[metric]),
                    "observed": float(results[metric]),
                    "absolute_delta": delta,
                }
                if delta > 1e-6:
                    raise RuntimeError(
                        f"legacy {tag_key} {metric} mismatch delta={delta:.9g}"
                    )
    return comparisons


def write_artifacts(
    run_dir: Path,
    tag: str,
    checkpoint_name: str,
    results: dict[str, Any],
    predictions: dict[str, np.ndarray],
    sample_ids: np.ndarray,
    mri_paths: np.ndarray,
    elapsed: float,
    validation: dict[str, Any],
    source_sha256: str,
    command: str,
) -> None:
    artifact_dir = run_dir / "test_evaluation" / tag
    artifact_dir.mkdir(parents=True, exist_ok=True)
    safe_results = json_safe(results)
    atomic_json(artifact_dir / "test_metrics.json", safe_results)
    write_per_class_csv(artifact_dir / "per_class.csv", safe_results, 5)

    image_tmp = artifact_dir / f".confusion.{os.getpid()}.png"
    plot_confusion_matrix_detailed(
        np.asarray(results["confusion_matrix"]), str(image_tmp), num_classes=5
    )
    os.replace(image_tmp, artifact_dir / "confusion.png")

    prediction_tmp = artifact_dir / f".predictions.{os.getpid()}.npz"
    np.savez_compressed(
        prediction_tmp,
        predictions=predictions["predictions"],
        labels=predictions["labels"],
        probs=predictions["probs"],
        sample_ids=sample_ids,
        mri_paths=mri_paths,
        checkpoint=checkpoint_name,
    )
    os.replace(prediction_tmp, artifact_dir / "predictions.npz")

    checkpoint = run_dir / checkpoint_name
    atomic_json(artifact_dir / "checkpoint_manifest.json", {
        "checkpoint": checkpoint_name,
        "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint_size_bytes": checkpoint.stat().st_size,
        "checkpoint_mtime_ns": checkpoint.stat().st_mtime_ns,
        "source_sha256": source_sha256,
        "command": command,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "sample_count": int(len(predictions["labels"])),
        "observed_accuracy": float(results["accuracy"]),
        "observed_kappa": float(results["kappa"]),
        "legacy_validation": validation,
    })


def update_live_table() -> None:
    try:
        import update_hungph_results

        update_hungph_results.main()
    except Exception as exc:  # evaluation artifacts remain authoritative
        print(f"[WARN] live-table update failed: {exc}", flush=True)


def keep_failed_backfill(
    run_dir: Path,
    tag: str,
    results: dict[str, Any],
    predictions: dict[str, np.ndarray],
    error: Exception,
) -> None:
    failed_dir = run_dir / "test_evaluation" / "FAILED_BACKFILL" / tag
    failed_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(failed_dir / "test_metrics.json", results)
    atomic_json(failed_dir / "failure.json", {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "error": repr(error),
    })
    tmp = failed_dir / f".predictions.{os.getpid()}.npz"
    np.savez_compressed(tmp, **predictions)
    os.replace(tmp, failed_dir / "predictions.npz")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run", type=Path, help="evaluate exactly one run directory")
    parser.add_argument(
        "--checkpoint", choices=("best_acc", "best_kappa", "both"), default="both"
    )
    parser.add_argument("--allow-during-training", action="store_true")
    args = parser.parse_args()

    runs = [args.run.resolve()] if args.run else discover(args.root)
    selected_checkpoints = (
        CHECKPOINTS if args.checkpoint == "both"
        else tuple(item for item in CHECKPOINTS if item[0] == args.checkpoint)
    )
    print(f"[DUAL-EVAL] discovered {len(runs)} surviving checkpoint pairs", flush=True)
    for run_dir in runs:
        if not (run_dir / "meta.json").is_file():
            raise FileNotFoundError(f"missing meta.json: {run_dir}")
        missing = [tag for tag, _, _ in selected_checkpoints if args.force or not artifact_complete(run_dir, tag)]
        print(f"  {run_dir.relative_to(args.root)}: {','.join(missing) if missing else 'complete'}")
    if args.dry_run:
        return 0

    training = active_training_under(args.root)
    if training and not args.allow_during_training:
        raise RuntimeError("refusing dual evaluation while training is active:\n" + "\n".join(training))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the scheduled full protocol evaluation")

    device = torch.device("cuda")
    progress: dict[str, Any] = {
        "started_unix": time.time(),
        "root": str(args.root),
        "total_runs": len(runs),
        "runs": {},
    }
    atomic_json(PROGRESS, progress)
    failures: list[tuple[str, str]] = []

    for run_index, run_dir in enumerate(runs, 1):
        relative = str(run_dir.relative_to(args.root))
        pending = [item for item in selected_checkpoints if args.force or not artifact_complete(run_dir, item[0])]
        if not pending:
            progress["runs"][relative] = {"status": "complete_existing"}
            atomic_json(PROGRESS, progress)
            continue
        print(f"[RUN {run_index}/{len(runs)}] {relative}", flush=True)
        try:
            meta = read_json(run_dir / "meta.json")
            cfg = config_from_meta(meta, run_dir, args.workers)
            cfg.eval_bs = 4
            seed_everything(cfg.seed)
            configure_semantic_cache(run_dir, meta)
            train_loader, _, test_loader = build_dataloaders(cfg)
            test_frame = test_loader.dataset.df
            sample_ids = test_frame["id"].to_numpy()
            mri_paths = test_frame["mri_path"].astype(str).to_numpy()
            build_model = importlib.import_module(f"{meta['model_name']}.src.model").build_model
            model = build_model(cfg).to(device)
            _initialize_semantic_mapping(model, train_loader, device, bool(cfg.amp), cfg)
            del train_loader
            criterion = build_criterion(cfg)

            for tag, checkpoint_name, tag_key in pending:
                started = time.monotonic()
                print(f"  [{tag}] {checkpoint_name}", flush=True)
                load_checkpoint_checked(model, run_dir / checkpoint_name)
                model.to(device)
                results, predictions = evaluate_model(
                    model, test_loader, criterion, device, cfg.num_classes,
                    return_predictions=True, amp=bool(cfg.amp),
                )
                elapsed = time.monotonic() - started
                try:
                    validation = validate_results(run_dir, tag_key, results, predictions)
                except Exception as validation_error:
                    keep_failed_backfill(
                        run_dir, tag, results, predictions, validation_error
                    )
                    raise
                provenance = read_json(run_dir / "launcher_provenance.json")
                source_sha256 = str(provenance.get("source_sha256") or legacy_source_hash(meta))
                command = str(provenance.get("command", ""))
                if not command and (run_dir / "command.txt").is_file():
                    command = (run_dir / "command.txt").read_text(errors="replace").strip()
                if not command:
                    command = "rebuild-from-meta " + json.dumps(
                        {"model_name": meta.get("model_name"), "config": meta.get("config", {})},
                        sort_keys=True,
                    )
                write_artifacts(
                    run_dir, tag, checkpoint_name, results, predictions,
                    sample_ids, mri_paths, elapsed, validation, source_sha256, command,
                )
                progress["runs"].setdefault(relative, {})[tag] = {
                    "status": "complete",
                    "accuracy": float(results["accuracy"]),
                    "kappa": float(results["kappa"]),
                    "elapsed_seconds": elapsed,
                }
                atomic_json(PROGRESS, progress)
                update_live_table()
                print(
                    f"    acc={results['accuracy']:.6f} qwk={results['kappa']:.6f} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )
        except Exception as exc:
            failures.append((relative, repr(exc)))
            progress["runs"][relative] = {"status": "failed", "error": repr(exc)}
            atomic_json(PROGRESS, progress)
            print(f"  [FAILED] {exc}", flush=True)
        finally:
            gc.collect()
            torch.cuda.empty_cache()

    progress["finished_unix"] = time.time()
    progress["status"] = "failed" if failures else "complete"
    progress["failures"] = failures
    atomic_json(PROGRESS, progress)
    update_live_table()
    if failures:
        print("[DUAL-EVAL] failures:")
        for path, error in failures:
            print(f"  {path}: {error}")
        return 1
    print("[DUAL-EVAL] complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

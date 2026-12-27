"""Summarize validation-selected h030 EViKO test artifacts for the IJCAI paper.

Reads the saved seed-42--46 test metrics and confusion matrices; performs no
test inference. Writes a reproducible JSON summary and mean-count CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


DEFAULT_RUNS = Path(r"I:\EViKO_TEMP\checkpoints_usable\checkpoints") / (
    "15. 3DINO + DenseBus Weighted Sum h030+ DA-VPT"
)
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "output" / "interpretability" / "eviko_h030_paper"
SEEDS = tuple(range(42, 47))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mean_sd(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {"mean": float(array.mean()), "sample_sd": float(array.std(ddof=1))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    confusion_matrices = []
    metrics_rows = []
    checkpoint_info = []
    per_class = {f"KL{i}": {metric: [] for metric in ("precision", "recall", "f1", "auc")}
                 for i in range(5)}

    for seed in SEEDS:
        seed_dir = args.runs_root / f"seed{seed}"
        meta_path = seed_dir / "meta.json"
        checkpoint_path = seed_dir / "best.pt"
        metrics_path = seed_dir / "test_evaluation" / "test_metrics.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        kwargs = meta.get("model_kwargs", {})
        config = meta.get("config", {})
        expected = {
            "dense_mix": "weighted_sum",
            "dense_weight_init": "self_recency_softmax",
            "dense_history_init_mass": 0.3,
            "dense_history_decay": 0.8,
            "prompt_mode": "davpt",
            "use_prompt_ml": True,
        }
        for key, value in expected.items():
            if kwargs.get(key) != value:
                raise ValueError(f"seed {seed}: expected model_kwargs[{key!r}]={value!r}, got {kwargs.get(key)!r}")
        if int(config.get("seed", -1)) != seed or config.get("data_pipeline") != "ijepa_r1":
            raise ValueError(f"seed {seed}: run metadata does not match the expected R1 seed")
        if bool(meta.get("validation_selected_only", config.get("validation_selected_only", True))) is False:
            raise ValueError(f"seed {seed}: checkpoint provenance is not validation-selected-only")

        matrix = np.asarray(metrics["confusion_matrix"], dtype=np.float64)
        if matrix.shape != (5, 5):
            raise ValueError(f"seed {seed}: expected a 5x5 confusion matrix")
        confusion_matrices.append(matrix)
        metrics_rows.append({
            "seed": seed,
            "accuracy": float(metrics["accuracy"]),
            "qwk": float(metrics["kappa"]),
            "macro_auc": float(metrics["auc_macro"]),
            "macro_f1": float(metrics["f1_macro"]),
        })
        for i in range(5):
            row = metrics["per_class_metrics"][f"KL_{i}"]
            for metric in ("precision", "recall", "f1"):
                per_class[f"KL{i}"][metric].append(float(row[metric]))
            per_class[f"KL{i}"]["auc"].append(float(metrics["auc_per_class"][f"KL_{i}"]))
        checkpoint_info.append({
            "seed": seed,
            "checkpoint": str(checkpoint_path.resolve()),
            "checkpoint_sha256": sha256(checkpoint_path),
            "best_val_accuracy": float(meta["best_val_acc"]),
            "best_val_qwk": float(meta["best_val_kappa"]),
            "trainable_parameters": int(meta["trainable_params"]),
            "peak_vram_alloc_gb": float(meta["peak_vram"]["alloc_gb"]),
            "peak_vram_reserved_gb": float(meta["peak_vram"]["reserved_gb"]),
        })

    stacked = np.stack(confusion_matrices)
    supports = stacked.sum(axis=2)
    if not np.allclose(supports, supports[0]):
        raise ValueError("Test class supports differ between seeds")
    mean_matrix = stacked.mean(axis=0)

    matrix_path = args.output_dir / "test_confusion_mean_seed42_46.csv"
    with matrix_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_label/predicted_label", *(f"KL{i}" for i in range(5))])
        for i, row in enumerate(mean_matrix):
            writer.writerow([f"KL{i}", *(f"{value:.6f}" for value in row)])

    summary = {
        "model": "EViKO h030 (3DINO + DenseBus weighted sum + DA-VPT)",
        "seeds": list(SEEDS),
        "checkpoint_selection": "best.pt selected by validation Accuracy for each seed",
        "densebus": {
            "aggregation": "weighted_sum",
            "initialization": "self_recency_softmax",
            "initial_history_mass": 0.30,
            "initial_self_mass": 0.70,
            "history_decay": 0.80,
            "logits_trainable": True,
        },
        "test_inference_rerun": False,
        "metrics_mean_sample_sd": {
            key: mean_sd([row[key] for row in metrics_rows])
            for key in ("accuracy", "qwk", "macro_auc", "macro_f1")
        },
        "classwise_mean_sample_sd": {
            label: {metric: mean_sd(values) for metric, values in metrics.items()}
            for label, metrics in per_class.items()
        },
        "mean_confusion_matrix": mean_matrix.tolist(),
        "class_support": supports[0].astype(int).tolist(),
        "trainable_parameters_mean": float(np.mean([row["trainable_parameters"] for row in checkpoint_info])),
        "peak_vram_alloc_gb_mean": float(np.mean([row["peak_vram_alloc_gb"] for row in checkpoint_info])),
        "peak_vram_reserved_gb_mean": float(np.mean([row["peak_vram_reserved_gb"] for row in checkpoint_info])),
        "seed_metrics": metrics_rows,
        "checkpoints": checkpoint_info,
        "matrix_csv": str(matrix_path.resolve()),
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary["metrics_mean_sample_sd"], indent=2))
    print(f"Summary: {summary_path}")
    print(f"Mean confusion CSV: {matrix_path}")


if __name__ == "__main__":
    main()

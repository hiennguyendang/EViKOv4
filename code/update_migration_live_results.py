#!/usr/bin/env python3
"""Generate the live result table for the current 20GB migration queue.

Unlike the historical HUNGPH updater, this file reads the current server's
output layout and aggregates multiple seeds of the same model into one row.
It writes one Markdown table atomically. A CSV companion is written only when
EVK_LIVE_RESULTS_CSV is explicitly set.
"""

from __future__ import annotations

import csv
import json
import os
import re
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(os.environ.get("EVK_ROOT", "/network-volume/evk"))
RUN_ROOT = Path(
    os.environ.get(
        "EVK_MIGRATION_OUTPUT_ROOT",
        os.environ.get("EVK_OUTPUT_ROOT", str(ROOT / "output/migration_20gb_20260917")),
    )
)
# The current queue writes new model runs under a separate re-audit root, while
# the already-completed CNN baselines remain in the original migration root.
# Keeping the two roots explicit lets one live table aggregate both without
# copying or moving any training artifacts.
BASELINE_ROOT = Path(
    os.environ.get(
        "EVK_MIGRATION_BASELINE_ROOT",
        str(ROOT / "output/migration_20gb_20260917"),
    )
)
OUT_MD = Path(
    os.environ.get(
        "EVK_LIVE_RESULTS_MD", str(ROOT / "docs/now/HUNGPH_LIVE_RESULTS_20GB.md")
    )
)
_out_csv = os.environ.get("EVK_LIVE_RESULTS_CSV", "")
OUT_CSV = Path(_out_csv) if _out_csv else None


@dataclass(frozen=True)
class GroupSpec:
    method: str
    label: str
    prefix: str
    seeds: tuple[int, ...]
    highlight: bool = False
    subdir: str = "baselines"


# Keep one row per model family; seed repetitions are shown in the Seeds column
# and averaged only over completed, distinct seed runs.
GROUPS = (
    GroupSpec("Full Fine-tuning", "ResNet18 (2015)", "resnet18", (42,), True),
    GroupSpec(
        "Full Fine-tuning", "DenseNet121 (2017)", "densenet121", (42, 43, 44, 45, 46), True
    ),
    GroupSpec("Ours", "I-JEPA linear probe", "ijepa_linear", (42,), False, "ours"),
    GroupSpec(
        "Ours", "I-JEPA + DenseBus Concat", "ijepa_densebus_concat", (42, 43, 44), False, "ours"
    ),
    GroupSpec(
        "Ours", "I-JEPA + DenseBus Weighted Sum", "ijepa_densebus_weighted_sum", (42, 43, 44), True, "ours"
    ),
    GroupSpec(
        "Ours", "I-JEPA + DenseBus Concat + DA-VPT B2_c050",
        "ijepa_densebus_concat_davpt_b2_c050", (42,), False, "ours"
    ),
    GroupSpec(
        "Ours", "I-JEPA no-adapter + DA-VPT B2_c050",
        "ijepa_no_adapter_davpt_b2_c050", (42,), False, "ours"
    ),
    GroupSpec(
        "Ours", "3DINO + DenseBus Weighted Sum", "3dino_densebus_weighted_sum",
        (42, 43, 44, 45, 46), True, "ours"
    ),
    GroupSpec(
        "Ours", "3DINO + DenseBus Weighted Sum R1", "3dino_densebus_weighted_sum_r1",
        (42, 43, 44), False, "ours"
    ),
    GroupSpec(
        "Ours", "3DINO + DenseBus Concat", "3dino_densebus_concat", (42,), False, "ours"
    ),
    GroupSpec(
        "Ours", "3DINO winner + DA-VPT B2_c050", "3dino_densebus_winner_davpt_b2_c050",
        (42,), True, "ours"
    ),
    GroupSpec(
        "Ours", "3DINO + DenseBus Weighted Sum + DA-VPT B2_c050",
        "3dino_densebus_weighted_sum_davpt_b2_c050", (43, 44), True, "ours"
    ),
    GroupSpec(
        "Ours", "3DINO + DenseBus Weighted Sum + DA-VPT E1_ml_last3_c050",
        "3dino_densebus_weighted_sum_e1_ml_last3_c050", (42,), False, "ours"
    ),
    GroupSpec("PEFT", "ConvPass (2022)", "convpass", (42,)),
    GroupSpec("PEFT", "ViT-LoRA (2023)", "lora", (42,)),
    GroupSpec("Ours", "Old / EViKO-v3", "old_eviko_v3", (42,), True, "ours"),
    GroupSpec(
        "Ours", "New / DenseTransformer", "new_densetransformer", (42, 43, 44), True, "ours"
    ),
    GroupSpec("Ours", "3DINO linear probe", "3dino_linear", (42,), False, "ours"),
)

_live_scope = os.environ.get("EVK_LIVE_SCOPE", "").lower()
if _live_scope == "ijepa":
    GROUPS = tuple(spec for spec in GROUPS if spec.prefix.startswith("ijepa_"))
elif _live_scope == "ours":
    GROUPS = tuple(
        spec for spec in GROUPS
        if spec.prefix.startswith("ijepa_") or spec.prefix.startswith("3dino_")
    )
elif _live_scope == "canonical":
    # The one canonical migration table contains the completed CNN baselines
    # plus the current I-JEPA/3DINO queue. Historical and unrelated pending
    # rows are intentionally not mixed into this table.
    GROUPS = tuple(
        spec for spec in GROUPS
        if spec.prefix in {"resnet18", "densenet121"}
        or spec.prefix.startswith("ijepa_")
        or spec.prefix == "3dino_densebus_concat"
        or spec.prefix.startswith("3dino_densebus_winner_davpt_b2_c050")
        or spec.prefix.startswith("3dino_densebus_weighted_sum")
    )

CHECKPOINTS = (
    ("best_acc", "best_acc.pt", "test_best_acc", "Best validation Accuracy"),
    ("best_kappa", "best_kappa.pt", "test_best_kappa", "Best validation Kappa"),
)


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def read_logs(run_dir: Path) -> str:
    chunks = []
    for name in ("training_log.txt", "training.stdout.log"):
        path = run_dir / name
        try:
            chunks.append(path.read_text(errors="replace"))
        except OSError:
            pass
    return "\n".join(chunks)


def active_commands() -> str:
    commands = []
    try:
        entries = list(Path("/proc").iterdir())
    except OSError:
        return ""
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if raw:
            commands.append(raw.replace(b"\0", b" ").decode(errors="replace"))
    return "\n".join(commands)


def run_dir(spec: GroupSpec, seed: int) -> Path:
    root = BASELINE_ROOT if spec.subdir == "baselines" else RUN_ROOT
    return root / spec.subdir / f"{spec.prefix}_seed{seed}"


def metrics_path(run_dir: Path) -> Path:
    return run_dir / "test_evaluation" / "test_metrics.json"


def checkpoint_metrics(metrics: dict[str, Any], checkpoint_tag: str) -> dict[str, Any]:
    nested_key = next(item[2] for item in CHECKPOINTS if item[0] == checkpoint_tag)
    nested = metrics.get(nested_key)
    if isinstance(nested, dict):
        return nested
    # The current runner normally writes nested checkpoint metrics. This
    # fallback keeps the watcher useful during a partial/legacy artifact.
    if checkpoint_tag == "best_acc":
        for key in ("test", "results"):
            if isinstance(metrics.get(key), dict):
                return metrics[key]
    return metrics if isinstance(metrics, dict) else {}


def is_full(run_dir: Path, checkpoint_tag: str) -> bool:
    # Current baseline runners write one top-level test_evaluation bundle
    # containing metrics for both checkpoints; older runners may use a
    # checkpoint-specific subdirectory. Accept both layouts and the model-
    # prefixed plot/CSV names used by the common evaluator.
    candidates = [
        run_dir / "test_evaluation" / checkpoint_tag,
        run_dir / "test_evaluation",
    ]
    for artifact in candidates:
        if not (artifact / "test_metrics.json").is_file():
            continue
        if not (artifact / "predictions.npz").is_file():
            continue
        has_confusion = any(
            path.is_file() and (path.name == "confusion.png" or path.name.endswith("_confusion.png"))
            for path in artifact.iterdir()
        )
        has_per_class = any(
            path.is_file() and (path.name == "per_class.csv" or path.name.endswith("_per_class.csv"))
            for path in artifact.iterdir()
        )
        if has_confusion and has_per_class:
            return True
    return False


def numeric_mean(values: list[Any]) -> float | None:
    nums = [float(value) for value in values if isinstance(value, (int, float))]
    return sum(nums) / len(nums) if nums else None


def numeric_std(values: list[Any]) -> float | None:
    nums = [float(value) for value in values if isinstance(value, (int, float))]
    # Report sample standard deviation across independent seeds. A one-seed
    # result has no estimable between-seed error, so leave it blank.
    return statistics.stdev(nums) if len(nums) > 1 else None


def seed_record(run_dir: Path, commands: str, checkpoint_tag: str) -> dict[str, Any]:
    metrics_file = metrics_path(run_dir)
    metrics = read_json(metrics_file)
    meta = read_json(run_dir / "meta.json")
    log_text = read_logs(run_dir)
    active = str(run_dir) in commands
    done = metrics_file.is_file()
    has_artifacts = any(run_dir.iterdir()) if run_dir.is_dir() else False
    error = bool(
        re.search(r"Traceback \(most recent call last\)|CUDA out of memory|RuntimeError:", log_text)
    )
    checkpoint_file = next(item[1] for item in CHECKPOINTS if item[0] == checkpoint_tag)
    selected = checkpoint_metrics(metrics, checkpoint_tag) if done else {}
    return {
        "accuracy": selected.get("accuracy"),
        "kappa": selected.get("kappa"),
        "auc_macro": selected.get("auc_macro"),
        "trainable": meta.get("trainable_params"),
        "storage_mb": meta.get("storage_mb"),
        "peak_gb": (meta.get("peak_vram") or {}).get("alloc_gb"),
        "done": done,
        "active": active,
        "partial": has_artifacts and not done,
        "failed": error and not active and not done,
        "checkpoint": (run_dir / checkpoint_file).is_file(),
        "full": is_full(run_dir, checkpoint_tag),
    }


def group_record(spec: GroupSpec, commands: str, checkpoint_tag: str) -> dict[str, Any]:
    records = [seed_record(run_dir(spec, seed), commands, checkpoint_tag) for seed in spec.seeds]
    complete = [record for record in records if record["done"]]
    active = [record for record in records if record["active"]]
    failed = [record for record in records if record["failed"]]
    partial = [record for record in records if record["partial"]]
    metric_values = {
        key: [record[key] for record in complete]
        for key in ("accuracy", "kappa", "auc_macro")
    }
    if len(complete) == len(records):
        status = "✅ DONE"
    elif active:
        status = f"🔄 RUNNING ({len(complete)}/{len(records)})"
    elif failed:
        status = f"❌ FAILED ({len(failed)}/{len(records)})"
    elif complete or partial:
        status = f"⏳ PARTIAL ({len(complete)}/{len(records)})"
    else:
        status = "⏳ PENDING"

    return {
        "method": spec.method,
        "label": spec.label,
        "highlight": spec.highlight,
        "seeds": "/".join(str(seed) for seed in spec.seeds),
        "completed": f"{len(complete)}/{len(records)}",
        "status": status,
        "accuracy": numeric_mean([record["accuracy"] for record in complete]),
        "accuracy_std": numeric_std(metric_values["accuracy"]),
        "kappa": numeric_mean([record["kappa"] for record in complete]),
        "kappa_std": numeric_std(metric_values["kappa"]),
        "auc_macro": numeric_mean([record["auc_macro"] for record in complete]),
        "auc_macro_std": numeric_std(metric_values["auc_macro"]),
        "trainable": numeric_mean([record["trainable"] for record in complete]),
        "storage_mb": numeric_mean([record["storage_mb"] for record in complete]),
        "peak_gb": numeric_mean([record["peak_gb"] for record in complete]),
        "checkpoint": sum(1 for record in complete if record["checkpoint"]),
        "full": sum(1 for record in complete if record["full"]),
        "total": len(records),
    }


def fmt_num(value: Any, decimals: int = 2) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"{value:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_percent(value: Any) -> str:
    return f"{100 * value:.2f} %" if isinstance(value, (int, float)) else "—"


def fmt_percent_with_std(value: Any, spread: Any) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    if not isinstance(spread, (int, float)):
        return f"{100 * value:.2f} %"
    return f"{100 * value:.2f} ± {100 * spread:.2f} %"


def fmt_params(value: Any) -> str:
    return f"{int(value):,}".replace(",", ".") if isinstance(value, (int, float)) else "—"


def render_row(row: dict[str, Any], best: dict[str, Any]) -> str:
    label = f"**{row['label']}**" if row["highlight"] else row["label"]
    values = {
        "accuracy": fmt_percent_with_std(row["accuracy"], row["accuracy_std"]),
        "kappa": fmt_percent_with_std(row["kappa"], row["kappa_std"]),
        "auc_macro": fmt_percent_with_std(row["auc_macro"], row["auc_macro_std"]),
        "trainable": fmt_params(row["trainable"]),
        "storage_mb": f"{row['storage_mb']:.2f} MB" if isinstance(row["storage_mb"], (int, float)) else "—",
        "peak_gb": f"{row['peak_gb']:.2f} GB" if isinstance(row["peak_gb"], (int, float)) else "—",
    }
    for key in ("accuracy", "kappa", "auc_macro"):
        if isinstance(row[key], (int, float)) and row[key] == best[key]:
            values[key] = f"**{values[key]}**"
    return (
        f"| {row['method']} | {label} | {row['seeds']} | {row['completed']} | "
        f"{values['accuracy']} | {values['kappa']} | {values['auc_macro']} | "
        f"{values['trainable']} | {values['storage_mb']} | {values['peak_gb']} | "
        f"{row['status']} | {row['full']}/{row['total']} FULL |"
    )


def best_values(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "accuracy": max((row["accuracy"] for row in rows if isinstance(row["accuracy"], (int, float))), default=None),
        "kappa": max((row["kappa"] for row in rows if isinstance(row["kappa"], (int, float))), default=None),
        "auc_macro": max((row["auc_macro"] for row in rows if isinstance(row["auc_macro"], (int, float))), default=None),
    }


def write_outputs(commands: str) -> None:
    table_rows = {}
    for checkpoint_tag, _, _, _ in CHECKPOINTS:
        table_rows[checkpoint_tag] = [
            group_record(spec, commands, checkpoint_tag) for spec in GROUPS
        ]

    best_acc_rows = table_rows["best_acc"]
    done = sum(row["status"] == "✅ DONE" for row in best_acc_rows)
    running = sum(row["status"].startswith("🔄") for row in best_acc_rows)
    failed = sum(row["status"].startswith("❌") for row in best_acc_rows)
    pending = len(best_acc_rows) - done - running - failed
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "# Tiến độ thực nghiệm migration 20GB trên server hiện tại",
        "",
        f"> Tự động cập nhật: **{now}** · Protocol: physical B8, eval B4, BF16 AMP, train NW4, eval NW2, seed theo từng dòng.",
        "> Các seed khác nhau của cùng model được gộp thành một dòng; metric là mean ± SD mẫu trên các seed đã hoàn tất.",
        "> Đây là bảng canonical duy nhất cho migration 20GB; mỗi lần refresh sẽ ghi đè snapshot cũ. Artifact train/checkpoint không bị ghi đè.",
        "",
        f"**Tổng quan:** ✅ {done} nhóm hoàn tất · 🔄 {running} đang chạy · ❌ {failed} lỗi · ⏳ {pending} chờ.",
    ]

    for index, (checkpoint_tag, checkpoint_name, _, title) in enumerate(CHECKPOINTS, 1):
        rows = table_rows[checkpoint_tag]
        best = best_values(rows)
        lines += [
            "",
            f"## Bảng {index} — {title} (`{checkpoint_name}`)",
            "",
            "| Method | Model | Seeds | Done | Accuracy ↑ (mean ± SD) | Kappa ↑ (mean ± SD) | Macro AUC ↑ (mean ± SD) | TrainableParams ↓ | Storage ↓ | Peak GPU ↓ | Status | Full artifacts |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        lines.extend(render_row(row, best) for row in rows)

    lines += [
        "",
        "## Ghi chú",
        "",
        "- `Done` là số seed đã có `test_evaluation/test_metrics.json` trên tổng số seed khai báo.",
        "- `FULL` yêu cầu test metrics, confusion matrix, per-class CSV và predictions của checkpoint tương ứng.",
        "- Accuracy/Kappa/AUC là mean ± SD mẫu trên seed đã hoàn tất; một seed thì SD để `—`.",
        "- Không dùng test metric để chọn checkpoint.",
        f"- Nguồn baseline: `{BASELINE_ROOT / 'baselines'}/`; nguồn queue hiện tại: `{RUN_ROOT / 'ours'}/`.",
        "",
    ]
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    temp_md = OUT_MD.with_name(f".{OUT_MD.name}.{os.getpid()}.tmp")
    temp_md.write_text("\n".join(lines))
    os.replace(temp_md, OUT_MD)

    if OUT_CSV is not None:
        fields = [
            "checkpoint", "method", "model", "seeds", "completed", "accuracy_percent_mean",
            "accuracy_percent_sd", "kappa_percent_mean", "kappa_percent_sd",
            "auc_macro_percent_mean", "auc_macro_percent_sd", "trainable_params_mean", "storage_mb_mean",
            "peak_gpu_memory_gb_mean", "status", "full_artifacts", "output_root",
        ]
        OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        temp_csv = OUT_CSV.with_name(f".{OUT_CSV.name}.{os.getpid()}.tmp")
        with temp_csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for checkpoint_tag, _, _, _ in CHECKPOINTS:
                for row in table_rows[checkpoint_tag]:
                    writer.writerow({
                        "checkpoint": checkpoint_tag,
                        "method": row["method"],
                        "model": row["label"],
                        "seeds": row["seeds"],
                        "completed": row["completed"],
                        "accuracy_percent_mean": 100 * row["accuracy"] if isinstance(row["accuracy"], (int, float)) else "",
                        "accuracy_percent_sd": 100 * row["accuracy_std"] if isinstance(row["accuracy_std"], (int, float)) else "",
                        "kappa_percent_mean": 100 * row["kappa"] if isinstance(row["kappa"], (int, float)) else "",
                        "kappa_percent_sd": 100 * row["kappa_std"] if isinstance(row["kappa_std"], (int, float)) else "",
                        "auc_macro_percent_mean": 100 * row["auc_macro"] if isinstance(row["auc_macro"], (int, float)) else "",
                        "auc_macro_percent_sd": 100 * row["auc_macro_std"] if isinstance(row["auc_macro_std"], (int, float)) else "",
                        "trainable_params_mean": row["trainable"] if isinstance(row["trainable"], (int, float)) else "",
                        "storage_mb_mean": row["storage_mb"] if isinstance(row["storage_mb"], (int, float)) else "",
                        "peak_gpu_memory_gb_mean": row["peak_gb"] if isinstance(row["peak_gb"], (int, float)) else "",
                        "status": row["status"],
                        "full_artifacts": f"{row['full']}/{row['total']}",
                        "output_root": str(RUN_ROOT),
                    })
        os.replace(temp_csv, OUT_CSV)


if __name__ == "__main__":
    write_outputs(active_commands())

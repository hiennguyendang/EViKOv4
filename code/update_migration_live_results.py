#!/usr/bin/env python3
"""Generate the live result table for the current 20GB migration queue.

Unlike the historical HUNGPH updater, this file reads the current server's
output layout and aggregates multiple seeds of the same model into one row.
It writes one Markdown table atomically. A CSV companion is written only when
EVK_LIVE_RESULTS_CSV is explicitly set.
"""

from __future__ import annotations

import fcntl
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
# CNN baselines and the newer R1 queue live in different subdirectories of the
# migration output root. Keeping this configurable also supports split roots.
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
DISPLAY_ROOT = os.environ.get("EVK_DISPLAY_ROOT", "").rstrip("/")
SERVER_80GB_BEGIN = "<!-- BEGIN 80GB LIVE RESULTS -->"
SERVER_80GB_END = "<!-- END 80GB LIVE RESULTS -->"
POST_PEFT_BEGIN = "<!-- BEGIN POST PEFT R1 QUEUE RESULTS -->"
POST_PEFT_END = "<!-- END POST PEFT R1 QUEUE RESULTS -->"
IMAGE_INSTANCE_BEGIN = "<!-- BEGIN 3DINO IMAGE INSTANCE R1 RESULTS -->"
IMAGE_INSTANCE_END = "<!-- END 3DINO IMAGE INSTANCE R1 RESULTS -->"
VITL_SWIN_CAMPAIGN_BEGIN = "<!-- BEGIN 20GB VITL SWIN CAMPAIGN RESULTS -->"
VITL_SWIN_CAMPAIGN_END = "<!-- END 20GB VITL SWIN CAMPAIGN RESULTS -->"
VITL_PEFT_CAMPAIGN_BEGIN = "<!-- BEGIN 20GB VITL PEFT R1 20261113 RESULTS -->"
VITL_PEFT_CAMPAIGN_END = "<!-- END 20GB VITL PEFT R1 20261113 RESULTS -->"
LOCAL_ENSEMBLE_BEGIN = "<!-- BEGIN LOCAL ENSEMBLE META RESULTS -->"
LOCAL_ENSEMBLE_END = "<!-- END LOCAL ENSEMBLE META RESULTS -->"


def preserve_marked_section(existing_text: str, begin: str, end: str, label: str) -> str:
    start = existing_text.find(begin)
    end_start = existing_text.find(end)
    if start < 0 and end_start < 0:
        return ""
    if start < 0 or end_start < start:
        raise RuntimeError(f"malformed managed {label} results block in live Markdown")
    if existing_text.find(begin, start + 1) >= 0 or existing_text.find(end, end_start + 1) >= 0:
        raise RuntimeError(f"multiple managed {label} results blocks in live Markdown")
    return existing_text[start:end_start + len(end)]


def preserve_80gb_section(existing_text: str) -> str:
    """Return the independently managed 80GB block, if the file has one."""
    return preserve_marked_section(
        existing_text, SERVER_80GB_BEGIN, SERVER_80GB_END, "80GB"
    )


@dataclass(frozen=True)
class GroupSpec:
    method: str
    label: str
    prefix: str
    seeds: tuple[int, ...]
    highlight: bool = False
    subdir: str = "baselines"
    seed_folder_overrides: tuple[tuple[int, str], ...] = ()


# Keep this aligned with the latest NOW queue. R1 controls, legacy controls and
# pending experiments use distinct prefixes so similarly named folders cannot
# be counted as interchangeable runs.
GROUPS = (
    GroupSpec("Full Fine-tuning", "ResNet18 (2015)", "resnet18", (42,), True),
    GroupSpec(
        "Full Fine-tuning", "DenseNet121 scratch + ijepa_r1", "densenet121_r1",
        (42, 43, 44, 45, 46), True,
    ),
    GroupSpec(
        "SSL transfer", "DenseNet121 MoCo v2 + linear probe R1",
        "densenet_moco_r1_linear_probe", (42,), False,
    ),
    GroupSpec(
        "SSL transfer", "DenseNet121 MoCo v2 E100 + partial fine-tuning R1",
        "densenet_moco_r1_partial_finetune_e100", (42,), False,
    ),
    GroupSpec(
        "SSL transfer", "DenseNet121 MoCo v2 E100 + full fine-tuning R1",
        "densenet_moco_r1_full_finetune_e100", (42, 43), False,
    ),
    GroupSpec("Ours", "I-JEPA linear probe", "ijepa_linear", (42,), False, "ijepa_r1/ours"),
    GroupSpec(
        "Ours", "I-JEPA + DenseBus Concat", "ijepa_densebus_concat", (42, 43, 44),
        False, "ijepa_r1/ours",
    ),
    GroupSpec(
        "Ours", "I-JEPA + DenseBus Weighted Sum", "ijepa_densebus_weighted_sum",
        (42, 43, 44), True, "ijepa_r1/ours",
    ),
    GroupSpec(
        "Ours", "I-JEPA + DenseBus Concat + DA-VPT B2_c050",
        "ijepa_densebus_concat_davpt_b2_c050", (42,), False, "ijepa_r1/ours",
    ),
    GroupSpec(
        "Ours", "I-JEPA no-adapter + DA-VPT B2_c050",
        "ijepa_no_adapter_davpt_b2_c050", (42,), False, "ijepa_r1/ours",
    ),
    GroupSpec(
        "Ours", "3DINO + DenseBus Weighted Sum (legacy pipeline)",
        "3dino_densebus_weighted_sum", (42, 43, 44, 45, 46), True, "ijepa_r1/ours",
    ),
    GroupSpec(
        "Ours", "3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 (legacy pipeline)",
        "3dino_densebus_weighted_sum_davpt_b2_c050", (42, 43, 44), True,
        "ijepa_r1/ours",
    ),
    GroupSpec(
        "Ours", "3DINO + DenseBus Weighted Sum + DA-VPT G2_joint_c050 R1",
        "3dino_densebus_weighted_sum_davpt_g2_joint_c050_r1", (42, 43), False,
        "ijepa_r1/ours",
    ),
    GroupSpec(
        "Ours", "3DINO + DenseBus Weighted Sum + DA-VPT B2_c050 R1",
        "3dino_densebus_weighted_sum_davpt_b2_c050_r1", (42, 43, 44), False,
        "ijepa_r1/ours",
        seed_folder_overrides=((42, "3dino_densebus_winner_davpt_b2_c050_seed42"),),
    ),
    GroupSpec(
        "Optional control", "3DINO + DenseBus Weighted Sum R1",
        "3dino_densebus_weighted_sum_r1", (42, 43, 44), False, "ijepa_r1/ours",
    ),
    GroupSpec("PEFT", "ConvPass (2022)", "convpass", (42,)),
    GroupSpec("PEFT", "ViT-LoRA (2023)", "lora", (42,)),
    GroupSpec("Ours", "Old / EViKO-v3", "old_eviko_v3", (42,), True, "ijepa_r1/ours"),
    GroupSpec(
        "Ours", "New / DenseTransformer", "new_densetransformer", (42, 43, 44),
        True, "ijepa_r1/ours",
    ),
    GroupSpec("Ours", "3DINO linear probe R1", "3dino_linear_probe_r1", (42,), False, "ijepa_r1/ours"),
    GroupSpec("Ours", "3DINO no-adapter + DA-VPT B2_c050 R1", "3dino_no_adapter_davpt_b2_c050_r1", (42,), False, "ijepa_r1/ours"),
    GroupSpec("Ours", "3DINO no-adapter + Generator/Lite-GRU R1", "3dino_no_adapter_generator_litegru_r1", (42,), False, "ijepa_r1/ours"),
    GroupSpec(
        "Ours", "3DINO no-adapter + ViaPT C3 + B2-style ML R1",
        "3dino_no_adapter_viapt_c3_ml_b2_c050_r1", (42,), False, "ijepa_r1/ours",
    ),
    GroupSpec(
        "Ours", "3DINO + DenseBus Concat", "3dino_densebus_concat", (42,), False,
        "ijepa_r1/ours",
    ),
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
    # GROUPS already is the current NOW queue plus its explicit R1 control.
    pass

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
    folder = dict(spec.seed_folder_overrides).get(seed, f"{spec.prefix}_seed{seed}")
    return root / spec.subdir / folder


def display_path(path: Path) -> str:
    """Keep generated audit paths portable when refreshing outside the server."""
    if not DISPLAY_ROOT:
        return str(path)
    try:
        relative = path.relative_to(ROOT)
    except ValueError:
        return str(path)
    return f"{DISPLAY_ROOT}/{relative.as_posix()}"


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
    provenance = read_json(run_dir / "run_provenance.json")
    config = meta.get("config") if isinstance(meta.get("config"), dict) else {}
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
        "pipeline": config.get("data_pipeline", meta.get("data_pipeline", "unspecified")),
        "folder": run_dir.name,
        "path": str(run_dir),
        "done": done,
        "active": active,
        "user_stopped": provenance.get("status") in {
            "user_stopped_tested", "user_stopped_unfinished",
        },
        "training_stop": provenance.get("training_stop", {}),
        "partial": has_artifacts and not done,
        "failed": error and not active and not done and provenance.get("status") != "user_stopped_unfinished",
        "checkpoint": (run_dir / checkpoint_file).is_file(),
        "full": is_full(run_dir, checkpoint_tag),
    }


def group_record(spec: GroupSpec, commands: str, checkpoint_tag: str) -> dict[str, Any]:
    records = [seed_record(run_dir(spec, seed), commands, checkpoint_tag) for seed in spec.seeds]
    observed_pipelines = sorted({
        record["pipeline"] for record in records if record["pipeline"] != "unspecified"
    })
    complete = [record for record in records if record["done"]]
    active = [record for record in records if record["active"]]
    failed = [record for record in records if record["failed"]]
    partial = [record for record in records if record["partial"]]
    metric_values = {
        key: [record[key] for record in complete]
        for key in ("accuracy", "kappa", "auc_macro")
    }
    if len(complete) == len(records):
        stopped = [record for record in complete if record["user_stopped"]]
        if stopped:
            epochs = stopped[0]["training_stop"].get("epochs_completed")
            status = f"⚠️ TESTED; TRAIN STOPPED BY USER AFTER E{epochs}"
        else:
            status = "✅ DONE"
    elif active:
        status = f"🔄 RUNNING ({len(complete)}/{len(records)})"
    elif failed:
        status = f"❌ FAILED ({len(failed)}/{len(records)})"
    elif complete or partial:
        stopped_partial = [record for record in partial if record["user_stopped"]]
        if stopped_partial:
            stopped_after = stopped_partial[0]["training_stop"].get("last_completed_epoch")
            status = f"⏸️ USER STOPPED AFTER E{stopped_after}; PARTIAL ({len(complete)}/{len(records)})"
        else:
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
        "pipeline": ", ".join(observed_pipelines) if observed_pipelines else "unspecified",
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
        f"{row['pipeline']} | {row['status']} | {row['full']}/{row['total']} FULL |"
    )


def audit_status(record: dict[str, Any]) -> str:
    if record["active"]:
        return "RUNNING"
    if record["failed"]:
        return "FAILED"
    if record["done"]:
        if record["user_stopped"]:
            epochs = record["training_stop"].get("epochs_completed")
            return f"TEST METRICS PRESENT; TRAIN STOPPED BY USER AFTER E{epochs}"
        return "TEST METRICS PRESENT"
    if record["user_stopped"]:
        completed = record["training_stop"].get("last_completed_epoch")
        return f"USER STOPPED AFTER E{completed}; NOT TESTED"
    if record["partial"]:
        return "PARTIAL ARTIFACTS"
    return "PENDING"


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
    done = sum(row["completed"] == f"{row['total']}/{row['total']}" for row in best_acc_rows)
    user_stopped = sum(row["status"].startswith("⚠️ TESTED") for row in best_acc_rows)
    running = sum(row["status"].startswith("🔄") for row in best_acc_rows)
    failed = sum(row["status"].startswith("❌") for row in best_acc_rows)
    pending = len(best_acc_rows) - done - running - failed
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "# Tiến độ thực nghiệm migration 20GB trên server hiện tại",
        "",
        f"> Tự động cập nhật: **{now}** · Protocol: physical B8, eval B4, BF16 AMP, train NW4, eval NW2, seed theo từng dòng.",
        "> Các seed khác nhau của cùng model được gộp thành một dòng; metric là mean ± SD mẫu trên các seed đã hoàn tất.",
        "> Đây là bảng canonical cho migration 20GB; refresh giữ nguyên vùng kết quả 80GB được quản lý riêng bên dưới. Artifact train/checkpoint không bị ghi đè.",
        "",
        f"**Tổng quan:** ✅ {done} nhóm có đủ test artifacts · ⚠️ {user_stopped} nhóm dừng train thủ công · 🔄 {running} đang chạy · ❌ {failed} lỗi · ⏳ {pending} chờ.",
    ]

    for index, (checkpoint_tag, checkpoint_name, _, title) in enumerate(CHECKPOINTS, 1):
        rows = table_rows[checkpoint_tag]
        best = best_values(rows)
        lines += [
            "",
            f"## Bảng {index} — {title} (`{checkpoint_name}`)",
            "",
            "| Method | Model | Seeds | Done | Accuracy ↑ (mean ± SD) | Kappa ↑ (mean ± SD) | Macro AUC ↑ (mean ± SD) | TrainableParams ↓ | Storage ↓ | Peak GPU allocated ↓ | Input pipeline in meta | Status | Full artifacts |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
        ]
        lines.extend(render_row(row, best) for row in rows)

    lines += [
        "",
        "## Run-folder audit",
        "",
        "Artifact status is read from the declared queue paths below. `TEST METRICS PRESENT` means the test metrics file exists; it does not certify command/hash or pipeline equivalence. A user-stopped run is marked separately even after its saved checkpoints are tested.",
        "",
        "| Model | Seed | Run folder | Input pipeline in meta | Artifact status | best_acc | best_kappa | last | FULL |",
        "|---|---:|---|---|---|---|---|---|---|",
    ]
    for spec in GROUPS:
        for seed in spec.seeds:
            run_path = run_dir(spec, seed)
            record = seed_record(run_path, commands, "best_acc")
            checks = ["✓" if record[key] else "—" for key in ("checkpoint",)]
            best_kappa_exists = (run_path / "best_kappa.pt").is_file()
            last_exists = (run_path / "last.pt").is_file()
            pipeline = record["pipeline"]
            lines.append(
                f"| {spec.label} | {seed} | `{display_path(run_path)}` | `{pipeline}` | "
                f"{audit_status(record)} | {checks[0]} | "
                f"{'✓' if best_kappa_exists else '—'} | {'✓' if last_exists else '—'} | "
                f"{'✓' if record['full'] else '—'} |"
            )

    lines += [
        "",
        "## Ghi chú",
        "",
        "- `Done` là số seed đã có `test_evaluation/test_metrics.json` trên tổng số seed khai báo; xem `Run-folder audit` để biết folder, pipeline và checkpoint thực tế.",
        "- `FULL` yêu cầu test metrics, confusion matrix, per-class CSV và predictions của checkpoint tương ứng.",
        "- Các cột `best_acc`, `best_kappa` và `last` chỉ phản ánh checkpoint đã tải về máy hiện tại; thiếu chúng không có nghĩa run chưa được chạy nếu test metrics đã có.",
        "- Accuracy/Kappa/AUC là mean ± SD mẫu trên seed đã hoàn tất; một seed thì SD để `—`.",
        "- Không dùng test metric để chọn checkpoint.",
        f"- Nguồn baseline: `{display_path(BASELINE_ROOT / 'baselines')}/`; nguồn queue R1/legacy hiện tại: `{display_path(RUN_ROOT / 'ijepa_r1/ours')}/`.",
        "",
    ]
    content = "\n".join(lines)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    lock_path = OUT_MD.with_suffix(OUT_MD.suffix + ".campaign.lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        temp_md = OUT_MD.with_name(f".{OUT_MD.name}.{os.getpid()}.tmp")
        if OUT_MD.is_file():
            old_text = OUT_MD.read_text(encoding="utf-8")
            preserved_blocks = [
                preserve_80gb_section(old_text),
                preserve_marked_section(old_text, POST_PEFT_BEGIN, POST_PEFT_END, "post-PEFT"),
                preserve_marked_section(
                    old_text, IMAGE_INSTANCE_BEGIN, IMAGE_INSTANCE_END, "3DINO image-instance"
                ),
                preserve_marked_section(
                    old_text, VITL_SWIN_CAMPAIGN_BEGIN, VITL_SWIN_CAMPAIGN_END,
                    "20GB ViT-L/Swin campaign",
                ),
                preserve_marked_section(
                    old_text, VITL_PEFT_CAMPAIGN_BEGIN, VITL_PEFT_CAMPAIGN_END,
                    "20GB ViT-L PEFT R1 campaign",
                ),
                preserve_marked_section(
                    old_text, LOCAL_ENSEMBLE_BEGIN, LOCAL_ENSEMBLE_END,
                    "local ensemble meta results",
                ),
            ]
            for preserved in preserved_blocks:
                if preserved:
                    content = content.rstrip() + "\n\n" + preserved + "\n"
        temp_md.write_text(content, encoding="utf-8")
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
        with temp_csv.open("w", newline="", encoding="utf-8") as handle:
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

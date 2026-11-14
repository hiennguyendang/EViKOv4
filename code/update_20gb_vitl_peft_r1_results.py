"""Refresh the managed 21-run 20GB ViT-L PEFT campaign table."""

from __future__ import annotations

import fcntl
import json
import os
import statistics
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(os.environ.get("EVK_ROOT", "/network-volume/evk"))
OUT_ROOT = Path(
    os.environ.get(
        "EVK_OUT_ROOT",
        os.environ.get("EVK_20GB_VITL_PEFT_OUTPUT_ROOT", ROOT / "output/20gb_vitl_peft_r1_20261113"),
    )
)
LIVE_MD = Path(os.environ.get("EVK_LIVE_RESULTS_MD", ROOT / "docs/now/HUNGPH_LIVE_RESULTS_20GB.md"))
BEGIN = "<!-- BEGIN 20GB VITL PEFT R1 20261113 RESULTS -->"
END = "<!-- END 20GB VITL PEFT R1 20261113 RESULTS -->"

RUNS = (
    *(("3DINO no DenseBus, no DA-VPT", f"3dino_no_densebus_r1_seed{s}", s, "native_3dino")
      for s in (42, 43, 44, 45, 46)),
    *(("3DINO DenseBus mean, no DA-VPT", f"3dino_densebus_mean_r1_seed{s}", s, "native_3dino")
      for s in (42, 43, 44, 45, 46)),
    *(("3DINO DenseBus mean + DA-VPT B2", f"3dino_densebus_mean_davpt_b2_r1_seed{s}", s, "native_3dino")
      for s in (42, 43, 44, 45, 46)),
    ("ViT-L AdaptFormer", "vitl_adaptformer_r1_seed42", 42, "vitl"),
    ("ViT-L ConvPass", "vitl_convpass_r1_seed42", 42, "vitl"),
    ("ViT-L vanilla DVPT", "vitl_dvpt_vanilla_r1_seed42", 42, "vitl"),
    ("ViT-L DA-VPT B2", "vitl_davpt_b2_r1_seed42", 42, "vitl"),
    ("ViT-L AdaptFormer + DA-VPT B2", "vitl_adaptformer_davpt_b2_r1_seed42", 42, "vitl"),
    ("ViT-L ConvPass + DA-VPT B2", "vitl_convpass_davpt_b2_r1_seed42", 42, "vitl"),
)

METRICS = (
    ("accuracy", "Accuracy", True),
    ("kappa", "QWK", False),
    ("auc_macro", "Macro AUC", False),
    ("f1_macro", "Macro F1", False),
    ("mae", "MAE", False),
    ("rmse", "RMSE", False),
    ("off_by_one_accuracy", "Off-by-one Acc", True),
)


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def run_dir(family: str, name: str) -> Path:
    return OUT_ROOT / family / name


def selected_metrics(directory: Path) -> dict[str, Any]:
    document = read_json(directory / "test_evaluation" / "test_metrics.json")
    selected = document.get("test_best_acc")
    return dict(selected) if isinstance(selected, dict) else {}


def has_full_bundle(directory: Path) -> bool:
    evaluation = directory / "test_evaluation"
    required = (
        directory / "best_acc.pt",
        directory / "training_curves.png",
        evaluation / "test_metrics.json",
        evaluation / "predictions.npz",
    )
    if any(not path.is_file() for path in required) or not selected_metrics(directory):
        return False
    names = {path.name for path in evaluation.iterdir() if path.is_file()}
    has_confusion = any(name == "confusion.png" or name.endswith("_confusion.png") for name in names)
    has_per_class = any(name == "per_class.csv" or name.endswith("_per_class.csv") for name in names)
    return has_confusion and has_per_class


def status(directory: Path, name: str) -> str:
    if (directory / "REVIEW_REQUIRED").is_file():
        return "REVIEW REQUIRED"
    if (directory / "BLOCKED_ADMISSION").is_file():
        return "BLOCKED ADMISSION"
    if (directory / "FAILED").is_file():
        return "FAILED"
    metrics_path = directory / "test_evaluation" / "test_metrics.json"
    if metrics_path.is_file():
        return "DONE" if has_full_bundle(directory) else "TESTED / BUNDLE INCOMPLETE"
    if (directory / "RUNNING").is_file():
        return "RUNNING"
    if directory.exists() and any(directory.iterdir()):
        return "PARTIAL / REVIEW"
    return "PENDING"


def format_value(value: Any, percent: bool = False) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"{float(value) * 100:.2f}%" if percent else f"{float(value):.4f}"


def mean_sd(records: list[dict[str, Any]], key: str, percent: bool = False) -> str:
    values = [float(row[key]) for row in records if isinstance(row.get(key), (int, float))]
    if not values:
        return "—"
    scale = 100.0 if percent else 1.0
    mean = statistics.mean(values) * scale
    if len(values) < 2:
        return f"{mean:.2f}%" if percent else f"{mean:.4f}"
    sd = statistics.stdev(values) * scale
    return f"{mean:.2f}% ± {sd:.2f} pp" if percent else f"{mean:.4f} ± {sd:.4f}"


def parameter_count(directory: Path) -> str:
    value = read_json(directory / "meta.json").get("trainable_params")
    return f"{int(value):,}" if isinstance(value, (int, float)) else "—"


def peak_allocated(directory: Path) -> str:
    value = read_json(directory / "meta.json").get("peak_vram", {}).get("alloc_gb")
    return f"{float(value):.2f} GiB" if isinstance(value, (int, float)) else "—"


def artifact_links(directory: Path) -> str:
    if not directory.exists():
        return "—"
    evaluation = directory / "test_evaluation"
    found = []
    if (directory / "training_curves.png").is_file():
        found.append("curve")
    if (evaluation / "predictions.npz").is_file():
        found.append("predictions")
    if evaluation.is_dir():
        names = {path.name for path in evaluation.iterdir() if path.is_file()}
        if any(name.endswith("_confusion.png") or name == "confusion.png" for name in names):
            found.append("confusion matrix")
        if any(name.endswith("_per_class.csv") or name == "per_class.csv" for name in names):
            found.append("per-class metrics/AUC")
    return ", ".join(found) if found else "—"


def render_block() -> str:
    groups: dict[str, list[tuple[str, str, int, str]]] = {}
    for run in RUNS:
        groups.setdefault(run[0], []).append(run)

    lines = [
        BEGIN,
        "",
        "## 20GB ViT-L PEFT R1 campaign — 2026-11-13",
        "",
        f"> Artifact root: `{OUT_ROOT}`. Queue is serial; each row is selected on validation Accuracy and tested once. Five-seed summaries use sample SD.",
        "> Full bundle requires the selected checkpoint, training curve, test metrics, predictions, confusion matrix and per-class metrics/AUC.",
        "",
        "### Five-seed 3DINO groups",
        "",
        "| Configuration | Complete seeds | Accuracy | QWK | Macro AUC | Macro F1 | Trainable params | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for label, runs in groups.items():
        if len(runs) != 5:
            continue
        records: list[dict[str, Any]] = []
        params = []
        statuses = []
        for _, name, _, family in runs:
            directory = run_dir(family, name)
            statuses.append(status(directory, name))
            metrics = selected_metrics(directory)
            if metrics:
                records.append(metrics)
            value = read_json(directory / "meta.json").get("trainable_params")
            if isinstance(value, (int, float)):
                params.append(int(value))
        done = sum(value == "DONE" for value in statuses)
        if params and len(set(params)) == 1:
            param_text = f"{params[0]:,}"
        elif params:
            param_text = f"mean {statistics.mean(params):,.0f}"
        else:
            param_text = "—"
        group_status = "DONE" if done == 5 else f"{done}/5 full bundles"
        lines.append(
            f"| {label} | {done}/5 | {mean_sd(records, 'accuracy', True)} | "
            f"{mean_sd(records, 'kappa')} | {mean_sd(records, 'auc_macro')} | "
            f"{mean_sd(records, 'f1_macro')} | {param_text} | {group_status} |"
        )

    lines.extend(
        [
            "",
            "### Per-run metrics and artifacts",
            "",
            "| Configuration | Seed | Test Accuracy | QWK | Macro AUC | Macro F1 | MAE | RMSE | Off-by-one Acc | Trainable params | Peak allocated | Artifacts | Status |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for label, name, seed, family in RUNS:
        directory = run_dir(family, name)
        metrics = selected_metrics(directory)
        values = [format_value(metrics.get(key), percent) for key, _, percent in METRICS]
        lines.append(
            f"| {label} | {seed} | {values[0]} | {values[1]} | {values[2]} | {values[3]} | "
            f"{values[4]} | {values[5]} | {values[6]} | {parameter_count(directory)} | "
            f"{peak_allocated(directory)} | {artifact_links(directory)} | {status(directory, name)} |"
        )
    lines.extend(["", END])
    return "\n".join(lines)


def replace_managed_block(existing: str, block: str) -> str:
    begin = existing.find(BEGIN)
    end = existing.find(END)
    if begin < 0 and end < 0:
        return existing.rstrip() + "\n\n" + block + "\n"
    if begin < 0 or end < begin or existing.find(BEGIN, begin + 1) >= 0 or existing.find(END, end + 1) >= 0:
        raise RuntimeError("malformed/duplicated campaign result markers; refusing to rewrite live results")
    return existing[:begin].rstrip() + "\n\n" + block + existing[end + len(END):]


def main() -> None:
    LIVE_MD.parent.mkdir(parents=True, exist_ok=True)
    lock_path = LIVE_MD.with_suffix(LIVE_MD.suffix + ".campaign.lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        existing = LIVE_MD.read_text(encoding="utf-8") if LIVE_MD.is_file() else ""
        updated = replace_managed_block(existing, render_block())
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=LIVE_MD.parent,
            prefix=f".{LIVE_MD.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(updated)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, LIVE_MD)
    print(f"updated {LIVE_MD} from {OUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()

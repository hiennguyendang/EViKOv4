#!/usr/bin/env python3
"""Refresh the 80GB full-FT and native-3DINO PEFT section in the live file.

The updater replaces only the marker-delimited section. The 20GB migration
updater preserves that section when it refreshes its own tables.
"""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(
    os.environ.get(
        "EVK_80GB_OUTPUT_ROOT",
        str(PROJECT_ROOT / "output/server_80gb_20261008"),
    )
)
LIVE_MD = Path(
    os.environ.get(
        "EVK_LIVE_RESULTS_MD",
        str(PROJECT_ROOT / "docs/now/HUNGPH_LIVE_RESULTS_20GB.md"),
    )
)
BEGIN = "<!-- BEGIN 80GB LIVE RESULTS -->"
END = "<!-- END 80GB LIVE RESULTS -->"
SEEDS = (42, 43, 44, 45, 46)
GROUPS = (
    {
        "kind": "Full fine-tuning",
        "label": "Native 3DINO ViT-L/24, full fine-tuning",
        "prefix": "3dino_vitl_native_r1",
        "folder": "full_ft",
        "family": "3dino_vitl_native",
    },
    {
        "kind": "Full fine-tuning",
        "label": "ImageNet-21k ViT-L/16 inflated to 3D, full fine-tuning",
        "prefix": "vitl_imagenet21k_r1",
        "folder": "full_ft",
        "family": "vitl_imagenet21k",
    },
    *(
        {
            "kind": "PEFT",
            "label": label,
            "prefix": prefix,
            "folder": "native_3dino_peft",
            "family": family,
            "model_variant": variant,
        }
        for label, prefix, family, variant in (
            ("Native 3DINO ViT-L/24 + Raw VPT-Deep", "3dino_vpt_r1", "3dino_vpt_native", "vpt_3dino"),
            ("Native 3DINO ViT-L/24 + LoRA Q/V", "3dino_lora_r1", "3dino_lora_native", "lora_3dino"),
            ("Native 3DINO ViT-L/24 + AdaptFormer", "3dino_adaptformer_r1", "3dino_adaptformer_native", "adaptformer_3dino"),
            ("Native 3DINO ViT-L/24 + DVPT", "3dino_dvpt_r1", "3dino_dvpt_native", "dvpt_3dino"),
            ("Native 3DINO ViT-L/24 + EVP (FFT)", "3dino_evp_fft_r1", "3dino_evp_fft_native", "evp_fft_3dino"),
            ("Native 3DINO ViT-L/24 + SSF", "3dino_ssf_r1", "3dino_ssf_native", "ssf_3dino"),
            ("Native 3DINO ViT-L/24 + ConvPass", "3dino_convpass_r1", "3dino_convpass_native", "convpass_3dino"),
        )
    ),
)


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def run_path(group: dict[str, Any], seed: int) -> Path:
    return OUTPUT_ROOT / group["folder"] / f"{group['prefix']}_seed{seed}"


def metrics_for_best_acc(path: Path) -> dict[str, Any]:
    metrics = read_json(path / "test_evaluation" / "test_metrics.json")
    selected = metrics.get("test_best_acc")
    return selected if isinstance(selected, dict) else {}


def full_test_bundle(path: Path) -> bool:
    evaluation = path / "test_evaluation"
    if not (evaluation / "test_metrics.json").is_file():
        return False
    if not (evaluation / "predictions.npz").is_file():
        return False
    names = {item.name for item in evaluation.iterdir() if item.is_file()}
    has_confusion = any(name == "confusion.png" or name.endswith("_confusion.png") for name in names)
    has_per_class = any(name == "per_class.csv" or name.endswith("_per_class.csv") for name in names)
    return has_confusion and has_per_class


def seed_record(group: dict[str, Any], path: Path) -> dict[str, Any]:
    meta = read_json(path / "meta.json")
    config = meta.get("config") if isinstance(meta.get("config"), dict) else {}
    kwargs = meta.get("model_kwargs") if isinstance(meta.get("model_kwargs"), dict) else {}
    metrics = metrics_for_best_acc(path)
    has_artifacts = path.is_dir() and any(path.iterdir())
    checkpoint = (path / "best_acc.pt").is_file()
    declared_full_ft = (
        meta.get("full_finetune") is True
        and meta.get("training_mode") == "full_finetune"
        and kwargs.get("full_finetune") is True
    )
    pretrained_audit = meta.get("pretrained_load_audit")
    if not isinstance(pretrained_audit, dict):
        pretrained_audit = {}
    declared_peft = (
        group.get("kind") == "PEFT"
        and meta.get("full_finetune") is False
        and meta.get("training_mode") == "peft_or_partial"
        and kwargs.get("model_variant") == group.get("model_variant")
        and kwargs.get("validation_selected_only") is True
        and pretrained_audit.get("backbone_random_fallback") is False
    )
    validation_rule_ok = config.get("early_stop_metric", "accuracy") == "accuracy"
    declared = declared_full_ft if group.get("kind") == "Full fine-tuning" else declared_peft
    valid_selected_result = bool(metrics) and checkpoint and declared and validation_rule_ok
    done = valid_selected_result and full_test_bundle(path)
    if done:
        status = "TESTED; FULL BUNDLE"
    elif valid_selected_result:
        status = "TESTED; BUNDLE INCOMPLETE"
    elif has_artifacts:
        status = "PARTIAL / CHECK META"
    else:
        status = "PENDING"
    manifest = read_json(path / "run_manifest.json")
    family_ok = manifest.get("family") == group.get("family") if manifest else False
    if done and not family_ok:
        done = False
        status = "PARTIAL / MANIFEST FAMILY MISMATCH"
    return {
        "path": path,
        "meta": meta,
        "metrics": metrics,
        "done": done,
        "full_bundle": done and full_test_bundle(path),
        "checkpoint": checkpoint,
        "status": status,
    }


def numeric_values(records: list[dict[str, Any]], key: str) -> list[float]:
    return [float(record["metrics"][key]) for record in records if isinstance(record["metrics"].get(key), (int, float))]


def fmt_percent(values: list[float]) -> str:
    if not values:
        return "—"
    mean = statistics.mean(values) * 100
    if len(values) == 1:
        return f"{mean:.2f}%"
    return f"{mean:.2f} ± {statistics.stdev(values) * 100:.2f}%"


def fmt_params(values: list[int | float]) -> str:
    return f"{int(statistics.mean(values)):,}".replace(",", ".") if values else "—"


def group_table_row(group: dict[str, str]) -> tuple[str, list[dict[str, Any]]]:
    records = [seed_record(group, run_path(group, seed)) for seed in SEEDS]
    complete = [record for record in records if record["done"]]
    worker_profiles = sorted({
        f"NW{int(record['meta']['config']['num_workers'])}/EW{max(1, int(record['meta']['config']['num_workers']) // 2)}"
        for record in records
        if isinstance(record["meta"].get("config"), dict)
        and isinstance(record["meta"]["config"].get("num_workers"), (int, float))
    })
    worker_profile_ok = len(worker_profiles) <= 1
    pipeline_values = sorted({
        str(record["meta"].get("config", {}).get("data_pipeline", "unspecified"))
        for record in records if record["meta"]
    })
    trainable = [
        record["meta"]["trainable_params"] for record in complete
        if isinstance(record["meta"].get("trainable_params"), (int, float))
    ]
    peaks = [
        record["meta"].get("peak_vram", {}).get(
            "allocated_gb",
            record["meta"].get("peak_vram", {}).get("alloc_gb"),
        )
        for record in complete
        if isinstance(record["meta"].get("peak_vram"), dict)
        and isinstance(
            record["meta"]["peak_vram"].get(
                "allocated_gb", record["meta"]["peak_vram"].get("alloc_gb")
            ),
            (int, float),
        )
    ]
    peak_text = f"{statistics.mean(peaks):.2f} GB" if peaks else "—"
    if not worker_profile_ok:
        status = "WORKER PROFILE MIXED — DO NOT POOL"
    elif len(complete) == len(records):
        status = "DONE"
    elif complete:
        status = f"PARTIAL ({len(complete)}/{len(records)})"
    elif any(record["status"].startswith("PARTIAL") for record in records):
        status = "PARTIAL ARTIFACTS"
    else:
        status = "PENDING"
    row = (
        f"| {group['kind']} | {group['label']} | 42/43/44/45/46 | "
        f"{len(complete)}/{len(records)} | "
        f"{fmt_percent(numeric_values(complete, 'accuracy') if worker_profile_ok else [])} | "
        f"{fmt_percent(numeric_values(complete, 'kappa') if worker_profile_ok else [])} | "
        f"{fmt_percent(numeric_values(complete, 'auc_macro') if worker_profile_ok else [])} | "
        f"{fmt_params(trainable)} | {peak_text} | "
        f"{', '.join(pipeline_values) if pipeline_values else 'unspecified'} | "
        f"{', '.join(worker_profiles) if worker_profiles else 'unspecified'} | {status} |"
    )
    return row, records


def managed_block() -> str:
    rows_and_records = [group_table_row(group) for group in GROUPS]
    lines = [
        BEGIN,
        "",
        "## Server 80GB — Full fine-tuning + native 3DINO PEFT",
        "",
        "> Mỗi hàng là một nhóm method/backbone riêng; checkpoint được chọn bằng validation Accuracy (`best_acc.pt`) rồi test một lần. SD là độ lệch chuẩn mẫu giữa các seed đạt đủ điều kiện. Peak GPU là bộ nhớ allocated. Mọi PEFT ở đây dùng native 3DINO, R1, seed 42–46; SSF và ConvPass được giữ thành các nhóm riêng, không gộp với kết quả server 20GB. Mỗi nhóm seed phải giữ cùng worker profile.",
        f"> Artifact root: `{OUTPUT_ROOT}` · Input pipeline mục tiêu: `ijepa_r1` · Seeds mục tiêu: `42/43/44/45/46`.",
        "",
        "| Method | Backbone | Seeds | Done | Test Accuracy | Test QWK | Test Macro AUC | Trainable params | Peak GPU allocated | Pipeline | Workers | Status |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    lines.extend(row for row, _ in rows_and_records)
    lines += [
        "",
        "### Seed artifact audit",
        "",
        "`DONE` requires matching run-manifest family, method metadata, validation-Accuracy selection, `best_acc.pt`, `test_best_acc` metrics, predictions, confusion matrix, and per-class CSV.",
        "",
        "| Method / backbone | Seed | Run folder | Validation selection | best_acc | Best val QWK | last/resume | Full test bundle | Status |",
        "|---|---:|---|---|---|---:|---|---|---|",
    ]
    for group, (_, records) in zip(GROUPS, rows_and_records):
        for seed, record in zip(SEEDS, records):
            path = record["path"]
            config = record["meta"].get("config", {})
            selection = config.get("early_stop_metric", "unknown")
            best_val_qwk = record["meta"].get("best_val_kappa")
            best_val_qwk = f"{float(best_val_qwk):.4f}" if isinstance(best_val_qwk, (int, float)) else "—"
            lines.append(
                f"| {group['label']} | {seed} | `{path}` | `{selection}` | "
                f"{'✓' if record['checkpoint'] else '—'} | "
                f"{best_val_qwk} | "
                f"{'✓' if (path / 'last.pt').is_file() else '—'} | "
                f"{'✓' if record['full_bundle'] else '—'} | {record['status']} |"
            )
    lines += [
        "",
        "<!-- END 80GB LIVE RESULTS -->",
    ]
    return "\n".join(lines)


def replace_managed_block(existing: str, replacement: str) -> str:
    start = existing.find(BEGIN)
    end = existing.find(END)
    if start < 0 and end < 0:
        return existing.rstrip() + "\n\n" + replacement + "\n"
    if start < 0 or end < start or existing.find(BEGIN, start + 1) >= 0:
        raise RuntimeError("malformed or duplicated 80GB live-results markers")
    end += len(END)
    return existing[:start].rstrip() + "\n\n" + replacement + existing[end:]


def main() -> None:
    if not LIVE_MD.is_file():
        raise FileNotFoundError(f"shared live-results file does not exist: {LIVE_MD}")
    old_text = LIVE_MD.read_text(encoding="utf-8")
    new_text = replace_managed_block(old_text, managed_block())
    temp = LIVE_MD.with_name(f".{LIVE_MD.name}.{os.getpid()}.tmp")
    temp.write_text(new_text, encoding="utf-8")
    os.replace(temp, LIVE_MD)


if __name__ == "__main__":
    main()

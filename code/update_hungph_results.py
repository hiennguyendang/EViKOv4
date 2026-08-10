#!/usr/bin/env python3
"""Build the live Markdown result table for hungph runs.

The table mirrors docs/past/slide.png and is safe to call after every run.
It writes atomically so readers never see a partially generated file.
"""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path("/network-volume/hungph-data/evk")
RUN_ROOT = ROOT / "output/server_compare/hungph/protocol_bs8_amp_nw8_seed42"
OUT_MD = ROOT / "docs/now/HUNGPH_LIVE_RESULTS.md"
OUT_CSV = ROOT / "docs/now/HUNGPH_LIVE_RESULTS.csv"


@dataclass
class Run:
    method: str
    name: str
    label: str
    out_dir: Path
    log: Path
    kind: str  # baseline | v4 | davpt_auto
    highlight: bool = False
    invalid_reason: str = ""
    exclude_from_best: bool = False


BASELINES = [
    ("Full Fine-tuning", "vit", "ViT-B (2021)", False),
    ("Full Fine-tuning", "swin", "Swin-Tiny / SuPreM (2021)", False),
    ("Full Fine-tuning", "resnet18", "ResNet18 (2015)", True),
    ("Full Fine-tuning", "densenet", "DenseNet121 (2017)", True),
    ("Full Fine-tuning", "mobilenetv2", "MobileNetV2 (2018)", True),
    ("Full Fine-tuning", "efficientnet", "EfficientNet-B0 (2019)", False),
    ("PEFT", "vpt", "VPT (2022)", False),
    ("PEFT", "adaptformer", "AdaptFormer (2022)", False),
    ("PEFT", "convpass", "ConvPass (2022)", False),
    ("PEFT", "dvpt", "DVPT (2025)", False),
    ("PEFT", "evp", "EVP (2023)", False),
    ("PEFT", "lora", "ViT-LoRA (2023)", False),
    ("PEFT", "ssf", "SSF (2022)", False),
    ("PEFT", "eviko_v3", "Ours (Old / EViKO-v3)", True),
    ("PEFT", "densetransformer", "Ours (New / DenseTransformer)", True),
    ("PEFT", "denseswin2", "Ours (DenseSwin2)", False),
]

BRIDGE_RUNS = [
    ("bridge_b1_bus_predrop", "B1 — bus before dropout"),
    ("bridge_b2_activation_v4", "B2 — + v4 activation placement"),
    ("bridge_b3_multiscale", "B3 — + multi-scale Conv3D"),
    ("bridge_b4_patchonly", "B4 — + patch-only dense bus"),
    ("bridge_b5_single_down", "B5 — + single down-projection"),
    ("bridge_b6_weighted_sum", "B6 — + learned weighted-sum bus"),
    ("bridge_b7_dropout01", "B7 — + adapter dropout 0.1"),
    ("bridge_b8_uniform_mean", "B8 — + v4 uniform/mean patch inflation"),
]

V3_TARGETED_RUNS = [
    ("v3_ordinal", "DenseTransformer-v3 + ordinal loss"),
    ("v3_davpt", "DenseTransformer-v3 + DA-VPT"),
    ("v3_prebus_noshare", "DenseTransformer-v3 + prebus noshare"),
    ("v3_ordinal_davpt", "DenseTransformer-v3 + ordinal + DA-VPT"),
    ("v3_ordinal_prebus_noshare", "DenseTransformer-v3 + ordinal + prebus noshare"),
    ("v3_prebus_noshare_ml", "DenseTransformer-v3 + prebus noshare + ML"),
    (
        "v3_ordinal_prebus_noshare_ml",
        "DenseTransformer-v3 + ordinal + prebus noshare + ML",
    ),
    ("v3_control_focal", "DenseTransformer-v3 focal control (current source)"),
    ("v3_ce_control", "DenseTransformer-v3 CE control"),
    ("v3_focal_ord01", "DenseTransformer-v3 focal + ordinal penalty 0.1"),
    ("v3_focal_ord025", "DenseTransformer-v3 focal + ordinal penalty 0.25"),
    ("v3_3dino_focal", "v4-core concat + 3DINO focal (not a pure v3 backbone swap)"),
    ("v3_3dino_ordinal", "v4-core concat + 3DINO ordinal (not a pure v3 backbone swap)"),
]


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def read_text(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def active_commands() -> str:
    commands: list[str] = []
    proc = Path("/proc")
    try:
        entries = list(proc.iterdir())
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


def fmt_number(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"{int(value):,}".replace(",", ".")


def fmt_percent(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"{100 * value:.2f}"


def fmt_size(value: Any, unit: str) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"{value:.2f} {unit}"


def bold_if_best(text: str, value: Any, best: Any) -> str:
    if isinstance(value, (int, float)) and isinstance(best, (int, float)) and value == best:
        return f"**{text}**"
    return text


CHECKPOINTS = (
    ("best_acc", "best_acc.pt", "test_best_acc", "Best validation Accuracy"),
    ("best_kappa", "best_kappa.pt", "test_best_kappa", "Best validation Kappa"),
)


def metrics_for_checkpoint(metrics: dict[str, Any], checkpoint_tag: str) -> dict[str, Any]:
    """Return one fixed checkpoint's metrics without cross-checkpoint selection."""
    spec = next(item for item in CHECKPOINTS if item[0] == checkpoint_tag)
    nested = metrics.get(spec[2])
    if checkpoint_tag == "best_acc":
        # Legacy top-level full evaluation is best_acc. Merge the newer nested
        # value over it so older runs retain detailed metrics until backfill.
        fallback = metrics.get("test")
        if not isinstance(fallback, dict):
            fallback = metrics
        result = dict(fallback) if isinstance(fallback, dict) else {}
        if isinstance(nested, dict):
            result.update(nested)
        return result
    return nested if isinstance(nested, dict) else {}


def last_epoch(log_text: str) -> int | None:
    epochs = [int(x) for x in re.findall(r"\[E(\d+)\].*?train", log_text)]
    return max(epochs) if epochs else None


def v4_peak_alloc(log_text: str) -> float | None:
    # Example: [PGM] peak VRAM: 8.51 GB reserved (7.83 alloc)
    hits = re.findall(
        r"peak VRAM:\s*[0-9.]+\s*GB reserved\s*\(([0-9.]+)\s*alloc\)",
        log_text,
    )
    return float(hits[-1]) if hits else None


def status_for(run: Run, metrics_path: Path, commands: str, log_text: str) -> str:
    # A completed run may later be resumed from last.pt.  Prefer the live
    # process over a stale test_metrics.json left by the earlier evaluation.
    if str(run.out_dir) in commands:
        epoch = last_epoch(log_text)
        return f"🔄 RUNNING (E{epoch})" if epoch else "🔄 RUNNING"
    if metrics_path.is_file():
        return "✅ DONE"
    if re.search(r"(?:^|\n).*FAIL.*" + re.escape(run.name), log_text, re.I):
        reason = " — OOM/NVML" if "NVML_SUCCESS" in log_text or "out of memory" in log_text.lower() else ""
        return f"❌ FAILED{reason}"
    return "⏳ PENDING"


def values(run: Run, commands: str, checkpoint_tag: str) -> dict[str, Any]:
    if run.kind == "baseline":
        metrics_path = run.out_dir / "test_evaluation/test_metrics.json"
    elif run.kind == "davpt_auto":
        # DenseTransformer-v3 and eviko_conv use different artifact layouts;
        # infer the layout from the run directory without requiring a backbone
        # choice in the live-table generator.
        metrics_path = (
            run.out_dir / "test_evaluation/test_metrics.json"
            if (run.out_dir / "test_evaluation").is_dir()
            else run.out_dir / "test_metrics.json"
        )
    else:
        metrics_path = run.out_dir / "test_metrics.json"
    metrics = read_json(metrics_path)
    meta = read_json(run.out_dir / "meta.json")
    log_text = read_text(run.log)

    checkpoint = next(item[1] for item in CHECKPOINTS if item[0] == checkpoint_tag)
    checkpoint_weight = run.out_dir / checkpoint
    artifact_dir = run.out_dir / "test_evaluation" / checkpoint_tag
    full_artifacts = all((artifact_dir / name).is_file() for name in (
        "test_metrics.json", "confusion.png", "per_class.csv", "predictions.npz",
        "checkpoint_manifest.json",
    ))
    primary = (
        read_json(artifact_dir / "test_metrics.json")
        if full_artifacts
        else metrics_for_checkpoint(metrics, checkpoint_tag)
    )
    if run.kind == "baseline" or (
        run.kind == "davpt_auto" and (run.out_dir / "test_evaluation").is_dir()
    ):
        trainable = meta.get("trainable_params")
        storage_mb = meta.get("storage_mb")
        peak = (meta.get("peak_vram") or {}).get("alloc_gb")
    else:
        trainable = meta.get("trainable")
        best = run.out_dir / "best.pt"
        storage_mb = best.stat().st_size / 1024**2 if best.is_file() else None
        peak = v4_peak_alloc(log_text)

    return {
        "accuracy": primary.get("accuracy") if isinstance(primary, dict) else None,
        "kappa": primary.get("kappa") if isinstance(primary, dict) else None,
        "auc_macro": primary.get("auc_macro") if isinstance(primary, dict) else None,
        "trainable": trainable,
        "storage_mb": storage_mb,
        "peak_gb": peak,
        "status": (
            f"⚠️ INVALID — {run.invalid_reason}"
            if run.invalid_reason
            else status_for(run, metrics_path, commands, log_text)
        ),
        "checkpoint": checkpoint if checkpoint_weight.is_file() else "—",
        "full_eval": "✅ FULL" if full_artifacts else ("⏳ PENDING" if checkpoint_weight.is_file() else "—"),
        "valid_for_comparison": not bool(run.invalid_reason) and not run.exclude_from_best,
    }


def planned_runs() -> list[Run]:
    base = RUN_ROOT / "baselines"
    runs = [
        Run(method, name, label, base / name, base / f"{name}.log", "baseline", highlight)
        for method, name, label, highlight in BASELINES
    ]

    bridge = RUN_ROOT / "bridge_v3_to_v4"
    runs.extend(
        Run(
            "Bridge v3→v4",
            name,
            label,
            bridge / name,
            bridge / f"{name}.log",
            "baseline",
        )
        for name, label in BRIDGE_RUNS
    )

    targeted = RUN_ROOT / "v3_targeted_ablation"
    runs.extend(
        Run(
            "v3 targeted ablation",
            name,
            label,
            targeted / name,
            targeted / f"{name}.log",
            ("davpt_auto" if name.startswith("v3_3dino_") else "baseline"),
            True,
            (
                "ran on v4-core; requested experiment was pure v3 backbone swap"
                if name.startswith("v3_3dino_")
                else ""
            ),
        )
        for name, label in V3_TARGETED_RUNS
    )

    repro = RUN_ROOT / "repro_concurrency"
    for name, label in (
        ("dual_a", "DenseTransformer repro — concurrent A, fresh E1→E15"),
        ("dual_b", "DenseTransformer repro — concurrent B, fresh E1→E15"),
        ("solo", "DenseTransformer repro — solo session (E15)"),
    ):
        runs.append(
            Run("Reproducibility", name, label, repro / name, repro / f"{name}.log", "baseline", True)
        )

    swap = RUN_ROOT / "v3_backbone_swap"
    for name, label in (
        ("v3legacy_3dino_focal", "DenseTransformer-v3 legacy + native 3DINO — focal"),
        (
            "v3legacy_3dino_focal_ord01",
            "DenseTransformer-v3 legacy + native 3DINO — focal + ordinal penalty 0.1",
        ),
    ):
        runs.append(
            Run("Backbone swap", name, label, swap / name, swap / f"{name}.log", "baseline", True)
        )

    ordinal_heads = RUN_ROOT / "ordinal_heads"
    for name, label in (
        (
            "densetransformer_coral",
            "DenseTransformer-v3 — CORAL ordered-threshold head",
        ),
        (
            "densetransformer_corn",
            "DenseTransformer-v3 — CORN conditional ordinal head",
        ),
    ):
        runs.append(
            Run(
                "Ordinal formulation",
                name,
                label,
                ordinal_heads / name,
                ordinal_heads / f"{name}.log",
                "baseline",
                True,
                "abandoned by user at E28; validation accuracy was not competitive",
            )
        )

    decision4 = RUN_ROOT / "v3_3dino_decision4"
    for name, label in (
        (
            "dino_v3_c24_ordce",
            "3DINO + v3 legacy — concat W24 + ordinal-CE",
        ),
        (
            "dino_v3_w24_ordce",
            "3DINO + v3 legacy — weighted W24 + ordinal-CE",
        ),
        (
            "dino_v3_w24_focal",
            "3DINO + v3 legacy — weighted W24 + focal",
        ),
        (
            "dino_v3_c12_ordce",
            "3DINO + v3 legacy — concat W12 + ordinal-CE",
        ),
    ):
        runs.append(
            Run(
                "3DINO decision-4",
                name,
                label,
                decision4 / name,
                decision4 / f"{name}.log",
                "baseline",
                True,
            )
        )

    eviko = RUN_ROOT / "eviko_v4"
    runs.append(
        Run(
            "EViKO v4",
            "v4x_vpt_raw_ml",
            "EViKO-v4 VPT raw + ML (3DINO)",
            eviko / "v4x_vpt_raw_ml",
            eviko / "v4x_vpt_raw_ml.log",
            "v4",
            True,
        )
    )

    imagenet = RUN_ROOT / "imagenet_v4"
    for name, label in (
        ("v4_vitb_full_weighted_sum", "EViKO-v4 ViT-B — weighted sum"),
        ("v4_vitb_full_concat", "EViKO-v4 ViT-B — concat"),
    ):
        runs.append(Run("EViKO v4", name, label, imagenet / name, imagenet / f"{name}.log", "v4", True))

    parallel = RUN_ROOT / "parallel_v4"
    discovered: set[str] = set()
    if parallel.is_dir():
        discovered.update(p.name for p in parallel.iterdir() if p.is_dir())
        discovered.update(p.stem for p in parallel.glob("*.log"))
    for name in sorted(discovered):
        runs.append(
            Run("EViKO v4", name, f"EViKO-v4 / {name}", parallel / name, parallel / f"{name}.log", "v4")
        )

    # Eight-run DA-VPT decision matrix.  The runner is intentionally
    # backbone-conditional; discover whichever base/loss directory exists and
    # infer baseline-vs-v4 artifact layout in values().
    davpt = RUN_ROOT / "davpt_decision"
    if davpt.is_dir():
        for base_dir in sorted(p for p in davpt.iterdir() if p.is_dir()):
            for out_dir in sorted(p for p in base_dir.iterdir() if p.is_dir()):
                name = out_dir.name
                label = f"{base_dir.name}/{out_dir.name}"
                runs.append(
                    Run(
                        "DA-VPT decision",
                        name,
                        f"DA-VPT / {label}",
                        out_dir,
                        out_dir.with_suffix(".log"),
                        "davpt_auto",
                        True,
                    )
                )

    # Native-3DINO + exact v3-legacy W24 gated DA-VPT sweep. Runs are
    # discovered so every completed gate is added automatically without
    # editing this updater. The final split-weight B8 probe is displayed like
    # the other B8 runs but does not feed back into architecture selection.
    davpt_w24 = RUN_ROOT / "davpt_3dino_w24" / "runs"
    if davpt_w24.is_dir():
        for out_dir in sorted(p for p in davpt_w24.iterdir() if p.is_dir()):
            name = out_dir.name
            is_split_probe = name == "H1_final_winner_beta100_lambda020"
            label = f"3DINO W24 DA-VPT / {name}"
            if is_split_probe:
                label += " (beta=.10, lambda=.02)"
            runs.append(
                Run(
                    "3DINO W24 DA-VPT",
                    name,
                    label,
                    out_dir,
                    davpt_w24 / f"{name}.launch.log",
                    "baseline",
                    True,
                    "",
                    False,
                )
            )
    return runs


def main() -> None:
    commands = active_commands()
    runs = planned_runs()
    tables = {
        checkpoint_tag: [(run, values(run, commands, checkpoint_tag)) for run in runs]
        for checkpoint_tag, _, _, _ in CHECKPOINTS
    }
    status_rows = tables["best_acc"]
    done = sum(row[1]["status"].startswith("✅") for row in status_rows)
    running = sum(row[1]["status"].startswith("🔄") for row in status_rows)
    failed = sum(row[1]["status"].startswith("❌") for row in status_rows)
    pending = sum(row[1]["status"].startswith("⏳") for row in status_rows)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "# Tiến độ thực nghiệm trên server hungph",
        "",
        f"> Tự động cập nhật: **{now}** · Protocol: batch 8 thật, BF16 AMP, NW8, seed 42, 30 epochs.",
        "> Kết quả được tách cố định theo checkpoint; không chọn checkpoint bằng metric test.",
        "> Kappa được hiển thị theo phần trăm như slide tham chiếu.",
        "> Run `H1_final_winner_beta100_lambda020` giữ batch 8, copy kiến trúc thắng giữa G2/G4 "
        "và chỉ đổi `ml_beta=.10`, `ml_lambda=.02`; run này không tham gia chọn kiến trúc.",
        "",
        f"**Tổng quan:** ✅ {done} hoàn tất · 🔄 {running} đang chạy · ❌ {failed} lỗi · ⏳ {pending} chờ.",
    ]

    for table_index, (checkpoint_tag, checkpoint_name, _, title) in enumerate(CHECKPOINTS, 1):
        rows = tables[checkpoint_tag]
        done_rows = [
            row for _, row in rows
            if row["status"].startswith("✅") and row.get("valid_for_comparison", True)
        ]
        best = {
            "accuracy": max((r["accuracy"] for r in done_rows if isinstance(r["accuracy"], (int, float))), default=None),
            "kappa": max((r["kappa"] for r in done_rows if isinstance(r["kappa"], (int, float))), default=None),
            "auc_macro": max((r["auc_macro"] for r in done_rows if isinstance(r["auc_macro"], (int, float))), default=None),
            "trainable": min((r["trainable"] for r in done_rows if isinstance(r["trainable"], (int, float))), default=None),
            "storage_mb": min((r["storage_mb"] for r in done_rows if isinstance(r["storage_mb"], (int, float))), default=None),
            "peak_gb": min((r["peak_gb"] for r in done_rows if isinstance(r["peak_gb"], (int, float))), default=None),
        }
        lines += [
            "",
            f"## Bảng {table_index} — {title} (`{checkpoint_name}`)",
            "",
            "| Method | Model | Accuracy ↑ | Kappa ↑ | Macro AUC ↑ | TrainableParams ↓ | Storage size ↓ | Peak GPU memory ↓ | Run status | Full test artifacts |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for run, row in rows:
            label = f"**{run.label}**" if run.highlight else run.label
            accuracy = fmt_size(100 * row["accuracy"], "%") if isinstance(row["accuracy"], (int, float)) else "—"
            kappa = fmt_size(100 * row["kappa"], "%") if isinstance(row["kappa"], (int, float)) else "—"
            auc_macro = fmt_size(100 * row["auc_macro"], "%") if isinstance(row["auc_macro"], (int, float)) else "—"
            params = fmt_number(row["trainable"])
            storage = fmt_size(row["storage_mb"], "MB")
            peak = fmt_size(row["peak_gb"], "GB")
            lines.append(
                "| {method} | {label} | {acc} | {kappa} | {auc} | {params} | {storage} | {peak} | {status} | {full_eval} |".format(
                    method=run.method,
                    label=label,
                    acc=bold_if_best(accuracy, row["accuracy"], best["accuracy"]),
                    kappa=bold_if_best(kappa, row["kappa"], best["kappa"]),
                    auc=bold_if_best(auc_macro, row["auc_macro"], best["auc_macro"]),
                    params=bold_if_best(params, row["trainable"], best["trainable"]),
                    storage=bold_if_best(storage, row["storage_mb"], best["storage_mb"]),
                    peak=bold_if_best(peak, row["peak_gb"], best["peak_gb"]),
                    status=row["status"],
                    full_eval=row["full_eval"],
                )
            )

    lines += [
        "",
        "## Ghi chú vận hành",
        "",
        "- `Peak GPU memory` dùng peak allocated để cùng cách trình bày với slide cũ; reserved có thể cao hơn.",
        "- Hai bảng cố định lần lượt dùng `best_acc.pt` và `best_kappa.pt`; metric giữa hai checkpoint không bị trộn.",
        "- `FULL` nghĩa là checkpoint đã có metrics đầy đủ, predictions, per-class CSV và confusion matrix riêng.",
        "- Số in đậm là tốt nhất trong các run `DONE`: Accuracy/Kappa/Macro AUC cao nhất; Params/Storage/Peak GPU thấp nhất.",
        "- Swin hiện được ghi nhận lỗi OOM/NVML; scheduler không coi đây là kết quả hoàn tất.",
        "- Các biến thể 3DINO-v4 mới sẽ tự xuất hiện khi scheduler tạo output/log cho chúng.",
        "- File này được sinh bởi `code/update_hungph_results.py`; không sửa số liệu bằng tay.",
        "",
    ]
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    temp = OUT_MD.with_name(f".{OUT_MD.name}.{os.getpid()}.tmp")
    temp.write_text("\n".join(lines))
    os.replace(temp, OUT_MD)

    csv_fields = [
        "method",
        "model",
        "run_name",
        "accuracy_percent",
        "kappa_percent",
        "auc_macro_percent",
        "trainable_params",
        "storage_mb",
        "peak_gpu_memory_gb",
        "status",
        "checkpoint",
        "checkpoint_role",
        "full_evaluation_status",
        "output_dir",
    ]
    temp_csv = OUT_CSV.with_name(f".{OUT_CSV.name}.{os.getpid()}.tmp")
    with temp_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for checkpoint_tag, checkpoint_name, _, _ in CHECKPOINTS:
            for run, row in tables[checkpoint_tag]:
                writer.writerow(
                {
                    "method": run.method,
                    "model": run.label,
                    "run_name": run.name,
                    "accuracy_percent": (
                        f"{100 * row['accuracy']:.6f}"
                        if isinstance(row["accuracy"], (int, float))
                        else ""
                    ),
                    "kappa_percent": (
                        f"{100 * row['kappa']:.6f}"
                        if isinstance(row["kappa"], (int, float))
                        else ""
                    ),
                    "auc_macro_percent": (
                        f"{100 * row['auc_macro']:.6f}"
                        if isinstance(row["auc_macro"], (int, float))
                        else ""
                    ),
                    "trainable_params": (
                        int(row["trainable"])
                        if isinstance(row["trainable"], (int, float))
                        else ""
                    ),
                    "storage_mb": (
                        f"{row['storage_mb']:.6f}"
                        if isinstance(row["storage_mb"], (int, float))
                        else ""
                    ),
                    "peak_gpu_memory_gb": (
                        f"{row['peak_gb']:.6f}"
                        if isinstance(row["peak_gb"], (int, float))
                        else ""
                    ),
                    "status": row["status"],
                    "checkpoint": checkpoint_name,
                    "checkpoint_role": checkpoint_tag,
                    "full_evaluation_status": row["full_eval"],
                    "output_dir": str(run.out_dir),
                }
                )
    os.replace(temp_csv, OUT_CSV)


if __name__ == "__main__":
    main()

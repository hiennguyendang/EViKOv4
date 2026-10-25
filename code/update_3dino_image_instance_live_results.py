#!/usr/bin/env python3
"""Refresh the live result block for the nine-run native-3DINO ablation."""
from __future__ import annotations

import fcntl
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get(
    "EVK_IMAGE_INSTANCE_OUTPUT_ROOT",
    ROOT / "output/3dino_image_instance_r1_seed42",
))
LIVE_MD = Path(os.environ.get(
    "EVK_LIVE_RESULTS_MD", ROOT / "docs/now/HUNGPH_LIVE_RESULTS_20GB.md"
))
BEGIN = "<!-- BEGIN 3DINO IMAGE INSTANCE R1 RESULTS -->"
END = "<!-- END 3DINO IMAGE INSTANCE R1 RESULTS -->"
QUEUE_SCRIPT = "run_3dino_image_instance_ablation.sh"

RUNS = (
    ("A", "DenseBus concat + hybrid vanilla DVPT",
     "3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed42"),
    ("A", "DenseBus weighted-sum + hybrid vanilla DVPT",
     "3dino_densebus_weightedsum_hybrid_dvpt_vanilla_r1_seed42"),
    ("B", "45 instances, mask, shared head",
     "3dino_no_adapter_davpt_b2_45inst_masked_sharedhead_r1_seed42"),
    ("B", "45 instances, no mask, shared head",
     "3dino_no_adapter_davpt_b2_45inst_nomask_sharedhead_r1_seed42"),
    ("B", "45 instances, mask, CLS head",
     "3dino_no_adapter_davpt_b2_45inst_masked_nohead_r1_seed42"),
    ("B", "45 instances, no mask, CLS head",
     "3dino_no_adapter_davpt_b2_45inst_nomask_nohead_r1_seed42"),
    ("C", "0 instances, mask, reduced shared head",
     "3dino_no_adapter_davpt_b2_0inst_masked_reducedhead_r1_seed42"),
    ("C", "0 instances, no mask, reduced shared head",
     "3dino_no_adapter_davpt_b2_0inst_nomask_reducedhead_r1_seed42"),
    ("C", "0 instances, mask, CLS head",
     "3dino_no_adapter_davpt_b2_0inst_masked_nohead_r1_seed42"),
)


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def snapshot() -> list[tuple[int, bytes, int]]:
    result = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ")
            status = (proc / "status").read_text()
        except OSError:
            continue
        match = re.search(r"^PPid:\s+(\d+)$", status, re.MULTILINE)
        result.append((int(proc.name), cmd, int(match.group(1)) if match else 0))
    return result


def log_metrics(path: Path) -> tuple[int | None, int | None, float | None, float | None]:
    try:
        text = (path / "training_log.txt").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None, None, None, None
    matches = list(re.finditer(
        r"\[(?:E)?(\d+)\] train \S+/\S+ val \S+/([0-9.]+) qwk ([0-9.]+)", text
    ))
    batches = list(re.finditer(r"train batch0 E(\d+)", text))
    current_epoch = int(batches[-1].group(1)) if batches else None
    if not matches:
        return current_epoch, None, None, None
    best = max(matches, key=lambda match: float(match.group(2)))
    return current_epoch, int(best.group(1)), float(best.group(2)), float(best.group(3))


def selected_test_metrics(path: Path) -> dict[str, Any]:
    doc = read_json(path / "test_evaluation" / "test_metrics.json")
    result = doc.get("test_best_acc")
    return result if isinstance(result, dict) else {}


def full_test_bundle(path: Path) -> bool:
    evaluation = path / "test_evaluation"
    if not (evaluation / "test_metrics.json").is_file():
        return False
    if not (evaluation / "predictions.npz").is_file():
        return False
    names = {item.name for item in evaluation.iterdir() if item.is_file()}
    confusion = any(n == "confusion.png" or n.endswith("_confusion.png") for n in names)
    per_class = any(n == "per_class.csv" or n.endswith("_per_class.csv") for n in names)
    return confusion and per_class and (path / "training_curves.png").is_file()


def fmt_pct(value: Any) -> str:
    return f"{100 * float(value):.2f}%" if isinstance(value, (int, float)) else "—"


def fmt_count(value: Any) -> str:
    return f"{int(value):,}".replace(",", ".") if isinstance(value, (int, float)) else "—"


def run_record(name: str, processes: list[tuple[int, bytes, int]], queued: bool) -> dict[str, Any]:
    path = OUTPUT_ROOT / name
    active = any(
        b"densetransformer_3dino.train" in cmd and str(path).encode() in cmd
        for _, cmd, _ in processes
    )
    try:
        rc = int((path / "return_code.txt").read_text().strip())
    except (OSError, ValueError):
        rc = None
    meta = read_json(path / "meta.json")
    epoch, best_epoch, val_acc, val_qwk = log_metrics(path)
    tests = selected_test_metrics(path)
    bundle = full_test_bundle(path)
    complete = (
        rc == 0
        and (path / "run_manifest.json").is_file()
        and (path / "meta.json").is_file()
        and (path / "best_acc.pt").is_file()
        and bundle
    )
    if active:
        status = f"RUNNING E{epoch or '?'} / 30"
    elif rc not in (None, 0):
        status = f"FAILED rc={rc}"
    elif complete:
        status = "DONE"
    elif rc == 0:
        status = "QUEUE FINISHED; ARTIFACTS INCOMPLETE"
    elif tests:
        status = "TEST METRICS PRESENT; AUDIT INCOMPLETE"
    elif path.exists() and queued:
        status = "PREPARING"
    elif path.exists():
        status = "PARTIAL / STOPPED"
    else:
        status = "QUEUED" if queued else "NOT STARTED"
    peak = meta.get("peak_vram", {})
    if not isinstance(peak, dict):
        peak = {}
    return {
        "status": status, "epoch": epoch, "best_epoch": best_epoch,
        "val_acc": val_acc, "val_qwk": val_qwk,
        "test": tests,
        "params": meta.get("trainable_params", meta.get("trainable_parameters")),
        "peak": peak.get("allocated_gb", peak.get("alloc_gb")),
        "manifest": (path / "run_manifest.json").is_file(),
        "meta": (path / "meta.json").is_file(),
        "checkpoint": (path / "best_acc.pt").is_file(),
        "bundle": bundle, "rc": rc,
    }


def managed_block(processes: list[tuple[int, bytes, int]]) -> str:
    queue_script = Path(QUEUE_SCRIPT).name.encode()
    controller_script = Path(
        os.environ.get("EVK_IMAGE_INSTANCE_CONTROLLER_SCRIPT", "")
    ).name.encode()
    queue_active = any(
        queue_script in cmd or (controller_script and controller_script in cmd)
        for _, cmd, _ in processes
    )
    records = [run_record(name, processes, queue_active) for _, _, name in RUNS]
    running = sum(item["status"].startswith("RUNNING") for item in records)
    waiting = sum(item["status"] == "QUEUED" for item in records)
    done = sum(item["status"] == "DONE" for item in records)
    needs_review = len(records) - running - waiting - done
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    rows, audit = [], []
    for (family, label, name), item in zip(RUNS, records):
        peak = f"{float(item['peak']):.2f} GiB" if isinstance(item["peak"], (int, float)) else "—"
        rows.append(
            f"| {family} | {label} | {item['status']} | {fmt_pct(item['val_acc'])} | "
            f"{fmt_pct(item['val_qwk'])} | {fmt_pct(item['test'].get('accuracy'))} | "
            f"{fmt_pct(item['test'].get('kappa'))} | {fmt_pct(item['test'].get('auc_macro'))} | "
            f"{fmt_count(item['params'])} | {peak} |"
        )
        audit.append(
            f"| {label} | {name} | "
            f"{'✓' if item['manifest'] else '—'} / {'✓' if item['meta'] else '—'} | "
            f"{'✓' if item['checkpoint'] else '—'} | "
            f"{'✓' if item['bundle'] else ('metrics only' if item['test'] else '—')} | "
            f"{item['rc'] if item['rc'] is not None else '—'} |"
        )

    lines = [
        BEGIN, "",
        "## 3DINO image-dominant instance ablation (R1, seed 42)", "",
        f"> Tự động cập nhật: **{timestamp}** · Artifact root: {OUTPUT_ROOT} · Queue tuần tự: {'đang chạy' if queue_active else 'đã dừng'}.",
        "> Checkpoint được chọn theo validation Accuracy. Val QWK lấy tại cùng epoch đạt Accuracy cao nhất; test chỉ đọc từ test_best_acc sau khi chọn checkpoint.",
        f"> Tiến độ: {running} đang train · {waiting} đang chờ · {done}/9 đủ artifact · {needs_review} cần theo dõi.", "",
        "| Family | Run | Trạng thái / epoch | Best val Accuracy | Val QWK tại epoch đó | Test Accuracy | Test QWK | Test Macro AUC | Trainable params | Peak GPU allocated |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows, "", "### Kiểm tra artifact từng run", "",
        "DONE yêu cầu return code 0, manifest, metadata, best_acc.pt, test metrics, predictions, confusion matrix, per-class CSV và training curves.", "",
        "| Run | Output folder | Manifest / meta | best_acc | Full test bundle | Return code |",
        "|---|---|---|---|---|---:|", *audit, "", END,
    ]
    return "\n".join(lines)


def main() -> None:
    LIVE_MD.parent.mkdir(parents=True, exist_ok=True)
    lock_path = LIVE_MD.with_name(f".{LIVE_MD.name}.image_instance.lock")
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        existing = LIVE_MD.read_text(encoding="utf-8") if LIVE_MD.is_file() else ""
        if existing.count(BEGIN) > 1 or existing.count(END) > 1:
            raise RuntimeError("duplicate image-instance result markers")
        block = managed_block(snapshot())
        if BEGIN in existing or END in existing:
            if existing.count(BEGIN) != 1 or existing.count(END) != 1:
                raise RuntimeError("malformed image-instance result markers")
            before, rest = existing.split(BEGIN, 1)
            _, after = rest.split(END, 1)
            updated = before.rstrip() + "\n\n" + block + after
        else:
            updated = existing.rstrip() + "\n\n" + block + "\n"
        temporary = LIVE_MD.with_name(f".{LIVE_MD.name}.{os.getpid()}.tmp")
        temporary.write_text(updated, encoding="utf-8")
        os.replace(temporary, LIVE_MD)
    print(f"updated {LIVE_MD}")


if __name__ == "__main__":
    main()

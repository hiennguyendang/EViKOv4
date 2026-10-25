#!/usr/bin/env python3
"""Publish live status and test metrics for the DenseBus follow-up queue."""

from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
import re
import statistics
import tempfile
import time
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path("/network-volume/EViKO")
OUT = ROOT / "output/3dino_image_densebus_followup_r1"
DOC = ROOT / "docs/now/HUNGPH_LIVE_RESULTS_20GB.md"
LOCK = OUT / "results_watcher.lock"
LOG = OUT / "results_watcher.log"
START = "<!-- BEGIN 3DINO DENSEBUS FOLLOW-UP R1 LIVE RESULTS -->"
END = "<!-- END 3DINO DENSEBUS FOLLOW-UP R1 LIVE RESULTS -->"
TZ = ZoneInfo("Asia/Bangkok")

JOBS = [
    (1, 42, "3dino_densebus_weightedsum_davpt_b2_0inst_nomask_reducedhead_winner_r1_seed42"),
    (2, 42, "3dino_densebus_weightedsum_davpt_b2_0inst_masked_clshead_second_winner_r1_seed42"),
    (3, 43, "3dino_densebus_weighted_sum_hybrid_dvpt_vanilla_r1_seed43"),
    (3, 44, "3dino_densebus_weighted_sum_hybrid_dvpt_vanilla_r1_seed44"),
    (3, 45, "3dino_densebus_weighted_sum_hybrid_dvpt_vanilla_r1_seed45"),
    (3, 46, "3dino_densebus_weighted_sum_hybrid_dvpt_vanilla_r1_seed46"),
    (4, 43, "3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed43"),
    (4, 44, "3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed44"),
    (4, 45, "3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed45"),
    (4, 46, "3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed46"),
]

HYBRID_GROUPS = [
    (
        "DenseBus weighted-sum + hybrid vanilla DVPT",
        "weighted_sum",
        ROOT / "output/3dino_image_instance_r1_seed42/3dino_densebus_weightedsum_hybrid_dvpt_vanilla_r1_seed42",
    ),
    (
        "DenseBus concat + hybrid vanilla DVPT",
        "concat",
        ROOT / "output/3dino_image_instance_r1_seed42/3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed42",
    ),
]


def now() -> dt.datetime:
    return dt.datetime.now(TZ)


def controller_alive() -> bool:
    proc_root = Path("/proc")
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            args = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if str(ROOT / "code/run_3dino_image_densebus_followup.py") in args:
            return True
    return False


def trainer_alive(run_dir: Path) -> bool:
    expected = str(run_dir)
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes().split(b"\0")
            args = [item.decode(errors="replace") for item in raw if item]
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if "densetransformer_3dino.train" in args and "--out_dir" in args:
            try:
                if args[args.index("--out_dir") + 1] == expected:
                    return True
            except IndexError:
                pass
    return False


def run_metrics(run_dir: Path) -> dict | None:
    metric_path = run_dir / "test_evaluation/test_metrics.json"
    rc_path = run_dir / "return_code.txt"
    if not metric_path.is_file() or not rc_path.is_file() or rc_path.read_text().strip() != "0":
        return None
    try:
        return json.loads(metric_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def run_resources(run_dir: Path) -> tuple[int | None, float | None]:
    log_path = run_dir / "training_log.txt"
    if not log_path.is_file():
        return None, None
    try:
        log_text = log_path.read_text(errors="replace")
    except OSError:
        return None, None
    params = re.findall(r"trainable params:\s*([\d,]+)", log_text, flags=re.IGNORECASE)
    peaks = re.findall(r"peak VRAM:\s*allocated\s*([\d.]+)\s*GB", log_text, flags=re.IGNORECASE)
    param_count = int(params[-1].replace(",", "")) if params else None
    peak_gb = float(peaks[-1]) if peaks else None
    return param_count, peak_gb


def job_row(step: int, seed: int, name: str, controller_running: bool) -> tuple[str, ...]:
    run_dir = OUT / name
    rc_path = run_dir / "return_code.txt"
    metric_path = run_dir / "test_evaluation/test_metrics.json"
    log_path = run_dir / "training_log.txt"
    epoch = "—"
    if log_path.is_file():
        try:
            matches = re.findall(r"\[E(\d+)\]\s+train", log_path.read_text(errors="replace"))
            if matches:
                epoch = f"E{max(map(int, matches))}/30"
        except OSError:
            pass

    accuracy = qwk = auc = f1 = "—"
    if rc_path.is_file():
        rc = rc_path.read_text().strip()
        if rc == "0" and metric_path.is_file():
            try:
                metrics = json.loads(metric_path.read_text())
                accuracy = f"{100 * float(metrics['accuracy']):.2f}%"
                qwk = f"{float(metrics['kappa']):.4f}"
                auc = f"{100 * float(metrics['auc_macro']):.2f}%"
                f1 = f"{100 * float(metrics['f1_macro']):.2f}%"
                state = "DONE"
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                state = "METRICS ERROR"
        elif rc and rc != "0":
            state = f"FAILED (rc {rc})"
        else:
            state = "FINALIZING"
    elif trainer_alive(run_dir):
        state = f"RUNNING {epoch}" if epoch != "—" else "RUNNING"
    elif run_dir.exists() and any(run_dir.iterdir()):
        state = "INTERRUPTED" if controller_running else "INCOMPLETE"
    else:
        state = "QUEUED" if controller_running else "NOT STARTED"
    params, peak_gb = run_resources(run_dir)
    params_text = f"{params:,}" if params is not None else "—"
    peak_text = f"{peak_gb:.2f} GB" if peak_gb is not None else "—"
    return str(step), str(seed), name, state, accuracy, qwk, auc, f1, params_text, peak_text


def hybrid_run_dir(mix: str, seed: int) -> Path:
    if seed == 42:
        return next(base for _, group_mix, base in HYBRID_GROUPS if group_mix == mix)
    return OUT / f"3dino_densebus_{mix}_hybrid_dvpt_vanilla_r1_seed{seed}"


def summary_value(values: list[float], percentage: bool, decimals: int = 2) -> str:
    if not values:
        return "—"
    mean = statistics.mean(values)
    if len(values) == 1:
        value = f"{100 * mean:.{decimals}f}%" if percentage else f"{mean:.{decimals}f}"
        return f"{value} (SD n/a)"
    sd = statistics.stdev(values)
    if percentage:
        return f"{100 * mean:.{decimals}f} ± {100 * sd:.{decimals}f} pp"
    return f"{mean:.{decimals}f} ± {sd:.{decimals}f}"


def aggregate_rows() -> list[str]:
    lines = []
    metrics = [
        ("accuracy", True, 2),
        ("kappa", False, 4),
        ("auc_macro", True, 2),
        ("f1_macro", True, 2),
    ]
    for label, mix, _ in HYBRID_GROUPS:
        artifacts = [(seed, hybrid_run_dir(mix, seed)) for seed in range(42, 47)]
        completed = [(seed, path, run_metrics(path)) for seed, path in artifacts]
        completed = [(seed, path, values) for seed, path, values in completed if values is not None]
        n = len(completed)
        seed_text = ", ".join(str(seed) for seed, _, _ in completed) or "—"
        seed_text += f" ({n}/5)"

        values_by_metric = {
            key: [float(values[key]) for _, _, values in completed if key in values]
            for key, _, _ in metrics
        }
        resource_rows = [(path, *run_resources(path)) for _, path in artifacts]
        params = [param for _, param, _ in resource_rows if param is not None]
        peaks = [peak for _, _, peak in resource_rows if peak is not None]
        if params and len(set(params)) == 1:
            param_text = f"{params[0]:,}"
        elif params:
            param_text = f"{statistics.mean(params):,.0f} ± {statistics.stdev(params):,.0f}" if len(params) > 1 else f"{params[0]:,}"
        else:
            param_text = "—"
        peak_text = summary_value(peaks, percentage=False, decimals=2)
        if peaks:
            peak_text += f" GB (n={len(peaks)}/5)"

        rendered_metrics = [summary_value(values_by_metric[key], percentage, decimals) for key, percentage, decimals in metrics]
        lines.append(
            f"| {label} | {seed_text} | {rendered_metrics[0]} | {rendered_metrics[1]} | "
            f"{rendered_metrics[2]} | {rendered_metrics[3]} | {param_text} (n={len(params)}/5) | {peak_text} |"
        )
    return lines


def render(controller_running: bool) -> str:
    rows = [job_row(*job, controller_running) for job in JOBS]
    counts = {key: sum(row[3].startswith(key) for row in rows) for key in ("DONE", "RUNNING", "QUEUED", "FAILED")}
    lines = [
        START,
        "## DenseBus × image-dominant follow-up (R1)",
        "",
        f"> Cập nhật: **{now():%Y-%m-%d %H:%M:%S ICT}** · Queue controller: **{'RUNNING' if controller_running else 'STOPPED'}** · {counts['DONE']}/10 hoàn tất.",
        "> Test metrics, trainable parameters và peak VRAM allocated được lấy từ artifact của từng run. SD là độ lệch chuẩn mẫu.",
        "",
        "### Kết quả từng run",
        "",
        "| Bước | Seed | Run | Trạng thái | Accuracy | QWK | Macro AUC | Macro F1 | Trainable params | Peak VRAM allocated |",
        "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for step, seed, name, state, accuracy, qwk, auc, f1, params, peak in rows:
        lines.append(f"| {step} | {seed} | `{name}` | {state} | {accuracy} | {qwk} | {auc} | {f1} | {params} | {peak} |")
    lines.extend([
        "",
        "### Mean ± SD mẫu theo cấu hình, seed 42–46",
        "",
        "> Các giá trị được cập nhật tăng dần; `n/5` cho biết số seed đã có artifact test hoặc số lần đo tài nguyên. Accuracy, AUC và F1 dùng percentage points cho SD.",
        "",
        "| Cấu hình | Seed đã có | Test Accuracy | Test QWK | Test Macro AUC | Test Macro F1 | Trainable params | Peak allocated VRAM |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    lines.extend(aggregate_rows())
    lines.extend(["", f"Output: `{OUT}`", END])
    return "\n".join(lines)


def update_doc(block: str) -> None:
    original = DOC.read_text()
    start_at = original.find(START)
    end_at = original.find(END)
    if start_at >= 0 and end_at >= start_at:
        end_at += len(END)
        updated = original[:start_at] + block + original[end_at:]
    else:
        updated = original.rstrip() + "\n\n" + block + "\n"
    fd, temp_name = tempfile.mkstemp(prefix=f".{DOC.name}.", suffix=".tmp", dir=DOC.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(updated)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, DOC)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        with LOG.open("a", buffering=1) as log_file:
            log_file.write(f"[{now().isoformat()}] watcher started pid={os.getpid()}\n")
            while True:
                alive = controller_alive()
                try:
                    update_doc(render(alive))
                    log_file.write(f"[{now().isoformat()}] report refreshed controller={'RUNNING' if alive else 'STOPPED'}\n")
                except Exception as exc:
                    log_file.write(f"[{now().isoformat()}] update error: {type(exc).__name__}: {exc}\n")
                if not alive:
                    log_file.write(f"[{now().isoformat()}] controller stopped; watcher exiting\n")
                    return 0
                time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())

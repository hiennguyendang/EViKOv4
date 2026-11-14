"""Refresh live results for the revised 21-run native 3DINO/ViT-L campaign."""

from __future__ import annotations

import fcntl
import json
import os
import re
import statistics
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(os.environ.get("EVK_ROOT", "/network-volume/evk"))
OUT_ROOT = Path(
    os.environ.get(
        "EVK_20GB_VITL_SWIN_OUTPUT_ROOT",
        ROOT / "output/20gb_vitl_swin_20261030",
    )
)
LIVE_MD = Path(
    os.environ.get(
        "EVK_LIVE_RESULTS_MD", ROOT / "docs/now/HUNGPH_LIVE_RESULTS_20GB.md"
    )
)
BEGIN = "<!-- BEGIN 20GB VITL SWIN CAMPAIGN RESULTS -->"
END = "<!-- END 20GB VITL SWIN CAMPAIGN RESULTS -->"

RUNS = (
    *(('Native 3DINO, no DenseBus + DA-VPT B2', f"3dino_no_densebus_davpt_b2_r1_seed{s}", s, "native_3dino") for s in (42, 43, 44, 45, 46)),
    *(("Native 3DINO, DenseBus concat + DA-VPT A1", f"3dino_densebus_concat_davpt_a1_r1_seed{s}", s, "native_3dino") for s in (42, 43, 44, 45, 46)),
    *(("Native 3DINO, DenseBus weighted-sum + DA-VPT A1", f"3dino_densebus_weighted_sum_davpt_a1_r1_seed{s}", s, "native_3dino") for s in (42, 43, 44, 45, 46)),
    ("ImageNet ViT-L, DenseBus concat", "vitl_densebus_concat_r1_seed42", 42, "vitl"),
    ("ImageNet ViT-L, DenseBus concat + DA-VPT B2", "vitl_densebus_concat_davpt_b2_r1_seed42", 42, "vitl"),
    ("ImageNet ViT-L, DenseBus concat + vanilla DVPT", "vitl_densebus_concat_dvpt_vanilla_r1_seed42", 42, "vitl"),
    ("ImageNet ViT-L, DenseBus weighted-sum", "vitl_densebus_weighted_sum_r1_seed42", 42, "vitl"),
    ("ImageNet ViT-L, DenseBus weighted-sum + DA-VPT B2", "vitl_densebus_weighted_sum_davpt_b2_r1_seed42", 42, "vitl"),
    ("ImageNet ViT-L, DenseBus weighted-sum + vanilla DVPT", "vitl_densebus_weighted_sum_dvpt_vanilla_r1_seed42", 42, "vitl"),
)

EPOCH_RE = re.compile(
    r"\[E(\d+)\] train \S+/\S+ val \S+/([0-9.]+) qwk ([0-9.]+)"
)
PEAK_RE = re.compile(r"peak VRAM: allocated ([0-9.]+) GB \| reserved ([0-9.]+) GB")


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def queue_pid() -> int | None:
    try:
        value = (OUT_ROOT / ".campaign.lock/pid").read_text().strip()
        pid = int(value.removeprefix("pid="))
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def active_run_processes() -> dict[str, int]:
    active: dict[str, int] = {}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if not any(token in cmd for token in (
            "densetransformer_3dino.train",
            "densetransformer.train",
            "denseswin2.stage_train",
        )):
            continue
        for _, name, _, family in RUNS:
            run_path = str(OUT_ROOT / family / name)
            if run_path in cmd:
                active[name] = int(proc.name)
    return active


def run_log_values(run_dir: Path) -> tuple[int | None, float | None, float | None, float | None]:
    parts = []
    for name in ("training_log.txt", "queue.stdout.log"):
        try:
            parts.append((run_dir / name).read_text(encoding="utf-8", errors="replace"))
        except OSError:
            pass
    text = "\n".join(parts)
    epochs = list(EPOCH_RE.finditer(text))
    current_epoch = int(epochs[-1].group(1)) if epochs else None
    best = max(epochs, key=lambda match: float(match.group(2))) if epochs else None
    peaks = list(PEAK_RE.finditer(text))
    peak = float(peaks[-1].group(1)) if peaks else None
    return (
        current_epoch,
        float(best.group(2)) if best else None,
        float(best.group(3)) if best else None,
        peak,
    )


def selected_metrics(run_dir: Path) -> dict[str, Any]:
    doc = read_json(run_dir / "test_evaluation/test_metrics.json")
    selected = doc.get("test_best_acc")
    if not isinstance(selected, dict):
        return {}
    selected = dict(selected)
    # These class-support-weighted metrics are also stored at the top level.
    # Use them only when the flat result is the same Accuracy-selected test.
    top_accuracy = doc.get("accuracy")
    selected_accuracy = selected.get("accuracy")
    same_selection = (
        isinstance(top_accuracy, (int, float))
        and isinstance(selected_accuracy, (int, float))
        and abs(float(top_accuracy) - float(selected_accuracy)) < 1e-12
    )
    if same_selection:
        for key in ("precision_weighted", "recall_weighted", "f1_weighted"):
            value = doc.get(key)
            if isinstance(value, (int, float)):
                selected[key] = value
    return selected


def full_bundle(run_dir: Path) -> bool:
    evaluation = run_dir / "test_evaluation"
    if not (run_dir / "best_acc.pt").is_file():
        return False
    if not (run_dir / "training_curves.png").is_file():
        return False
    if not (evaluation / "test_metrics.json").is_file():
        return False
    if not (evaluation / "predictions.npz").is_file():
        return False
    names = {path.name for path in evaluation.iterdir() if path.is_file()}
    has_confusion = any(name == "confusion.png" or name.endswith("_confusion.png") for name in names)
    has_per_class = any(name == "per_class.csv" or name.endswith("_per_class.csv") for name in names)
    return has_confusion and has_per_class


def fmt_metric(value: Any, percent: bool = True) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"{float(value) * 100:.2f}%" if percent else f"{float(value):.3f}"


def fmt_params(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"{int(value):,}"


def mean_sd(records: list[dict[str, Any]], key: str, percent: bool = True) -> str:
    values = [
        float(record["metrics"][key])
        for record in records
        if isinstance(record["metrics"].get(key), (int, float))
    ]
    if not values:
        return "—"

    scale = 100 if percent else 1
    mean_text = f"{statistics.mean(values) * scale:.2f}" if percent else f"{statistics.mean(values):.3f}"
    if len(values) < 2:
        sd_text = "—"
    elif percent:
        sd_text = f"{statistics.stdev(values) * scale:.2f} pp"
    else:
        sd_text = f"{statistics.stdev(values):.3f}"
    return f"{mean_text} ± {sd_text}"


def multi_seed_summary_rows() -> list[str]:
    groups: dict[tuple[str, str], list[tuple[str, str, int, str]]] = {}
    for run in RUNS:
        groups.setdefault((run[0], run[3]), []).append(run)

    rows = []
    for (label, _family), runs in groups.items():
        if len(runs) < 2:
            continue
        records: list[dict[str, Any]] = []
        params = []
        for _, name, seed, family in runs:
            run_dir = OUT_ROOT / family / name
            run_meta = read_json(run_dir / "meta.json")
            trainable = run_meta.get("trainable_params")
            if isinstance(trainable, (int, float)):
                params.append(int(trainable))
            metrics = selected_metrics(run_dir)
            if metrics:
                records.append({"seed": seed, "metrics": metrics})
        if params and len(set(params)) == 1:
            params_text = fmt_params(params[0])
        elif params:
            params_text = f"mean {fmt_params(sum(params) / len(params))}"
        else:
            params_text = "—"

        rows.append(
            f"| {label} | {len(records)}/{len(runs)} | "
            f"{mean_sd(records, 'accuracy')} | "
            f"{mean_sd(records, 'kappa', False)} | "
            f"{mean_sd(records, 'auc_macro')} | "
            f"{mean_sd(records, 'f1_macro')} | "
            f"{mean_sd(records, 'f1_weighted')} | {params_text} |"
        )
    return rows


def run_status(run_dir: Path, name: str, family: str, active: dict[str, int], master: int | None) -> str:
    metrics_path = run_dir / "test_evaluation/test_metrics.json"
    if metrics_path.is_file():
        metrics = selected_metrics(run_dir)
        if not metrics:
            return "TEST METRICS PRESENT / REVIEW"
        return "DONE" if full_bundle(run_dir) else "TESTED / BUNDLE INCOMPLETE"
    if (run_dir / "BLOCKED_ADMISSION").is_file():
        return "BLOCKED ADMISSION"
    if (run_dir / "FAILED").is_file():
        return "FAILED"
    if name in active:
        epoch, _, _, _ = run_log_values(run_dir)
        return f"RUNNING E{epoch or '?'} / 30"
    if run_dir.exists() and any(run_dir.iterdir()):
        return "PARTIAL / REVIEW"
    if master is not None:
        return "QUEUED"
    return "PENDING"


def managed_block(existing: str) -> str:
    start = existing.find(BEGIN)
    end_start = existing.find(END)
    if start < 0 and end_start < 0:
        return ""
    if start < 0 or end_start < start or existing.find(BEGIN, start + 1) >= 0 or existing.find(END, end_start + 1) >= 0:
        raise RuntimeError("malformed or duplicated ViT-L/Swin campaign block in live results")
    return existing[start:end_start + len(END)]


def render(existing: str) -> str:
    old_block = managed_block(existing)
    if old_block:
        existing = existing.replace(old_block, "").rstrip()

    master = queue_pid()
    active = active_run_processes()
    vitl = read_json(OUT_ROOT / "vitl_preflight/manifest.json")
    done = running = queued = blocked = failed = 0
    rows = []
    for label, name, seed, family in RUNS:
        run_dir = OUT_ROOT / family / name
        status = run_status(run_dir, name, family, active, master)
        done += status == "DONE"
        running += status.startswith("RUNNING")
        queued += status == "QUEUED"
        blocked += status.startswith("BLOCKED")
        failed += status == "FAILED"
        epoch, val_acc, val_qwk, peak = run_log_values(run_dir)
        metrics = selected_metrics(run_dir)
        trainable_params = read_json(run_dir / "meta.json").get("trainable_params")
        rows.append(
            f"| {label} | `{name}` | {seed} | {status} | "
            f"{epoch if epoch is not None else '—'} | {fmt_metric(val_acc)} | "
            f"{fmt_metric(metrics.get('accuracy'))} | {fmt_metric(metrics.get('kappa'), False)} | "
            f"{fmt_metric(metrics.get('auc_macro'))} | "
            f"{fmt_params(trainable_params)} | "
            f"{f'{peak:.2f} GB' if peak is not None else '—'} |"
        )

    queue_state = f"RUNNING, PID {master}" if master is not None else "STOPPED"
    blockers = []
    if vitl.get("status") != "PASS":
        blockers.append(f"ViT-L preflight: {vitl.get('status', 'PENDING')}")
    blocker_text = "; ".join(blockers) if blockers else "none"
    block = "\n".join([
        BEGIN,
        "## 20GB Native 3DINO / ViT-L campaign (R1)",
        "",
        f"> Updated: **{now_utc()}** · Queue: **{queue_state}** · "
        f"Done {done}/{len(RUNS)} · Running {running} · Queued {queued} · "
        f"Blocked {blocked} · Failed {failed}.",
        f"> Admission blockers: {blocker_text}. Metrics use the validation-Accuracy-selected checkpoint.",
        "",
        "| Run family | Run ID | Seed | Status | Epoch | Best val Accuracy | Test Accuracy | Test QWK | Macro AUC | Trainable params | Peak GPU allocated |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "### Multi-seed mean ± sample SD",
        "",
        "> Metrics are the arithmetic mean ± sample standard deviation across seeds with test metrics. Accuracy, AUC and F1 SDs are in percentage points (pp); QWK is in its native scale. Weighted F1 is support-weighted within each seed. Parameter counts come from `meta.json`; a single completed seed has no estimable SD.",
        "",
        "| Run family | Seeds with test metrics | Test Accuracy (mean ± SD) | Test QWK (mean ± SD) | Macro AUC (mean ± SD) | Macro F1 (mean ± SD) | Weighted F1 (mean ± SD) | Trainable params |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *multi_seed_summary_rows(),
        "",
        f"Artifact root: `{OUT_ROOT}`. Initial queue log: `{OUT_ROOT / 'campaign.master.stdout.log'}`. A1 continuation log: `{OUT_ROOT / 'a1_multiseed.master.stdout.log'}`.",
        END,
    ])
    return (existing.rstrip() + "\n\n" + block + "\n") if existing.strip() else block + "\n"


def main() -> None:
    LIVE_MD.parent.mkdir(parents=True, exist_ok=True)
    lock_path = LIVE_MD.with_suffix(LIVE_MD.suffix + ".campaign.lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        existing = LIVE_MD.read_text(encoding="utf-8") if LIVE_MD.is_file() else ""
        content = render(existing)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=LIVE_MD.parent,
            prefix=f".{LIVE_MD.name}.", suffix=".tmp", delete=False,
        ) as handle:
            handle.write(content)
            temporary = Path(handle.name)
        os.replace(temporary, LIVE_MD)
        print(f"updated {LIVE_MD}", flush=True)


if __name__ == "__main__":
    main()

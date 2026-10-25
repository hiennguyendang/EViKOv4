#!/usr/bin/env python3
"""Wait for the active R1 queue, then run the isolated three-model ablation."""

from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path("/network-volume/EViKO")
CODE = ROOT / "code"
BASELINES = CODE / "baselines"
EXPERIMENT = CODE / "experiments/3dino_adapter_structural_r1"
TRAIN = EXPERIMENT / "train.py"
SMOKE = EXPERIMENT / "smoke.py"
PYTHON = ROOT / ".venv/bin/python"
OUT = ROOT / "output/3dino_adapter_structural_r1_seed42"
CURRENT = ROOT / "output/3dino_image_densebus_followup_r1"
ORIGINAL = ROOT / "output/3dino_image_instance_r1_seed42"
LOCK = ROOT / "output/GPU_TRAIN.lock"
DOC = ROOT / "docs/now/HUNGPH_ADAPTER_STRUCTURAL_R1.md"
TZ = ZoneInfo("Asia/Bangkok")

JOBS = [
    {
        "name": "3dino_dual_adapter_no_densebus_r1_seed42",
        "variant": "two_adapters_no_densebus",
        "prompt_mode": "none",
        "description": "3DINO + pre conv-channel + post conv-spatial adapters; no DenseBus or prompts",
    },
    {
        "name": "3dino_pre_adapter_vanilla_dvpt_no_densebus_r1_seed42",
        "variant": "pre_adapter_dvpt_no_densebus",
        "prompt_mode": "dvpt",
        "description": "3DINO + pre conv-channel adapter + vanilla DVPT (50 prompts); no post adapter or DenseBus",
    },
    {
        "name": "3dino_dual_pre_adapter_densebus_concat_r1_seed42",
        "variant": "dual_pre_adapter_densebus_concat",
        "prompt_mode": "none",
        "description": "3DINO + parallel pre conv-channel and relocated post conv-spatial adapters; private concat histories; no adapter at old post site",
    },
]


def now() -> dt.datetime:
    return dt.datetime.now(TZ)


def log(message: str) -> None:
    print(f"[{now():%Y-%m-%d %H:%M:%S ICT}] {message}", flush=True)


def source_manifest() -> str:
    source_roots = [
        EXPERIMENT,
        BASELINES / "densetransformer_3dino",
        BASELINES / "densetransformer",
        BASELINES / "common",
        CODE / "eviko_conv",
    ]
    sources = sorted(
        path
        for root in source_roots
        for path in root.rglob("*.py")
        if "__pycache__" not in path.parts
    )
    content = "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT)}\n"
        for path in sources
    )
    path = OUT / "source.sha256"
    temp = path.with_suffix(".sha256.tmp")
    temp.write_text(content)
    temp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_previous_queue() -> None:
    required = [
        ORIGINAL / "3dino_densebus_weightedsum_hybrid_dvpt_vanilla_r1_seed42",
        ORIGINAL / "3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed42",
    ]
    required.extend([
        CURRENT / "3dino_densebus_weightedsum_davpt_b2_0inst_nomask_reducedhead_winner_r1_seed42",
        CURRENT / "3dino_densebus_weightedsum_davpt_b2_0inst_masked_clshead_second_winner_r1_seed42",
    ])
    for mix in ("weighted_sum", "concat"):
        for seed in (43, 44, 45, 46):
            required.append(CURRENT / f"3dino_densebus_{mix}_hybrid_dvpt_vanilla_r1_seed{seed}")
    missing = []
    for run_dir in required:
        rc = run_dir / "return_code.txt"
        metrics = run_dir / "test_evaluation/test_metrics.json"
        if not rc.is_file() or rc.read_text().strip() != "0" or not metrics.is_file():
            missing.append(str(run_dir))
    if missing:
        raise RuntimeError("previous queue is not fully successful: " + ", ".join(missing))


def read_metrics(run_dir: Path) -> dict | None:
    path = run_dir / "test_evaluation/test_metrics.json"
    rc = run_dir / "return_code.txt"
    if not path.is_file() or not rc.is_file() or rc.read_text().strip() != "0":
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def resources(run_dir: Path) -> tuple[str, str]:
    log_path = run_dir / "training_log.txt"
    if not log_path.is_file():
        return "—", "—"
    text = log_path.read_text(errors="replace")
    params = re.findall(r"trainable params:\s*([\d,]+)", text)
    peaks = re.findall(r"peak VRAM:\s*allocated\s*([\d.]+)\s*GB", text)
    return (f"{int(params[-1].replace(',', '')):,}" if params else "—",
            f"{float(peaks[-1]):.2f} GB" if peaks else "—")


def update_report(state: str, current: str | None = None, detail: str | None = None) -> None:
    lines = [
        "# 3DINO Structural Adapter Ablation (R1, seed 42)",
        "",
        f"> Cập nhật: **{now():%Y-%m-%d %H:%M:%S ICT}** · Trạng thái: **{state}**",
        "> Code model/train/smoke nằm trong `code/experiments/3dino_adapter_structural_r1`; không sửa package hiện có.",
        "> Các run bắt đầu sau khi queue DenseBus hiện tại hoàn tất, kiểm tra artifact thành công và structural smoke PASS.",
        "",
    ]
    if detail:
        lines.extend([f"> {detail}", ""])
    lines.extend([
        "| Run | Cấu hình | Trạng thái | Test Accuracy | Test QWK | Macro AUC | Macro F1 | Trainable params | Peak VRAM allocated |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for job in JOBS:
        run_dir = OUT / job["name"]
        metrics = read_metrics(run_dir)
        rc_path = run_dir / "return_code.txt"
        if metrics is not None:
            status = "DONE"
            accuracy = f"{100 * float(metrics['accuracy']):.2f}%"
            qwk = f"{float(metrics['kappa']):.4f}"
            auc = f"{100 * float(metrics['auc_macro']):.2f}%"
            f1 = f"{100 * float(metrics['f1_macro']):.2f}%"
        elif rc_path.is_file() and rc_path.read_text().strip() not in {"", "0"}:
            status = f"FAILED rc={rc_path.read_text().strip()}"
            accuracy = qwk = auc = f1 = "—"
        elif current == job["name"]:
            status = "RUNNING"
            accuracy = qwk = auc = f1 = "—"
        else:
            status = "QUEUED"
            accuracy = qwk = auc = f1 = "—"
        params, peak = resources(run_dir)
        lines.append(
            f"| `{job['name']}` | {job['description']} | {status} | {accuracy} | {qwk} | "
            f"{auc} | {f1} | {params} | {peak} |"
        )
    lines.extend([
        "",
        f"- Output root: `{OUT}`",
        f"- Queue log: `{OUT / 'queue.log'}`",
        f"- Structural smoke: `{OUT / 'structural_smoke.log'}`",
    ])
    DOC.parent.mkdir(parents=True, exist_ok=True)
    temp = DOC.with_suffix(".md.tmp")
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(DOC)


def make_command(job: dict) -> list[str]:
    args = [
        str(PYTHON), "-u", str(TRAIN),
        "--csv_path", str(ROOT / "data/unified_xray_mri_label.csv"),
        "--data_root", str(ROOT / "data/SAG_3D_DESS_v2_full/MRI_Numpy"),
        "--data_pipeline", "ijepa_r1",
        "--pretrained_path", str(ROOT / "pretrained/3dino_vit_weights.pth"),
        "--mode", "ordinal",
        "--epochs", "30",
        "--train_bs", "8",
        "--eval_bs", "4",
        "--num_workers", "4",
        "--lr", "1e-4",
        "--max_lr", "3e-4",
        "--pct_start", "0.2",
        "--patience", "10",
        "--min_epochs_before_early_stop", "25",
        "--grad_clip", "1",
        "--weight_decay", "0",
        "--focal_gamma", "1.2",
        "--loss", "focal",
        "--early_stop_metric", "accuracy",
        "--amp",
        "--seed", "42",
        "--window", "0",
        "--validation_selected_only",
        "--adapter_mode", "v3_legacy_exact",
        "--conv_dim", "16",
        "--dropout_adapter", "0.3",
        "--dense_mix", "concat",
        "--structural_variant", job["variant"],
        "--prompt_mode", job["prompt_mode"],
        "--out_dir", str(OUT / job["name"]),
    ]
    if job["prompt_mode"] == "dvpt":
        args.extend(["--num_prompts", "50", "--dvpt_latent_dim", "20"])
    return args


def write_manifest(job: dict, command: list[str], source_hash: str) -> None:
    run_dir = OUT / job["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "command.txt").write_text(shlex.join(command) + "\n")
    (run_dir / "source.sha256").write_bytes((OUT / "source.sha256").read_bytes())
    dataset_manifest = ORIGINAL / "dataset_manifest.json"
    if dataset_manifest.is_file():
        shutil.copy2(dataset_manifest, run_dir / "dataset_manifest.json")
    manifest = {
        "schema": 1,
        "run_name": job["name"],
        "description": job["description"],
        "structural_variant": job["variant"],
        "prepared_bangkok": now().isoformat(),
        "workspace": str(ROOT),
        "command": shlex.join(command),
        "source_manifest": str(OUT / "source.sha256"),
        "source_sha256": source_hash,
        "csv_sha256": hashlib.sha256((ROOT / "data/unified_xray_mri_label.csv").read_bytes()).hexdigest(),
        "pretrained_path": str(ROOT / "pretrained/3dino_vit_weights.pth"),
        "pretrained_sha256": hashlib.sha256((ROOT / "pretrained/3dino_vit_weights.pth").read_bytes()).hexdigest(),
        "seed": 42,
        "data_pipeline": "ijepa_r1",
        "dataset_manifest": json.loads(dataset_manifest.read_text()) if dataset_manifest.is_file() else None,
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def run_job(job: dict, source_hash: str) -> None:
    run_dir = OUT / job["name"]
    rc_path = run_dir / "return_code.txt"
    metrics_path = run_dir / "test_evaluation/test_metrics.json"
    if read_metrics(run_dir) is not None:
        log(f"[SKIP] completed artifact exists: {run_dir}")
        return
    if run_dir.exists() and any(run_dir.iterdir()) and not (run_dir / "last.pt").is_file():
        raise RuntimeError(f"refusing to overwrite partial output without last.pt: {run_dir}")

    command = make_command(job)
    if (run_dir / "last.pt").is_file():
        command.append("--resume")
    write_manifest(job, command, source_hash)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{EXPERIMENT}:{BASELINES}:{CODE}:" + env.get("PYTHONPATH", "")
    env["EVK_RUN_MANIFEST"] = str(run_dir / "run_manifest.json")
    env["EVK_RUN_NAME"] = job["name"]
    log(f"[RUN] {job['name']}")
    update_report("RUNNING", current=job["name"])
    with (OUT / "queue.log").open("a") as queue_log:
        queue_log.write(f"\n[{now().isoformat()}] [RUN] {job['name']}\n")
        queue_log.flush()
        process = subprocess.Popen(
            command,
            cwd=ROOT / "code",
            env=env,
            stdout=queue_log,
            stderr=subprocess.STDOUT,
        )
        while process.poll() is None:
            time.sleep(60)
            if process.poll() is None:
                update_report("RUNNING", current=job["name"])
        code = process.returncode
    rc_path.write_text(f"{code}\n")
    if code != 0:
        update_report("FAILED", current=job["name"], detail=f"{job['name']} exited with code {code}.")
        raise RuntimeError(f"training failed for {job['name']} with code {code}")
    if not metrics_path.is_file():
        update_report("FAILED", current=job["name"], detail=f"{job['name']} has no test metrics artifact.")
        raise RuntimeError(f"missing test metrics for {job['name']}")
    required_artifacts = [
        run_dir / "best_acc.pt",
        run_dir / "training_curves.png",
        run_dir / "test_evaluation/predictions.npz",
        run_dir / "test_evaluation/densetransformer_3dino_confusion.png",
        run_dir / "test_evaluation/densetransformer_3dino_per_class.csv",
    ]
    missing = [str(path) for path in required_artifacts if not path.is_file()]
    if missing:
        update_report("FAILED", current=job["name"], detail=f"Missing artifacts for {job['name']}.")
        raise RuntimeError(f"incomplete artifact bundle for {job['name']}: {missing}")
    metrics = json.loads(metrics_path.read_text())
    log(f"[DONE] {job['name']} test_accuracy={float(metrics['accuracy']):.6f}")
    update_report("RUNNING")


def run_smoke(source_hash: str) -> None:
    command = [
        str(PYTHON), "-u", str(SMOKE),
        "--pretrained_path", str(ROOT / "pretrained/3dino_vit_weights.pth"),
        "--batch", "8",
    ]
    log("[SMOKE] running three isolated structural variants at configured batch 8")
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{EXPERIMENT}:{BASELINES}:{CODE}:" + env.get("PYTHONPATH", "")
    with (OUT / "structural_smoke.log").open("w") as smoke_log:
        result = subprocess.run(
            command, cwd=ROOT / "code", env=env,
            stdout=smoke_log, stderr=subprocess.STDOUT, check=False,
        )
    output = (OUT / "structural_smoke.log").read_text(errors="replace")
    if result.returncode != 0 or output.count("PASS ") != 3:
        raise RuntimeError(f"structural smoke failed (rc={result.returncode}); see {OUT / 'structural_smoke.log'}")
    log(output.strip().replace("\n", " | "))
    (OUT / "structural_smoke_status.json").write_text(json.dumps({
        "status": "PASS",
        "completed_bangkok": now().isoformat(),
        "command": shlex.join(command),
        "source_sha256": source_hash,
        "output": output.strip(),
    }, indent=2) + "\n")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "queue.log").touch(exist_ok=True)
    update_report("WAITING FOR CURRENT QUEUE")
    log(f"[WAIT] waiting for shared GPU lock {LOCK}")
    with LOCK.open("a") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        log("[LOCK] acquired after prior queue released GPU")
        try:
            validate_previous_queue()
            source_hash = source_manifest()
            if not (ORIGINAL / "dataset_manifest.json").is_file():
                raise RuntimeError(f"missing validated dataset manifest: {ORIGINAL / 'dataset_manifest.json'}")
            run_smoke(source_hash)
            update_report("RUNNING")
            for job in JOBS:
                run_job(job, source_hash)
            update_report("COMPLETE")
            log("[QUEUE DONE] all three isolated seed-42 experiments completed")
            return 0
        except Exception as exc:
            log(f"[QUEUE STOPPED] {type(exc).__name__}: {exc}")
            update_report("FAILED / STOPPED", detail=str(exc))
            raise
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    raise SystemExit(main())

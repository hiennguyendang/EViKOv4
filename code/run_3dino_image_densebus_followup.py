#!/usr/bin/env python3
"""Run the post-ablation DenseBus/image-instance studies serially.

This controller waits for the current seed-42 queue to release GPU_TRAIN.lock,
verifies its artifacts, ranks B/C by test accuracy, runs a GPU fusion smoke, and
then launches the ten requested experiments in order.
"""

from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path("/network-volume/EViKO")
BASE = ROOT / "output/3dino_image_instance_r1_seed42"
OUT = ROOT / "output/3dino_image_densebus_followup_r1"
DOC = ROOT / "docs/now/HUNGPH_DENSEBUS_INSTANCE_FOLLOWUP_R1.md"
LOCK = ROOT / "output/GPU_TRAIN.lock"
PYTHON = ROOT / ".venv/bin/python"
CSV = ROOT / "data/unified_xray_mri_label.csv"
DATA = ROOT / "data/SAG_3D_DESS_v2_full/MRI_Numpy"
CHECKPOINT = ROOT / "pretrained/3dino_vit_weights.pth"
SMOKE = ROOT / "code/baselines/densetransformer_3dino/tests/smoke_densebus_instance_fusion.py"
SEED42_WEIGHTED = BASE / "3dino_densebus_weightedsum_hybrid_dvpt_vanilla_r1_seed42"
SEED42_CONCAT = BASE / "3dino_densebus_concat_hybrid_dvpt_vanilla_r1_seed42"
TZ = ZoneInfo("Asia/Bangkok")

B_C = [
    {
        "run": "3dino_no_adapter_davpt_b2_45inst_masked_sharedhead_r1_seed42",
        "count": 45, "mask": "on", "head": "shared", "mode": "45inst_masked_sharedhead",
    },
    {
        "run": "3dino_no_adapter_davpt_b2_45inst_nomask_sharedhead_r1_seed42",
        "count": 45, "mask": "off", "head": "shared", "mode": "45inst_nomask_sharedhead",
    },
    {
        "run": "3dino_no_adapter_davpt_b2_45inst_masked_nohead_r1_seed42",
        "count": 45, "mask": "on", "head": "cls", "mode": "45inst_masked_clshead",
    },
    {
        "run": "3dino_no_adapter_davpt_b2_45inst_nomask_nohead_r1_seed42",
        "count": 45, "mask": "off", "head": "cls", "mode": "45inst_nomask_clshead",
    },
    {
        "run": "3dino_no_adapter_davpt_b2_0inst_masked_reducedhead_r1_seed42",
        "count": 0, "mask": "on", "head": "shared", "mode": "0inst_masked_reducedhead",
    },
    {
        "run": "3dino_no_adapter_davpt_b2_0inst_nomask_reducedhead_r1_seed42",
        "count": 0, "mask": "off", "head": "shared", "mode": "0inst_nomask_reducedhead",
    },
    {
        "run": "3dino_no_adapter_davpt_b2_0inst_masked_nohead_r1_seed42",
        "count": 0, "mask": "on", "head": "cls", "mode": "0inst_masked_clshead",
    },
]


def now_bangkok() -> dt.datetime:
    return dt.datetime.now(TZ)


def log(message: str) -> None:
    print(f"[{now_bangkok():%Y-%m-%d %H:%M:%S ICT}] {message}", flush=True)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def test_metrics(run_dir: Path) -> dict:
    return read_json(run_dir / "test_evaluation/test_metrics.json")


def validate_completed_run(run_dir: Path) -> None:
    code_path = run_dir / "return_code.txt"
    metrics_path = run_dir / "test_evaluation/test_metrics.json"
    if not code_path.is_file() or code_path.read_text().strip() != "0":
        raise RuntimeError(f"run does not have successful return_code.txt: {run_dir}")
    if not metrics_path.is_file():
        raise RuntimeError(f"run is missing test metrics: {run_dir}")


def validate_current_queue() -> None:
    required = [SEED42_WEIGHTED, SEED42_CONCAT]
    required.extend(BASE / item["run"] for item in B_C)
    missing = []
    for run_dir in required:
        try:
            validate_completed_run(run_dir)
        except RuntimeError as exc:
            missing.append(str(exc))
    if missing:
        raise RuntimeError("current nine-run queue is not complete:\n  " + "\n  ".join(missing))


def rank_bc() -> list[dict]:
    ranked = []
    for spec in B_C:
        metrics = test_metrics(BASE / spec["run"])
        ranked.append({
            **spec,
            "test_accuracy": float(metrics["accuracy"]),
            "test_qwk": float(metrics["kappa"]),
        })
    # Test accuracy is the selection metric. QWK and run name resolve exact ties.
    return sorted(ranked, key=lambda x: (-x["test_accuracy"], -x["test_qwk"], x["run"]))


def planned_runs(ranked: list[dict]) -> list[dict]:
    jobs = []
    for rank, selection in ((1, ranked[0]), (2, ranked[1])):
        role = "winner" if rank == 1 else "second_winner"
        name = (
            f"3dino_densebus_weightedsum_davpt_b2_{selection['mode']}_"
            f"{role}_r1_seed42"
        )
        jobs.append({
            "step": rank,
            "name": name,
            "seed": 42,
            "kind": "bc_fusion",
            "selection": selection,
            "role": role,
        })
    for step, mix in ((3, "weighted_sum"), (4, "concat")):
        for seed in (43, 44, 45, 46):
            name = f"3dino_densebus_{mix}_hybrid_dvpt_vanilla_r1_seed{seed}"
            jobs.append({
                "step": step,
                "name": name,
                "seed": seed,
                "kind": "hybrid_dvpt",
                "mix": mix,
            })
    return jobs


def write_source_manifest() -> str:
    files = sorted((ROOT / "code/baselines").rglob("*.py"))
    files += sorted((ROOT / "code/eviko_conv").rglob("*.py"))
    files += [
        ROOT / "code/run_3dino_image_instance_ablation.sh",
        ROOT / "code/run_3dino_image_densebus_followup.py",
    ]
    unique_files = sorted(set(path for path in files if path.is_file()))
    content = "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT)}\n"
        for path in unique_files
    )
    path = OUT / "source.sha256"
    temp = path.with_suffix(".sha256.tmp")
    temp.write_text(content)
    temp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def job_status(job: dict, current: str | None) -> tuple[str, float | None]:
    run_dir = OUT / job["name"]
    metrics_path = run_dir / "test_evaluation/test_metrics.json"
    rc_path = run_dir / "return_code.txt"
    if metrics_path.is_file() and rc_path.is_file() and rc_path.read_text().strip() == "0":
        try:
            return "DONE", float(test_metrics(run_dir)["accuracy"])
        except (ValueError, KeyError, json.JSONDecodeError):
            return "ARTIFACT ERROR", None
    if current == job["name"]:
        training_log = run_dir / "training_log.txt"
        if training_log.is_file():
            epochs = re.findall(r"\[E(\d+)\]\s+train", training_log.read_text(errors="replace"))
            if epochs:
                return f"RUNNING E{max(map(int, epochs))}/30", None
        return "RUNNING", None
    if rc_path.is_file() and rc_path.read_text().strip() not in {"", "0"}:
        return f"FAILED rc={rc_path.read_text().strip()}", None
    return "QUEUED", None


def fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.2f}%"


def aggregate_section() -> str:
    lines = [
        "### Seed 42–46: trung bình ± SD mẫu",
        "",
        "Seed 42 lấy từ queue hiện tại; seed 43–46 lấy từ queue nối tiếp. Các số bên dưới là metric test.",
        "",
        "| Cấu hình | Metric | Seed 42 | Mean ± SD (n=5) |",
        "|---|---|---:|---:|",
    ]
    settings = [
        ("DenseBus weighted-sum + hybrid vanilla DVPT", "weighted_sum", SEED42_WEIGHTED),
        ("DenseBus concat + hybrid vanilla DVPT", "concat", SEED42_CONCAT),
    ]
    metrics = [
        ("Test Accuracy", "accuracy", True),
        ("Test QWK", "kappa", False),
        ("Test Macro AUC", "auc_macro", True),
        ("Test Macro F1", "f1_macro", True),
    ]
    for label, mix, seed42_dir in settings:
        paths = [seed42_dir / "test_evaluation/test_metrics.json"]
        paths.extend(
            OUT / f"3dino_densebus_{mix}_hybrid_dvpt_vanilla_r1_seed{seed}"
            / "test_evaluation/test_metrics.json"
            for seed in (43, 44, 45, 46)
        )
        if not all(path.is_file() for path in paths):
            continue
        values = [read_json(path) for path in paths]
        for metric_label, key, percentage in metrics:
            series = [float(item[key]) for item in values]
            mean = statistics.mean(series)
            sd = statistics.stdev(series)
            if percentage:
                seed42_text = fmt_pct(series[0])
                aggregate_text = f"{fmt_pct(mean)} ± {100 * sd:.2f} pp"
            else:
                seed42_text = f"{series[0]:.4f}"
                aggregate_text = f"{mean:.4f} ± {sd:.4f}"
            lines.append(f"| {label} | {metric_label} | {seed42_text} | {aggregate_text} |")
    return "\n".join(lines)


def update_report(
    state: str,
    ranked: list[dict] | None = None,
    jobs: list[dict] | None = None,
    current: str | None = None,
    detail: str | None = None,
) -> None:
    ranked = ranked or []
    jobs = jobs or []
    lines = [
        "# 3DINO DenseBus × B/C Follow-up (R1)",
        "",
        f"> Cập nhật lần cuối: **{now_bangkok():%Y-%m-%d %H:%M:%S ICT}** · Trạng thái queue: **{state}**",
        "> Queue này chờ khóa GPU của nghiên cứu seed-42 hiện tại, chạy smoke fusion, rồi thực hiện tuần tự theo yêu cầu.",
        "",
    ]
    if detail:
        lines.extend([f"> {detail}", ""])
    if ranked:
        lines.extend([
            "## Xếp hạng cấu hình B/C theo test accuracy",
            "",
            "Chọn theo `test_metrics.json`; nếu accuracy bằng chính xác thì dùng QWK để phá hòa.",
            "",
            "| Hạng | Run gốc | B/C mode | Test Accuracy | Test QWK |",
            "|---:|---|---|---:|---:|",
        ])
        for i, item in enumerate(ranked, 1):
            lines.append(
                f"| {i} | `{item['run']}` | `{item['mode']}` | "
                f"{fmt_pct(item['test_accuracy'])} | {item['test_qwk']:.4f} |"
            )
        lines.append("")
    if jobs:
        lines.extend([
            "## Queue theo thứ tự",
            "",
            "| Bước | Run | Seed | Trạng thái | Test Accuracy |",
            "|---:|---|---:|---|---:|",
        ])
        for job in jobs:
            status, acc = job_status(job, current)
            lines.append(
                f"| {job['step']} | `{job['name']}` | {job['seed']} | {status} | {fmt_pct(acc)} |"
            )
        lines.append("")
    aggregation = aggregate_section() if jobs else ""
    if aggregation:
        lines.extend([aggregation, ""])
    lines.extend([
        "## Artifact locations",
        "",
        f"- Follow-up output root: `{OUT}`",
        f"- Queue log: `{OUT / 'queue.log'}`",
        f"- Winner selection: `{OUT / 'winner_selection.json'}`",
        f"- Fusion smoke log: `{OUT / 'fusion_smoke.log'}`",
        "",
    ])
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(lines))


def make_trainer_args(job: dict) -> list[str]:
    seed = int(job["seed"])
    args = [
        "--csv_path", str(CSV),
        "--data_root", str(DATA),
        "--data_pipeline", "ijepa_r1",
        "--pretrained_path", str(CHECKPOINT),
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
        "--seed", str(seed),
        "--window", "0",
        "--validation_selected_only",
        "--adapter_mode", "v3_legacy_exact",
    ]
    if job["kind"] == "bc_fusion":
        selected = job["selection"]
        args.extend([
            "--dense_mix", "weighted_sum",
            "--prompt_mode", "davpt",
            "--num_prompts", "5",
            "--guided_prompts", "5",
            "--use_prompt_ml",
            "--ml_beta", "0.05",
            "--ml_lambda", "0.05",
            "--ml_last_n", "1",
            "--task_grad_to_prompt", "on",
            "--last_prompt_to_head", "off",
            "--prompt_head_mode", "cls",
            "--instance_prompt_mode", "image_dominant",
            "--instance_prompt_count", str(selected["count"]),
            "--instance_prompt_mask", selected["mask"],
            "--instance_prompt_head", selected["head"],
        ])
    else:
        args.extend([
            "--dense_mix", job["mix"],
            "--prompt_mode", "dvpt",
            "--num_prompts", "50",
            "--instance_prompt_mode", "off",
        ])
    return args


def write_run_metadata(job: dict, run_dir: Path, command: list[str], source_hash: str) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    args_text = shlex.join(command)
    (run_dir / "command.txt").write_text(args_text + "\n")
    (run_dir / "source.sha256").write_bytes((OUT / "source.sha256").read_bytes())
    (run_dir / "dataset_manifest.json").write_bytes((OUT / "dataset_manifest.json").read_bytes())
    torch_env = {
        "python": str(PYTHON),
        "python_version": sys.version,
        "cuda_available": None,
        "device": None,
        "device_total_memory_bytes": None,
    }
    try:
        import torch

        torch_env.update({
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "device_total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory)
                if torch.cuda.is_available() else None,
        })
    except Exception as exc:
        torch_env["torch_metadata_error"] = str(exc)
    manifest = {
        "schema": 1,
        "run_name": job["name"],
        "prepared_bangkok": now_bangkok().isoformat(),
        "workspace": str(ROOT),
        "command": args_text,
        "source_manifest": str(OUT / "source.sha256"),
        "source_sha256": source_hash,
        "csv_sha256": hashlib.sha256(CSV.read_bytes()).hexdigest(),
        "pretrained_path": str(CHECKPOINT),
        "pretrained_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "dataset_manifest": read_json(OUT / "dataset_manifest.json"),
        "selection": job.get("selection"),
        "environment": torch_env,
    }
    manifest_path = run_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.copy2(manifest_path, run_dir / "run_provenance.json")


def artifact_bundle_ok(run_dir: Path) -> list[str]:
    paths = [
        run_dir / "best_acc.pt",
        run_dir / "training_curves.png",
        run_dir / "test_evaluation/test_metrics.json",
        run_dir / "test_evaluation/predictions.npz",
        run_dir / "test_evaluation/densetransformer_3dino_confusion.png",
        run_dir / "test_evaluation/densetransformer_3dino_per_class.csv",
    ]
    return [str(path) for path in paths if not path.is_file()]


def run_job(job: dict, source_hash: str, jobs: list[dict], ranked: list[dict]) -> None:
    run_dir = OUT / job["name"]
    metrics_path = run_dir / "test_evaluation/test_metrics.json"
    rc_path = run_dir / "return_code.txt"
    if metrics_path.is_file() and rc_path.is_file() and rc_path.read_text().strip() == "0":
        log(f"[SKIP] completed artifact exists: {run_dir}")
        return
    if run_dir.exists() and any(run_dir.iterdir()) and not (run_dir / "last.pt").is_file():
        raise RuntimeError(f"refusing to restart partial run without last.pt: {run_dir}")

    command = [str(PYTHON), "-u", "-m", "densetransformer_3dino.train"]
    command.extend(make_trainer_args(job))
    command.extend(["--out_dir", str(run_dir)])
    resuming = (run_dir / "last.pt").is_file()
    if resuming:
        command.append("--resume")
    write_run_metadata(job, run_dir, command, source_hash)

    env = os.environ.copy()
    env.update({
        "PYTHONPATH": f"{ROOT / 'code'}:{ROOT / 'code/baselines'}",
        "EVK_RUN_MANIFEST": str(run_dir / "run_manifest.json"),
        "EVK_RUN_NAME": job["name"],
    })
    log(f"[RUN] step={job['step']} seed={job['seed']} {job['name']}" + (" [RESUME]" if resuming else ""))
    update_report("RUNNING", ranked, jobs, current=job["name"])
    with (OUT / "queue.log").open("a") as log_file:
        log_file.write(f"\n[{now_bangkok().isoformat()}] [RUN] {job['name']}\n")
        log_file.flush()
        process = subprocess.Popen(
            command,
            cwd=ROOT / "code",
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        while process.poll() is None:
            time.sleep(60)
            if process.poll() is None:
                update_report("RUNNING", ranked, jobs, current=job["name"])
        return_code = process.returncode
    rc_path.write_text(f"{return_code}\n")
    if return_code != 0:
        update_report("FAILED", ranked, jobs, detail=f"Run {job['name']} failed with rc={return_code}.")
        raise RuntimeError(f"trainer failed for {job['name']} with rc={return_code}")
    missing = artifact_bundle_ok(run_dir)
    if missing:
        update_report("ARTIFACT ERROR", ranked, jobs, detail=f"Missing required artifacts for {job['name']}.")
        raise RuntimeError(f"run returned 0 but is missing artifacts: {missing}")
    log(f"[DONE] {job['name']} test_accuracy={test_metrics(run_dir)['accuracy']:.6f}")
    update_report("RUNNING", ranked, jobs)


def run_fusion_smoke() -> str:
    log("[SMOKE] running native-3DINO DenseBus + image-instance fusion smoke before training")
    command = [
        str(PYTHON), "-u", str(SMOKE),
        "--pretrained_path", str(CHECKPOINT),
        "--batch", "8",
    ]
    with (OUT / "fusion_smoke.log").open("w") as log_file:
        result = subprocess.run(
            command,
            cwd=ROOT / "code",
            env={**os.environ, "PYTHONPATH": f"{ROOT / 'code'}:{ROOT / 'code/baselines'}"},
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False,
        )
    output = (OUT / "fusion_smoke.log").read_text()
    if result.returncode != 0 or "PASS DenseBus weighted-sum + image-dominant DA-VPT fusion smoke" not in output:
        raise RuntimeError(
            f"fusion smoke failed with rc={result.returncode}; see {OUT / 'fusion_smoke.log'}"
        )
    log(output.strip().splitlines()[-1])
    (OUT / "fusion_smoke_status.json").write_text(json.dumps({
        "status": "PASS",
        "completed_bangkok": now_bangkok().isoformat(),
        "command": shlex.join(command),
        "output": output.strip(),
    }, indent=2) + "\n")
    return output.strip()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "queue.log").touch(exist_ok=True)
    update_report("WAITING FOR CURRENT QUEUE")
    log("waiting for current seed-42 queue to release output/GPU_TRAIN.lock")
    with LOCK.open("a") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        log("acquired GPU_TRAIN.lock; current queue has released the GPU")
        ranked: list[dict] = []
        jobs: list[dict] = []
        try:
            validate_current_queue()
            source_hash = write_source_manifest()
            existing_manifest = BASE / "dataset_manifest.json"
            if not existing_manifest.is_file():
                raise RuntimeError(f"missing validated dataset manifest: {existing_manifest}")
            shutil.copy2(existing_manifest, OUT / "dataset_manifest.json")
            ranked = rank_bc()
            (OUT / "winner_selection.json").write_text(json.dumps({
                "selected_by": "test accuracy",
                "tie_break": "test QWK, then run name",
                "selected_bangkok": now_bangkok().isoformat(),
                "ranking": ranked,
            }, indent=2) + "\n")
            jobs = planned_runs(ranked)
            log(
                "B/C winner: " + ranked[0]["run"] + f" ({ranked[0]['test_accuracy']:.6f}); "
                "second: " + ranked[1]["run"] + f" ({ranked[1]['test_accuracy']:.6f})"
            )
            update_report("SMOKE PENDING", ranked, jobs)
            run_fusion_smoke()
            update_report("RUNNING", ranked, jobs)
            for job in jobs:
                run_job(job, source_hash, jobs, ranked)
            update_report("COMPLETE", ranked, jobs)
            log("[QUEUE DONE] all ten follow-up runs completed and the seed-42/43–46 summary is ready")
            return 0
        except Exception as exc:
            log(f"[QUEUE STOPPED] {type(exc).__name__}: {exc}")
            update_report("FAILED / STOPPED", ranked, jobs, detail=str(exc))
            raise
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    raise SystemExit(main())

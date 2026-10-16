#!/usr/bin/env python3
"""Write a per-run 80GB manifest with data, source, pretrained and host identity."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_files() -> list[Path]:
    roots = [
        ROOT / "code/baselines/common",
        ROOT / "code/baselines/densetransformer",
        ROOT / "code/baselines/densetransformer_3dino",
    ]
    files = {path for directory in roots for path in directory.rglob("*.py")}
    files.update({
        ROOT / "code/baselines/ijepa/data.py",
        ROOT / "code/baselines/dense_weight_artifact.py",
        ROOT / "code/eviko_conv/backbone.py",
        ROOT / "code/create_80gb_run_manifest.py",
        ROOT / "code/update_80gb_live_results.py",
    })
    return sorted(path for path in files if path.is_file())


def command_output(command: list[str]) -> str:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:  # host telemetry should not hide a training start
        return f"unavailable: {exc}"


def cgroup_text(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _cpu_list_count(text: str | None) -> int | None:
    if not text:
        return None
    total = 0
    for part in text.split(","):
        bounds = part.split("-", 1)
        try:
            start = int(bounds[0])
            end = int(bounds[1]) if len(bounds) == 2 else start
        except ValueError:
            return None
        if end < start:
            return None
        total += end - start + 1
    return total or None


def effective_cpu_count() -> int | None:
    """Return the smaller available count from cgroup quota and cpuset."""
    candidates: list[int] = []
    cpu_max = cgroup_text("/sys/fs/cgroup/cpu.max")
    if cpu_max:
        fields = cpu_max.split()
        if len(fields) == 2 and fields[0] != "max":
            try:
                quota, period = int(fields[0]), int(fields[1])
                if quota > 0 and period > 0:
                    candidates.append(max(1, quota // period))
            except ValueError:
                pass
    cpuset = _cpu_list_count(cgroup_text("/sys/fs/cgroup/cpuset.cpus.effective"))
    if cpuset:
        candidates.append(cpuset)
    return min(candidates) if candidates else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--family",
        choices=[
            "3dino_vitl_native", "vitl_imagenet21k",
            "3dino_ssf_native", "3dino_convpass_native",
            "3dino_vpt_native", "3dino_lora_native",
            "3dino_adaptformer_native", "3dino_dvpt_native",
            "3dino_evp_fft_native",
        ],
        required=True,
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--train-workers", type=int, required=True)
    parser.add_argument("--eval-workers", type=int, required=True)
    parser.add_argument("--concurrent-sessions", type=int, default=1)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    pretrained = Path(args.pretrained).resolve()
    csv_path = Path(args.csv).resolve()
    data_root = Path(args.data_root).resolve()
    if not pretrained.is_file() or not csv_path.is_file() or not data_root.is_dir():
        raise FileNotFoundError("pretrained, CSV or MRI root path does not exist")

    import pandas as pd
    import torch

    frame = pd.read_csv(csv_path)
    if "subset" not in frame or "mri_path" not in frame:
        raise ValueError("dataset CSV must have subset and mri_path columns")
    counts = frame["subset"].astype(str).str.lower().value_counts().to_dict()
    sample_relative = str(frame.loc[frame["subset"].astype(str).str.lower() == "train", "mri_path"].iloc[0])
    sample_path = (data_root / sample_relative).resolve()
    files = source_files()
    source_hashes = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in files
    }
    source_digest = hashlib.sha256()
    for relative, digest in sorted(source_hashes.items()):
        source_digest.update(f"{relative}\0{digest}\n".encode("utf-8"))

    device = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    package_versions = {}
    for package in ("torch", "numpy", "pandas", "scikit-learn", "focal-loss-torch"):
        try:
            package_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            package_versions[package] = "unknown"
    manifest = {
        "schema": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "family": args.family,
        "seed": args.seed,
        "data": {
            "csv_path": str(csv_path),
            "csv_sha256": sha256_file(csv_path),
            "csv_split_counts": {str(key): int(value) for key, value in counts.items()},
            "mri_root": str(data_root),
            "sample_npz": str(sample_path),
            "sample_npz_sha256": sha256_file(sample_path) if sample_path.is_file() else None,
            "pipeline": "ijepa_r1",
        },
        "pretrained": {
            "path": str(pretrained),
            "sha256": sha256_file(pretrained),
        },
        "source": {
            "aggregate_sha256": source_digest.hexdigest(),
            "file_sha256": source_hashes,
        },
        "runtime": {
            "python": sys.version,
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "packages": package_versions,
            "torch_cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if device else None,
            "gpu_total_memory_bytes": int(device.total_memory) if device else None,
            "bf16_supported": bool(torch.cuda.is_bf16_supported()) if device else False,
            "nvidia_smi": command_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
            "nproc": command_output(["nproc"]),
            "nproc_all": command_output(["nproc", "--all"]),
            "cpu_max": cgroup_text("/sys/fs/cgroup/cpu.max"),
            "cpuset_cpus_effective": cgroup_text("/sys/fs/cgroup/cpuset.cpus.effective"),
            "effective_cpu_count": effective_cpu_count(),
            "memory_max": cgroup_text("/sys/fs/cgroup/memory.max"),
            "train_workers": args.train_workers,
            "eval_workers": args.eval_workers,
            "concurrent_sessions": args.concurrent_sessions,
        },
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"source_sha256={source_digest.hexdigest()}")
    print(f"csv_sha256={manifest['data']['csv_sha256']}")
    print(f"pretrained_sha256={manifest['pretrained']['sha256']}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Write immutable per-run provenance for the post-PEFT R1 queue."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source_roots(family: str) -> list[Path]:
    roots = [ROOT / "code/baselines/common", ROOT / "code/baselines/ijepa"]
    if family.startswith("resnet18_moco"):
        roots.extend((ROOT / "code/baselines/densenet_MoCo", ROOT / "code/baselines/resnet18"))
    elif family.startswith("3dino"):
        roots.extend((ROOT / "code/baselines/densetransformer_3dino",
                      ROOT / "code/baselines/densetransformer",
                      ROOT / "code/eviko_conv"))
    elif family.startswith("vitl"):
        roots.extend((ROOT / "code/baselines/densetransformer",))
        for method in ("adaptformer", "convpass", "dvpt", "evp", "lora", "ssf", "vpt"):
            roots.append(ROOT / "code/baselines" / method)
        if "davpt_b2" in family:
            roots.extend((ROOT / "code/baselines/densetransformer_3dino",
                          ROOT / "code/eviko_conv"))
    return roots


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--pretrained", default="")
    parser.add_argument("--ssl-checkpoint", default="")
    parser.add_argument("--train-workers", type=int, default=8)
    parser.add_argument("--eval-workers", type=int, default=4)
    parser.add_argument("--max-concurrent-trainers", type=int, default=1)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    csv_path = Path(args.csv).resolve()
    data_root = Path(args.data_root).resolve()
    pretrained = Path(args.pretrained).resolve() if args.pretrained else None
    ssl_checkpoint = Path(args.ssl_checkpoint).resolve() if args.ssl_checkpoint else None
    if not csv_path.is_file() or not data_root.is_dir():
        raise FileNotFoundError("R1 CSV or MRI root is missing")
    if pretrained is not None and not pretrained.is_file():
        raise FileNotFoundError(f"pretrained checkpoint is missing: {pretrained}")
    if ssl_checkpoint is not None and not ssl_checkpoint.is_file():
        raise FileNotFoundError(f"MoCo transfer checkpoint is missing: {ssl_checkpoint}")

    source_files = sorted({
        path for root in source_roots(args.family) if root.exists()
        for path in root.rglob("*.py")
        if "__pycache__" not in path.parts
    })
    source_files.extend(path for path in (ROOT / "code/create_post_peft_run_manifest.py",
                                           ROOT / "code/run_post_peft_research_queue_47.sh",
                                           ROOT / "code/post_peft/convpass_davpt_b2.py",
                                           ROOT / "code/post_peft/train_convpass_davpt_b2.py",
                                           ROOT / "code/post_peft/davpt_b2_peft_hybrids.py",
                                           ROOT / "code/post_peft/train_davpt_b2_peft_hybrids.py",
                                           ROOT / "code/post_peft/vitl_davpt_b2_peft_hybrids.py",
                                           ROOT / "code/post_peft/train_vitl_davpt_b2_peft_hybrids.py")
                        if path.is_file())
    source_map = {str(path.relative_to(ROOT)): sha256_file(path)
                  for path in sorted(set(source_files))}
    aggregate = hashlib.sha256("\n".join(
        f"{path}  {digest}" for path, digest in sorted(source_map.items())
    ).encode()).hexdigest()

    import pandas as pd
    frame = pd.read_csv(csv_path)
    if "subset" not in frame or "mri_path" not in frame:
        raise ValueError("R1 CSV requires subset and mri_path columns")
    split_counts = {str(k): int(v) for k, v in
                    frame["subset"].astype(str).str.lower().value_counts().items()}
    train_row = frame.loc[frame["subset"].astype(str).str.lower() == "train", "mri_path"].iloc[0]
    sample_path = (data_root / str(train_row)).resolve()
    if not sample_path.is_file():
        raise FileNotFoundError(f"sample MRI is missing: {sample_path}")

    versions = {}
    for package in ("torch", "numpy", "pandas", "scikit-learn", "focal-loss-torch"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True, stderr=subprocess.STDOUT,
        ).strip()
    except Exception as exc:
        gpu = f"unavailable: {exc}"

    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "family": args.family,
        "stage": args.stage,
        "seed": args.seed,
        "protocol": {
            "mode": "r1", "data_pipeline": "ijepa_r1", "train_batch": 8,
            "eval_batch": 4, "train_workers": args.train_workers,
            "eval_workers": args.eval_workers, "amp": "bfloat16",
            "max_concurrent_trainers": args.max_concurrent_trainers,
            "worker_profile": f"NW{args.train_workers}/EW{args.eval_workers}",
            "epochs": 100 if args.stage == "moco_ssl" else 30,
            "checkpoint_selection": "validation accuracy; test once",
        },
        "data": {
            "csv_path": str(csv_path), "csv_sha256": sha256_file(csv_path),
            "split_counts": split_counts, "mri_root": str(data_root),
            "sample_npz": str(sample_path), "sample_npz_sha256": sha256_file(sample_path),
        },
        "pretrained": None if pretrained is None else {
            "path": str(pretrained), "sha256": sha256_file(pretrained),
        },
        "initialization_checkpoint": None if ssl_checkpoint is None else {
            "path": str(ssl_checkpoint), "sha256": sha256_file(ssl_checkpoint),
        },
        "source": {"aggregate_sha256": aggregate, "file_sha256": source_map},
        "runtime": {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": versions, "gpu": gpu,
            "cpu_max": Path("/sys/fs/cgroup/cpu.max").read_text().strip()
            if Path("/sys/fs/cgroup/cpu.max").exists() else None,
        },
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir / "run_manifest.json"
    tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    print(json.dumps({"run_manifest": str(target), "family": args.family,
                      "stage": args.stage, "source_sha256": aggregate}, indent=2))


if __name__ == "__main__":
    main()

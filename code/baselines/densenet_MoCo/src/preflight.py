"""Server preflight checks for paths, packages and dataset split contracts."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .data import load_split_dataframe


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"required package is missing: {name}") from exc


def _check_split_files(dataframe, data_root: Path, split: str) -> dict[str, Any]:
    missing = []
    for relative_path in dataframe["mri_path"].astype(str):
        if not (data_root / relative_path).is_file():
            if len(missing) < 10:
                missing.append(relative_path)
    if missing:
        raise FileNotFoundError(
            f"missing MRI files in {split} split (first {len(missing)}): {missing}"
        )
    sample_path = data_root / str(dataframe.iloc[0]["mri_path"])
    with np.load(sample_path) as archive:
        if "data" not in archive:
            raise KeyError(f"MRI archive does not contain 'data': {sample_path}")
        shape = tuple(int(value) for value in archive["data"].shape)
    if len(shape) != 3:
        raise ValueError(f"expected 3D MRI array in {sample_path}, got {shape}")
    return {
        "count": len(dataframe),
        "sample_path": str(sample_path),
        "sample_shape": list(shape),
    }


def run_preflight(
    manifest_csv: str | Path,
    data_root: str | Path,
    stage: str,
    val_csv: str | Path | None = None,
    test_csv: str | Path | None = None,
    ssl_checkpoint: str | Path | None = None,
    data_pipeline: str = "legacy_torchio",
    require_cuda: bool = True,
) -> dict[str, Any]:
    """Fail early with actionable errors before model/data-loader creation."""

    if stage not in {"ssl", "downstream"}:
        raise ValueError(f"unsupported stage: {stage}")
    if data_pipeline not in {"legacy_torchio", "ijepa_r1"}:
        raise ValueError(f"unsupported data pipeline: {data_pipeline}")
    manifest = Path(manifest_csv)
    root = Path(data_root)
    if not manifest.is_file():
        raise FileNotFoundError(f"CSV not found: {manifest}")
    if not root.is_dir():
        raise FileNotFoundError(f"MRI data directory not found: {root}")
    if stage == "downstream" and ssl_checkpoint is not None:
        checkpoint = Path(ssl_checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"SSL checkpoint not found: {checkpoint}")

    packages = {
        "torch": torch.__version__,
        "numpy": _package_version("numpy"),
        "pandas": _package_version("pandas"),
    }
    if data_pipeline == "legacy_torchio":
        packages["torchio"] = _package_version("torchio")
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this server run but is not available")

    train_df = load_split_dataframe(manifest, "train", require_label=stage == "downstream")
    report = {
        "stage": stage,
        "data_pipeline": data_pipeline,
        "manifest_csv": str(manifest),
        "data_root": str(root),
        "packages": packages,
        "cuda": {
            "available": bool(torch.cuda.is_available()),
            "device_count": torch.cuda.device_count(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cuda_runtime": torch.version.cuda,
        },
        "splits": {"train": _check_split_files(train_df, root, "train")},
    }
    if stage == "downstream":
        val_df = load_split_dataframe(val_csv or manifest, "val", require_label=True)
        test_df = load_split_dataframe(test_csv or manifest, "test", require_label=True)
        report["splits"]["val"] = _check_split_files(val_df, root, "val")
        report["splits"]["test"] = _check_split_files(test_df, root, "test")
    return report

"""Batch-2 validation-only forward smoke for PAdapter + native 3DINO.

This loads no train/test MRI volumes, computes no validation metrics and writes
no checkpoint. It checks the local R1 input, audited pretrained load, and logits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
BASELINES = ROOT / "code" / "baselines"
sys.path.insert(0, str(BASELINES))
sys.path.insert(0, str(ROOT / "code"))

from common.data import CustomDataset
from ijepa.data import build_transforms
from padapter.src.model import Native3DINOPAdapter


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv_path", default=str(ROOT / "data" / "unified_xray_mri_label.csv")
    )
    parser.add_argument(
        "--data_root",
        default=str(ROOT / "data" / "SAG_3D_DESS_v2_full" / "MRI_Numpy"),
    )
    parser.add_argument(
        "--pretrained_path", default=str(ROOT / "pretrained" / "3dino_vit_weights.pth")
    )
    parser.add_argument("--batch_size", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size != 2:
        parser.error("the requested local smoke is fixed to validation batch size 2")
    if not torch.cuda.is_available():
        raise RuntimeError("PAdapter smoke requires CUDA to exercise the intended model path")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("the R1 smoke path requires CUDA BF16 support")

    csv_path = Path(args.csv_path).resolve()
    data_root = Path(args.data_root).resolve()
    checkpoint_path = Path(args.pretrained_path).resolve()
    if not csv_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError(f"missing CSV or pretrained checkpoint: {csv_path}, {checkpoint_path}")

    frame = pd.read_csv(csv_path)
    if not {"subset", "mri_path", "kl_grade"}.issubset(frame.columns):
        raise ValueError("R1 CSV must contain subset, mri_path, and kl_grade")
    val_frame = frame[frame["subset"].astype(str).str.lower() == "val"].head(2)
    if len(val_frame) != 2:
        raise ValueError(f"expected at least two validation rows, found {len(val_frame)}")
    val_frame = val_frame.reset_index(drop=True)
    _, eval_transform = build_transforms()
    dataset = CustomDataset(val_frame, str(data_root), eval_transform, mode="ordinal")
    loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
    images, _unused_labels = next(iter(loader))

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda")
    model = Native3DINOPAdapter(str(checkpoint_path)).to(device).eval()
    audit = model.pretrain_load_audit
    if audit.get("backbone_random_fallback") or audit.get("missing_keys") or audit.get("unexpected_keys"):
        raise RuntimeError(f"strict 3DINO pretrained load audit failed: {audit}")

    images = images.to(device, non_blocking=True)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(images)
        probabilities = torch.softmax(logits.float(), dim=1)

    if tuple(logits.shape) != (2, 5):
        raise RuntimeError(f"expected logits [2,5], got {tuple(logits.shape)}")
    if not torch.isfinite(logits).all() or not torch.isfinite(probabilities).all():
        raise RuntimeError("PAdapter produced non-finite logits/probabilities")
    if not torch.allclose(
        probabilities.sum(dim=1), torch.ones(2, device=device), atol=1e-4
    ):
        raise RuntimeError("class probabilities do not sum to one")

    report = {
        "status": "PASS",
        "scope": "validation-only forward smoke; no metric, optimizer, or checkpoint",
        "device": torch.cuda.get_device_name(device),
        "input_shape": list(images.shape),
        "logits_shape": list(logits.shape),
        "probability_row_sums": probabilities.sum(dim=1).cpu().tolist(),
        "sequence_length": model.sequence_length,
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "pretrained_load_audit": {
            "loaded_target_key_count": audit.get("loaded_target_key_count"),
            "required_backbone_target_keys_loaded": audit.get("required_backbone_target_keys_loaded"),
            "required_backbone_target_key_count": audit.get("required_backbone_target_key_count"),
            "missing_keys": audit.get("missing_keys", []),
            "unexpected_keys": audit.get("unexpected_keys", []),
        },
        "pretrained_sha256": sha256_file(checkpoint_path),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

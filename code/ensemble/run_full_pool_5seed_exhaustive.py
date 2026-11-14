"""Reduced-method 12-candidate, five-seed ensemble search and selected test run.

Validation predictions are loaded from cache when available, otherwise inferred
from local checkpoints on GPU. Ensemble fitting and search run on CPU. The
search enumerates every non-empty candidate subset and the methods fixed in
the ensemble protocol, using repeated patient-grouped 4-fold CV for learned
recipes. It averages each recipe's validation CV scores over candidate seeds
42--46, selects separate Accuracy and QWK Top-10 lists, then performs test
inference only for candidates in the deduplicated union of those lists.

Run with the repository venv:
    .venv/Scripts/python.exe code/ensemble/run_full_pool_5seed_exhaustive.py
Resume an interrupted campaign with --resume.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import multiprocessing
import os
import sys
import time
import traceback
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
BASELINES = CODE / "baselines"
sys.path.insert(0, str(BASELINES))
sys.path.insert(0, str(CODE))

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, Dataset

import run_local_two_candidate_ensemble as pilot

CSV_PATH = ROOT / "data" / "unified_xray_mri_label.csv"
MRI_ROOT = ROOT / "data" / "SAG_3D_DESS_v2_full" / "MRI_Numpy"
PRETRAINED_3DINO = ROOT / "pretrained" / "3dino_vit_weights.pth"
OUT_DEFAULT = ROOT / "output" / "local_ensemble_full_12_candidate_reduced_cpu_20261111"
SEEDS = (42, 43, 44, 45, 46)
CLASS_IDS = np.arange(5, dtype=np.int64)
EXPECTED_CSV_SHA256 = "b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a"

# These are exactly the non-Swin candidates defined in Sections 2 and 14 of
# ENSEMBLE_FULLFT_PEFT_OURS_PROTOCOL_20261107.md.
CANDIDATES = (
    {"key": "densenet_moco_full", "folder": "1. DenseNet121 MoCo full fine-tuning", "model": "densenet_moco_full", "model_aliases": ["densenet_moco_full", "densenet121_moco_full"], "family": "full_ft", "kind": "cnn", "backbone": "densenet121"},
    {"key": "resnet18_moco_full", "folder": "2. ResNet MoCo full fine-tuning", "model": "resnet18_moco_full", "family": "full_ft", "kind": "cnn", "backbone": "resnet18"},
    {"key": "3dino_native_full_ft", "folder": "3. native 3DINO full fine-tuning", "model": "3dino_vitl_native_full_ft", "family": "full_ft", "kind": "dino_full"},
    {"key": "vitl_imagenet21k_full_ft", "folder": "4. ViT-L ImageNet-21k full fine-tuning", "model": "vitl_imagenet21k_full_ft", "family": "full_ft", "kind": "vitl_full"},
    {"key": "3dino_adaptformer", "folder": "6. 3DINO + AdaptFormer", "model": "3dino_adaptformer", "family": "peft", "kind": "native_peft", "builder": "adaptformer"},
    {"key": "3dino_convpass", "folder": "7. 3DINO + ConvPass", "model": "3dino_convpass", "family": "peft", "kind": "native_peft", "builder": "convpass"},
    {"key": "3dino_dvpt", "folder": "8. 3DINO + DVPT", "model": "3dino_dvpt", "family": "peft", "kind": "native_peft", "builder": "dvpt"},
    {"key": "3dino_davpt_b2_c050", "folder": "9. 3DINO + DA-VPT", "model": "densetransformer_3dino", "family": "peft", "kind": "dino_adapter"},
    {"key": "3dino_densebus_concat", "folder": "10. 3DINO + DenseBus Concat", "model": "densetransformer_3dino", "family": "ours", "kind": "dino_adapter"},
    {"key": "3dino_densebus_weighted_sum", "folder": "11. 3DINO + DenseBus Weighted Sum", "model": "densetransformer_3dino", "family": "ours", "kind": "dino_adapter"},
    {"key": "3dino_densebus_concat_davpt", "folder": "12. 3DINO + DenseBus Concat + DA-VPT", "model": "densetransformer_3dino", "family": "ours", "kind": "dino_adapter"},
    {"key": "3dino_densebus_weighted_sum_davpt", "folder": "13. 3DINO + DenseBus Weighted Sum + DA-VPT", "model": "densetransformer_3dino", "family": "ours", "kind": "dino_adapter"},
)

STACKERS = (
    "logistic_c01", "mlp_tiny_h4_a1", "decision_tree_d2", "random_forest_64_d3",
)
FIXED_METHODS = ("hard_vote", "soft_mean", "soft_median")
LEARNED_WEIGHT_METHODS = ("weighted_soft", "weighted_soft_per_class")
ALL_METHODS = (*FIXED_METHODS, *LEARNED_WEIGHT_METHODS, *STACKERS)
METRIC_FIELDS = (
    "accuracy", "kappa", "auc_macro", "f1_macro", "mae",
    "rmse", "off_by_one_accuracy",
)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(json_safe(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def update_manifest(path: Path, manifest: dict[str, Any], status: str, phase: str, **extra: Any) -> None:
    manifest.update(extra)
    manifest["status"] = status
    manifest["phase"] = phase
    manifest["updated_utc"] = now_utc()
    write_json(path, manifest)


class IndexedDataset(Dataset):
    def __init__(self, dataset: Dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index: int):
        image, label = self.dataset[index]
        return image, label, index


class CNNFullFineTuneForInference(nn.Module):
    """Rebuild a complete MoCo-downstream CNN state without its init file."""

    def __init__(self, backbone: str, model_kwargs: dict[str, Any]):
        super().__init__()
        from densenet_MoCo.src.backbones import build_feature_encoder

        encoder_kwargs = dict(model_kwargs)
        encoder_kwargs.pop("backbone", None)
        self.encoder = build_feature_encoder(backbone, encoder_kwargs)
        self.classifier = nn.Linear(self.encoder.feature_dim, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder.forward_features(x))


def candidate_paths(candidate: dict[str, Any], seed: int) -> tuple[Path, Path, Path]:
    run = ROOT / "checkpoints" / candidate["folder"] / f"seed{seed}"
    return run, run / "meta.json", run / "best.pt"


def load_candidate_record(candidate: dict[str, Any], seed: int) -> dict[str, Any]:
    run_dir, meta_path, checkpoint = candidate_paths(candidate, seed)
    if not meta_path.is_file() or not checkpoint.is_file():
        raise FileNotFoundError(f"Missing candidate checkpoint or metadata: {run_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg = meta.get("config", {})
    allowed_names = candidate.get("model_aliases", [candidate["model"]])
    if meta.get("model_name") not in allowed_names:
        raise RuntimeError(f"model_name mismatch in {meta_path}: {meta.get('model_name')}")
    if int(cfg.get("seed", -1)) != seed:
        raise RuntimeError(f"seed mismatch in {meta_path}: {cfg.get('seed')}")
    if cfg.get("data_pipeline") != "ijepa_r1" or cfg.get("mode") != "ordinal" or int(cfg.get("num_classes", -1)) != 5:
        raise RuntimeError(f"Candidate is not R1/five-class in {meta_path}")
    if not isinstance(meta.get("model_kwargs"), dict):
        raise RuntimeError(f"model_kwargs missing from {meta_path}")
    partial_expected = candidate["kind"] in {"native_peft", "dino_adapter"}
    return {
        **candidate,
        "seed": seed,
        "actual_model_name": meta.get("model_name"),
        "run_dir": run_dir,
        "meta_path": meta_path,
        "checkpoint": checkpoint,
        "meta": meta,
        "config": cfg,
        "model_kwargs": meta["model_kwargs"],
        "partial_expected": partial_expected,
    }


def build_candidate_model(record: dict[str, Any]) -> tuple[nn.Module, dict[str, Any]]:
    from common.checkpoint import load_checkpoint

    kind = record["kind"]
    meta = record["meta"]
    kwargs = dict(record["model_kwargs"])
    cfg = SimpleNamespace(pretrained_path=str(PRETRAINED_3DINO), num_classes=5, model_kwargs=kwargs)
    if kind == "cnn":
        model = CNNFullFineTuneForInference(record["backbone"], kwargs)
    elif kind == "dino_full":
        from densetransformer_3dino.src.model import build_model
        model = build_model(cfg)
    elif kind == "vitl_full":
        from densetransformer.src.model import build_model
        # Full fine-tune checkpoint stores the complete ViT-L. The original
        # ImageNet-21k file is not needed to reconstruct this inference state.
        cfg.pretrained_path = None
        model = build_model(cfg)
    elif kind == "dino_adapter":
        from densetransformer_3dino.src.model import build_model
        model = build_model(cfg)
    elif kind == "native_peft":
        from densetransformer_3dino.src.native_peft import (
            build_adaptformer_model, build_convpass_model, build_dvpt_model,
        )
        builders = {
            "adaptformer": build_adaptformer_model,
            "convpass": build_convpass_model,
            "dvpt": build_dvpt_model,
        }
        model = builders[record["builder"]](cfg)
    else:
        raise ValueError(f"Unknown model kind {kind}")

    model, checkpoint_payload = load_checkpoint(
        model, str(record["checkpoint"]), device=torch.device("cpu"), strict=True, verbose=False,
    )
    is_partial = bool(checkpoint_payload.get("partial_model_state", False))
    if is_partial != bool(record["partial_expected"]):
        raise RuntimeError(
            f"Checkpoint state kind mismatch for {record['key']} seed{record['seed']}: "
            f"partial={is_partial}, expected={record['partial_expected']}"
        )
    model.eval()
    return model, checkpoint_payload


def load_splits(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    digest = sha256_file(csv_path)
    if digest != EXPECTED_CSV_SHA256:
        raise RuntimeError(f"Pinned CSV SHA256 mismatch: {digest}")
    frame = pd.read_csv(csv_path)
    needed = {"id", "side", "mri_path", "kl_grade", "subset"}
    missing = needed - set(frame.columns)
    if missing:
        raise RuntimeError(f"Dataset CSV missing fields {sorted(missing)}")
    split = frame["subset"].astype(str).str.strip().str.lower()
    val = frame.loc[split.isin({"val", "valid", "validation"})].copy().reset_index(drop=True)
    test = frame.loc[split.eq("test")].copy().reset_index(drop=True)
    for name, subset in (("validation", val), ("test", test)):
        if subset.empty or subset[["id", "side", "mri_path", "kl_grade"]].isna().any().any():
            raise RuntimeError(f"Invalid or empty {name} split")
        subset["kl_grade"] = subset["kl_grade"].astype(np.int64)
        if not set(subset["kl_grade"].unique()).issubset(set(CLASS_IDS.tolist())):
            raise RuntimeError(f"Unexpected class in {name} split")
        if subset["mri_path"].duplicated().any():
            raise RuntimeError(f"Duplicate MRI path in {name}")
    overlap = set(val["id"].astype(str)) & set(test["id"].astype(str))
    if overlap:
        raise RuntimeError(f"Patient leakage between validation and test: {sorted(overlap)[:8]}")
    return val, test, digest


def sample_ids(frame: pd.DataFrame) -> np.ndarray:
    return np.asarray([
        f"{r.id}:{r.side}:{r.mri_path}" for r in frame.itertuples(index=False)
    ], dtype=str)


def load_prediction_cache(path: Path, manifest_path: Path, expected: dict[str, Any], frame: pd.DataFrame) -> dict[str, np.ndarray] | None:
    if not path.is_file() or not manifest_path.is_file():
        return None
    cache_meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key, value in expected.items():
        if cache_meta.get(key) != value:
            raise RuntimeError(f"Cache provenance mismatch for {path.name}: {key}")
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    required = {"sample_ids", "patient_ids", "labels", "predictions", "probs", "logits"}
    if not required.issubset(out):
        raise RuntimeError(f"Cache missing {sorted(required - set(out))}: {path}")
    labels = frame["kl_grade"].to_numpy(dtype=np.int64)
    if not np.array_equal(out["sample_ids"].astype(str), sample_ids(frame)):
        raise RuntimeError(f"Cache sample ID order mismatch: {path}")
    if not np.array_equal(out["patient_ids"].astype(str), frame["id"].astype(str).to_numpy()):
        raise RuntimeError(f"Cache patient IDs mismatch: {path}")
    if not np.array_equal(out["labels"].astype(np.int64), labels):
        raise RuntimeError(f"Cache labels mismatch: {path}")
    probs = out["probs"]
    if probs.shape != (len(frame), 5) or not np.isfinite(probs).all() or not np.allclose(probs.sum(1), 1, atol=1e-5):
        raise RuntimeError(f"Cache probability array invalid: {path}")
    return out


def save_prediction_cache(path: Path, manifest_path: Path, arrays: dict[str, np.ndarray], provenance: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)
    write_json(manifest_path, {**provenance, "prediction_sha256": sha256_file(path)})


def make_loader(frame: pd.DataFrame, batch_size: int, workers: int = 0) -> DataLoader:
    from common.data import CustomDataset
    from ijepa.data import build_transforms

    _, eval_transform = build_transforms()
    ds = CustomDataset(frame.reset_index(drop=True), str(MRI_ROOT), eval_transform, mode="ordinal")
    return DataLoader(
        IndexedDataset(ds), batch_size=batch_size, shuffle=False, num_workers=workers,
        pin_memory=True, persistent_workers=workers > 0,
    )


def infer_frame(model: nn.Module, frame: pd.DataFrame, device: torch.device, batch_size: int) -> tuple[dict[str, np.ndarray], int]:
    # Retry the complete deterministic inference at smaller batches if this
    # particular 8-GB GPU cannot fit a ViT-L/native-3DINO batch of four.
    last_error: BaseException | None = None
    for bs in (batch_size, 2, 1):
        if bs > batch_size:
            continue
        try:
            loader = make_loader(frame, bs)
            logits_parts, labels_parts, index_parts = [], [], []
            model.eval()
            with torch.inference_mode():
                for images, labels, indices in loader:
                    images = images.to(device, non_blocking=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        logits = model(images)
                    if logits.shape != (images.shape[0], 5):
                        raise RuntimeError(f"Expected [B,5] logits; received {tuple(logits.shape)}")
                    logits_parts.append(logits.float().cpu().numpy())
                    labels_parts.append(labels.numpy().astype(np.int64))
                    index_parts.append(indices.numpy().astype(np.int64))
            order = np.concatenate(index_parts)
            if not np.array_equal(order, np.arange(len(frame))):
                raise RuntimeError("Inference order differs from the source CSV")
            logits_np = np.concatenate(logits_parts).astype(np.float32)
            probs = torch.softmax(torch.from_numpy(logits_np), dim=1).numpy().astype(np.float32)
            labels_np = np.concatenate(labels_parts).astype(np.int64)
            if not np.array_equal(labels_np, frame["kl_grade"].to_numpy(dtype=np.int64)):
                raise RuntimeError("Loader changed label order")
            return ({
                "sample_ids": sample_ids(frame),
                "patient_ids": frame["id"].astype(str).to_numpy(dtype=str),
                "sides": frame["side"].astype(str).to_numpy(dtype=str),
                "mri_paths": frame["mri_path"].astype(str).to_numpy(dtype=str),
                "labels": labels_np,
                "predictions": probs.argmax(axis=1).astype(np.int64),
                "probs": probs,
                "logits": logits_np,
            }, bs)
        except torch.cuda.OutOfMemoryError as exc:
            last_error = exc
            torch.cuda.empty_cache()
            print(f"  CUDA OOM at batch={bs}; retrying with a smaller batch", flush=True)
    if last_error is not None:
        raise last_error
    raise RuntimeError("No inference batch size succeeded")


def candidate_prediction(
    record: dict[str, Any], split_name: str, frame: pd.DataFrame, output_dir: Path,
    csv_hash: str, device: torch.device, eval_bs: int,
) -> dict[str, np.ndarray]:
    # Hash each immutable input once while building the run manifest. Rehashing
    # all 60 checkpoints again here made every resume appear stalled before its
    # first cache-hit log line.
    ckpt_hash = record["checkpoint_sha256"]
    meta_hash = record["meta_sha256"]
    cache = output_dir / "candidate_predictions" / split_name / f"{record['key']}_seed{record['seed']}.npz"
    cache_meta = cache.with_suffix(".manifest.json")
    provenance = {
        "candidate": record["key"], "seed": int(record["seed"]), "split": split_name,
        "checkpoint_sha256": ckpt_hash, "meta_sha256": meta_hash, "csv_sha256": csv_hash,
        "pretrained_3dino_sha256": record.get("pretrained_3dino_sha256"),
    }
    cached = load_prediction_cache(cache, cache_meta, provenance, frame)
    if cached is not None:
        print(f"  cache hit: {record['key']} seed{record['seed']} {split_name}", flush=True)
        return cached
    print(f"  infer: {record['key']} seed{record['seed']} {split_name}", flush=True)
    model, payload = build_candidate_model(record)
    model.to(device)
    if bool(payload.get("partial_model_state", False)) != bool(record["partial_expected"]):
        raise RuntimeError("Checkpoint trainable/full-state flag changed during load")
    prediction, actual_bs = infer_frame(model, frame, device, eval_bs)
    save_prediction_cache(cache, cache_meta, prediction, {
        **provenance, "inference_batch_size": actual_bs, "amp": "bfloat16",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
    })
    del model, payload
    if device.type == "cuda":
        torch.cuda.empty_cache()
    accuracy = float(np.mean(prediction["predictions"] == prediction["labels"]))
    expected_accuracy = record["meta"].get("best_val_acc")
    if split_name == "validation" and expected_accuracy is not None and abs(accuracy - float(expected_accuracy)) > 0.015:
        print(
            f"  NOTE: inferred validation accuracy {accuracy:.4f} differs from meta "
            f"{float(expected_accuracy):.4f} by >1.5pp for {record['key']} seed{record['seed']}",
            flush=True,
        )
    return prediction


def make_fold_metadata(validation: pd.DataFrame, csv_hash: str, output_dir: Path) -> dict[str, Any]:
    path = output_dir / "validation_grouped_stratified_4fold_repeats5_seed42-46.json"
    repeats = []
    seen: set[str] = set()
    y = validation["kl_grade"].to_numpy(dtype=np.int64)
    groups = validation["id"].astype(str).to_numpy()
    for repeat, split_seed in enumerate(SEEDS, start=1):
        folds = []
        heldout = []
        splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=int(split_seed))
        for fold, (fit_idx, val_idx) in enumerate(splitter.split(np.zeros(len(y)), y, groups), start=1):
            fit_idx, val_idx = np.sort(fit_idx), np.sort(val_idx)
            if set(groups[fit_idx]) & set(groups[val_idx]):
                raise RuntimeError("Patient leakage in grouped validation folds")
            if set(np.unique(y[fit_idx])) != set(CLASS_IDS) or set(np.unique(y[val_idx])) != set(CLASS_IDS):
                raise RuntimeError(f"A fold is missing a KL class: repeat={repeat}, fold={fold}")
            heldout.extend(val_idx.tolist())
            folds.append({"fold": fold, "fit_indices": fit_idx.tolist(), "validation_indices": val_idx.tolist()})
        if sorted(heldout) != list(range(len(y))):
            raise RuntimeError(f"CV repeat {repeat} does not hold out every case once")
        digest = hashlib.sha256(json.dumps([f["validation_indices"] for f in folds], separators=(",", ":")).encode()).hexdigest()
        if digest in seen:
            raise RuntimeError(f"Duplicate CV partition at repeat {repeat}")
        seen.add(digest)
        repeats.append({"repeat": repeat, "split_seed": int(split_seed), "partition_sha256": digest, "folds": folds})
    payload = {
        "purpose": "fresh exhaustive ensemble search; patient-grouped stratified CV on fixed R1 validation predictions",
        "csv_sha256": csv_hash, "validation_rows": len(validation),
        "validation_patients": int(validation["id"].nunique()), "group_column": "id",
        "stratification_column": "kl_grade", "n_splits": 4, "n_repeats": 5,
        "split_seeds": list(SEEDS), "repeats": repeats,
    }
    write_json(path, payload)
    return payload


def metric_bundle(labels: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    if torch.is_tensor(probs):
        probs = probs.detach().float().cpu().numpy()
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.clip(probs, 1e-12, None)
    probs /= probs.sum(axis=1, keepdims=True)
    pred = probs.argmax(axis=1)
    from common.metrics import compute_comprehensive_metrics
    metrics = compute_comprehensive_metrics(pred, labels, probs, test_loss=0.0)
    return {k: json_safe(metrics.get(k)) for k in (
        "accuracy", "kappa", "auc_macro", "auc_per_class", "f1_macro", "mae", "rmse",
        "off_by_one_accuracy", "confusion_matrix", "per_class_metrics", "per_class_accuracy",
    )} | {"predictions": pred, "probs": probs}


def soft_mean(probabilities: np.ndarray) -> np.ndarray:
    # Inputs use [N, M, C]: average the candidate axis, retaining patients.
    if torch.is_tensor(probabilities):
        return probabilities.mean(dim=1)
    return np.asarray(probabilities, dtype=np.float64).mean(axis=1)


def soft_median(probabilities: np.ndarray) -> np.ndarray:
    # Inputs use [N, M, C]: take the per-patient, per-class median across models.
    if torch.is_tensor(probabilities):
        q = torch.quantile(probabilities, 0.5, dim=1, interpolation="linear")
        return q / q.sum(dim=1, keepdim=True).clamp_min(1e-15)
    q = np.median(np.asarray(probabilities, dtype=np.float64), axis=1)
    q /= np.clip(q.sum(axis=1, keepdims=True), 1e-15, None)
    return q


def hard_vote(probabilities: np.ndarray) -> np.ndarray:
    if torch.is_tensor(probabilities):
        labels = probabilities.argmax(dim=2)
        onehot = torch.nn.functional.one_hot(labels, num_classes=5).to(probabilities.dtype)
        votes = onehot.sum(dim=1)
        tie_score = votes + 1e-12 * probabilities.mean(dim=1)
        return tie_score / tie_score.sum(dim=1, keepdim=True)
    p = np.asarray(probabilities, dtype=np.float64)
    labels = p.argmax(axis=2)
    onehot = np.eye(5, dtype=np.float64)[labels]
    votes = onehot.sum(axis=1)
    # Deterministic tie-break: average component probability, then lowest KL.
    tie_score = votes + 1e-12 * p.mean(axis=1)
    return tie_score / tie_score.sum(axis=1, keepdims=True)


def _nll(y: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-15, 1.0)
    return float(-np.log(p[np.arange(len(y)), y]).mean())


def fit_weighted_soft(y: np.ndarray, probabilities: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit candidate weights on the simplex by minimizing NLL with SLSQP."""
    p = np.asarray(probabilities, dtype=np.float64)
    n_models = p.shape[1]
    if n_models == 1:
        return np.ones(1), {"success": True, "nll": _nll(y, p[:, 0, :]), "iterations": 0}

    def objective(w: np.ndarray) -> float:
        return _nll(y, np.einsum("m,nmc->nc", w, p, optimize=True))

    def gradient(w: np.ndarray) -> np.ndarray:
        mixed = np.einsum("m,nmc->nc", w, p, optimize=True)
        selected = p[np.arange(len(y)), :, y]
        return -np.mean(selected / np.clip(mixed[np.arange(len(y)), y, None], 1e-15, None), axis=0)

    result = minimize(
        objective, np.full(n_models, 1.0 / n_models), jac=gradient,
        method="SLSQP", bounds=[(0.0, 1.0)] * n_models,
        constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - 1), "jac": lambda w: np.ones_like(w)}],
        options={"maxiter": 300, "ftol": 1e-10, "disp": False},
    )
    weights = np.clip(np.asarray(result.x, dtype=np.float64), 0.0, 1.0)
    weights /= weights.sum() if weights.sum() > 0 else 1.0
    return weights, {"success": bool(result.success), "message": str(result.message), "nll": objective(weights), "iterations": int(result.nit)}


def fit_weighted_soft_per_class(y: np.ndarray, probabilities: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit one candidate-weight simplex per KL output class."""
    p = np.asarray(probabilities, dtype=np.float64)
    n_models = p.shape[1]
    if n_models == 1:
        return np.ones((5, 1)), {"success": True, "nll": _nll(y, p[:, 0, :]), "iterations": 0}

    def unpack(flat: np.ndarray) -> np.ndarray:
        return flat.reshape(5, n_models)

    def objective(flat: np.ndarray) -> float:
        w = unpack(flat)
        q = np.einsum("km,nmk->nk", w, p, optimize=True)
        q /= np.clip(q.sum(axis=1, keepdims=True), 1e-15, None)
        return _nll(y, q)

    def gradient(flat: np.ndarray) -> np.ndarray:
        w = unpack(flat)
        q_raw = np.einsum("km,nmk->nk", w, p, optimize=True)
        sums = np.clip(q_raw.sum(axis=1), 1e-15, None)
        q_y = np.clip(q_raw[np.arange(len(y)), y], 1e-15, None)
        grad = p.transpose(0, 2, 1) / sums[:, None, None]
        grad[np.arange(len(y)), y, :] -= p[np.arange(len(y)), :, y] / q_y[:, None]
        return grad.mean(axis=0).reshape(-1)

    eq = np.zeros((5, 5, n_models), dtype=np.float64)
    for cls in range(5):
        eq[cls, cls, :] = 1.0
    initial = np.full((5, n_models), 1.0 / n_models, dtype=np.float64)
    result = minimize(
        objective, initial.reshape(-1), jac=gradient, method="SLSQP",
        bounds=[(0.0, 1.0)] * (5 * n_models),
        constraints=[{"type": "eq", "fun": lambda flat: unpack(flat).sum(axis=1) - 1.0, "jac": lambda flat: eq.reshape(5, -1)}],
        options={"maxiter": 300, "ftol": 1e-9, "disp": False},
    )
    weights = np.clip(unpack(result.x), 0.0, 1.0)
    totals = weights.sum(axis=1, keepdims=True)
    weights = np.divide(weights, totals, out=initial.copy(), where=totals > 1e-12)
    return weights, {"success": bool(result.success), "message": str(result.message), "nll": objective(weights.reshape(-1)), "iterations": int(result.nit)}


def apply_weighted_soft(probabilities: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.einsum("m,nmc->nc", np.asarray(weights), np.asarray(probabilities), optimize=True)


def apply_weighted_soft_per_class(probabilities: np.ndarray, weights: np.ndarray) -> np.ndarray:
    p = np.asarray(probabilities, dtype=np.float64)
    q = np.einsum("km,nmk->nk", np.asarray(weights), p, optimize=True)
    return q / np.clip(q.sum(axis=1, keepdims=True), 1e-15, None)


def make_estimator(method: str, seed: int):
    if method == "logistic_c01":
        return LogisticRegression(C=0.1, penalty="l2", solver="lbfgs", max_iter=2000, random_state=seed)
    if method == "mlp_tiny_h4_a1":
        return MLPClassifier(hidden_layer_sizes=(4,), activation="relu", solver="lbfgs", alpha=1.0, max_iter=500, random_state=seed)
    if method == "decision_tree_d2":
        return DecisionTreeClassifier(max_depth=2, min_samples_leaf=20, random_state=seed)
    if method == "random_forest_64_d3":
        return RandomForestClassifier(n_estimators=64, max_depth=3, min_samples_leaf=10, max_features=1.0, n_jobs=1, random_state=seed)
    raise ValueError(method)


def estimator_predict_proba(model: Any, x: np.ndarray) -> np.ndarray:
    raw = model.predict_proba(x)
    out = np.zeros((len(x), 5), dtype=np.float64)
    for col, label in enumerate(model.classes_):
        out[:, int(label)] = raw[:, col]
    out /= np.clip(out.sum(axis=1, keepdims=True), 1e-15, None)
    return out


def config_id(members: tuple[int, ...], method: str) -> str:
    member_keys = [CANDIDATES[i]["key"] for i in members]
    payload = json.dumps({"members": member_keys, "method": method}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def stage_for(members: tuple[int, ...]) -> str:
    families = {CANDIDATES[i]["family"] for i in members}
    if families == {"full_ft"}:
        return "Full-FT-only"
    if "full_ft" not in families:
        return "PEFT/Ours-only"
    return "Hybrid"


def methods_for(n_models: int) -> tuple[str, ...]:
    if n_models == 1:
        return ("single_model",)
    return (*FIXED_METHODS, *LEARNED_WEIGHT_METHODS, *STACKERS)


def combine_static(method: str, probs: np.ndarray) -> np.ndarray:
    if method == "single_model":
        return probs[:, 0, :]
    if method == "hard_vote":
        return hard_vote(probs)
    if method == "soft_mean":
        return soft_mean(probs)
    if method == "soft_median":
        return soft_median(probs)
    raise ValueError(method)


def evaluate_config_cv(
    members: tuple[int, ...], method: str, probs_by_seed: dict[int, np.ndarray],
    labels: np.ndarray, folds_payload: dict[str, Any],
) -> dict[str, Any]:
    n_models = len(members)
    member_keys = [CANDIDATES[i]["key"] for i in members]
    per_seed: dict[str, Any] = {}
    static = method in {"single_model", *FIXED_METHODS}
    for seed in SEEDS:
        p_all = np.transpose(probs_by_seed[seed][list(members)], (1, 0, 2)).astype(np.float64, copy=False)
        repeat_metrics: list[dict[str, float]] = []
        if static:
            bundle = metric_bundle(labels, combine_static(method, p_all))
            base = {m: float(bundle[m]) if bundle.get(m) is not None else float("nan") for m in METRIC_FIELDS}
            repeat_metrics = [dict(base) for _ in folds_payload["repeats"]]
        else:
            for repeat in folds_payload["repeats"]:
                oof = np.zeros((len(labels), 5), dtype=np.float64)
                seen = np.zeros(len(labels), dtype=np.int8)
                for fold in repeat["folds"]:
                    fit_idx = np.asarray(fold["fit_indices"], dtype=np.int64)
                    val_idx = np.asarray(fold["validation_indices"], dtype=np.int64)
                    p_fit, p_val = p_all[fit_idx], p_all[val_idx]
                    y_fit = labels[fit_idx]
                    if method == "weighted_soft":
                        weights, _ = fit_weighted_soft(y_fit, p_fit)
                        predicted = apply_weighted_soft(p_val, weights)
                    elif method == "weighted_soft_per_class":
                        weights, _ = fit_weighted_soft_per_class(y_fit, p_fit)
                        predicted = apply_weighted_soft_per_class(p_val, weights)
                    else:
                        x_fit = p_fit.reshape(len(fit_idx), n_models * 5)
                        x_val = p_val.reshape(len(val_idx), n_models * 5)
                        with warnings.catch_warnings():
                            warnings.filterwarnings("ignore", category=UserWarning)
                            warnings.filterwarnings("ignore", category=RuntimeWarning)
                            estimator = make_estimator(method, seed=42)
                            estimator.fit(x_fit, y_fit)
                        predicted = estimator_predict_proba(estimator, x_val)
                    oof[val_idx] = predicted
                    seen[val_idx] += 1
                if not np.all(seen == 1):
                    raise RuntimeError(f"OOF coverage invalid for {config_id(members, method)} seed{seed}")
                bundle = metric_bundle(labels, oof)
                repeat_metrics.append({m: float(bundle[m]) if bundle.get(m) is not None else float("nan") for m in METRIC_FIELDS})
        per_seed[str(seed)] = {
            "repeat_scores": repeat_metrics,
            "metrics": {
                metric: float(np.nanmean([row[metric] for row in repeat_metrics]))
                for metric in METRIC_FIELDS
            },
            "repeat_sd": {
                metric: float(np.nanstd([row[metric] for row in repeat_metrics], ddof=1))
                for metric in METRIC_FIELDS
            },
        }
    aggregate: dict[str, Any] = {}
    for metric in METRIC_FIELDS:
        values = np.asarray([per_seed[str(s)]["metrics"][metric] for s in SEEDS], dtype=np.float64)
        aggregate[f"val_{metric}_mean"] = float(np.nanmean(values))
        aggregate[f"val_{metric}_sd_across_seeds"] = float(np.nanstd(values, ddof=1))
        aggregate[f"val_{metric}_mean_repeat_sd"] = float(np.nanmean([
            per_seed[str(s)]["repeat_sd"][metric] for s in SEEDS
        ]))
    return {
        "config_id": config_id(members, method),
        "members": member_keys,
        "member_indices": list(members),
        "n_members": n_models,
        "stage": stage_for(members),
        "method": method,
        "per_seed": per_seed,
        **aggregate,
    }


_CV_PROCESS_STATE: tuple[dict[int, np.ndarray], np.ndarray, dict[str, Any]] | None = None
_CV_PROCESS_THREAD_LIMITER = None


def initialize_cv_process_worker(
    probs_by_seed: dict[int, np.ndarray], labels: np.ndarray,
    folds_payload: dict[str, Any],
) -> None:
    """Install read-only CV inputs once in each spawned worker process."""
    global _CV_PROCESS_STATE, _CV_PROCESS_THREAD_LIMITER
    _CV_PROCESS_STATE = (probs_by_seed, labels, folds_payload)
    _CV_PROCESS_THREAD_LIMITER = threadpool_limits(limits=1)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch may have initialized its interop pool during module import.
        pass


def evaluate_config_cv_in_process(members: tuple[int, ...], method: str) -> dict[str, Any]:
    if _CV_PROCESS_STATE is None:
        raise RuntimeError("CV process worker was not initialized")
    probs_by_seed, labels, folds_payload = _CV_PROCESS_STATE
    return evaluate_config_cv(members, method, probs_by_seed, labels, folds_payload)


def enumerate_configs() -> list[tuple[tuple[int, ...], str]]:
    out = []
    for size in range(1, len(CANDIDATES) + 1):
        for members in itertools.combinations(range(len(CANDIDATES)), size):
            for method in methods_for(size):
                out.append((members, method))
    return out


def load_completed_config_ids(journal: Path, valid_config_ids: set[str]) -> tuple[set[str], int, int, bool]:
    """Read checkpoint IDs, count duplicates, and remove only a torn final row."""
    done: set[str] = set()
    row_count = 0
    duplicate_rows = 0
    repaired_partial_row = False
    if not journal.is_file():
        return done, row_count, duplicate_rows, repaired_partial_row

    with journal.open("rb+") as f:
        while True:
            row_start = f.tell()
            raw = f.readline()
            if not raw:
                break
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                if not raw.endswith(b"\n"):
                    f.seek(row_start)
                    f.truncate()
                    f.flush()
                    os.fsync(f.fileno())
                    repaired_partial_row = True
                    break
                raise ValueError(f"Invalid completed row in {journal} near byte {row_start}")

            cid = row.get("config_id")
            if cid not in valid_config_ids:
                raise ValueError(f"Unknown config_id in {journal}: {cid!r}")
            row_count += 1
            if cid in done:
                duplicate_rows += 1
            else:
                done.add(cid)

            if not raw.endswith(b"\n"):
                f.seek(0, os.SEEK_END)
                f.write(b"\n")
                f.flush()
                os.fsync(f.fileno())
                break
    return done, row_count, duplicate_rows, repaired_partial_row


def save_jsonl_append(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(json_safe(row), separators=(",", ":"), ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def plot_confusion(cm: np.ndarray, title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ConfusionMatrixDisplay(cm, display_labels=["KL0", "KL1", "KL2", "KL3", "KL4"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d",
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fit_full_recipe(method: str, p_val: np.ndarray, y_val: np.ndarray, seed: int) -> tuple[Any, dict[str, Any]]:
    n_models = p_val.shape[1]
    if method == "weighted_soft":
        w, info = fit_weighted_soft(y_val, p_val)
        return w, {"weights": w.tolist(), **info}
    if method == "weighted_soft_per_class":
        w, info = fit_weighted_soft_per_class(y_val, p_val)
        return w, {"weights_by_kl": w.tolist(), **info}
    x = p_val.reshape(len(y_val), n_models * 5)
    estimator = make_estimator(method, seed=42)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimator.fit(x, y_val)
    return estimator, {
        "parameters": estimator.get_params(deep=False),
        "classes": np.asarray(estimator.classes_, dtype=int).tolist(),
        "warnings": [str(w.message) for w in caught],
        "fit_samples": int(len(y_val)),
        "fit_seed": int(seed),
    }


def apply_full_recipe(method: str, recipe: Any, probabilities: np.ndarray) -> np.ndarray:
    if method in {"single_model", *FIXED_METHODS}:
        return combine_static(method, probabilities)
    if method == "weighted_soft":
        return apply_weighted_soft(probabilities, recipe)
    if method == "weighted_soft_per_class":
        return apply_weighted_soft_per_class(probabilities, recipe)
    x = probabilities.reshape(len(probabilities), probabilities.shape[1] * 5)
    return estimator_predict_proba(recipe, x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--cv-results", type=Path, default=None, help="resume/rank from an alternate CV JSONL journal")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--search-workers", type=int, default=4)
    parser.add_argument("--limit-configs", type=int, default=0, help="diagnostic limit; 0 means all combinations")
    parser.add_argument("--search-only", action="store_true", help="finish validation ranking without test inference")
    parser.add_argument("--preflight-only", action="store_true", help="strict-load all 60 checkpoints; do not infer or search")
    args = parser.parse_args()
    if args.eval_batch_size < 1 or args.search_workers < 1:
        parser.error("batch size and search workers must be positive")
    out_dir = args.out_dir.resolve()
    manifest_path = out_dir / "run_manifest.json"
    if out_dir.exists() and any(out_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"Output directory is non-empty; pass --resume to continue: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not CSV_PATH.is_file() or not MRI_ROOT.is_dir() or not PRETRAINED_3DINO.is_file():
        raise FileNotFoundError("Required local CSV, MRI root, or 3DINO weights are missing")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this requested campaign")
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    validation, test_frame, csv_hash = load_splits(CSV_PATH)
    records_by_seed: dict[int, list[dict[str, Any]]] = {}
    candidate_manifest: dict[str, Any] = {}
    print(
        "Preparing candidate provenance: hashing checkpoint/pretrained inputs once; "
        "cached predictions and completed CV rows will be reused on resume.",
        flush=True,
    )
    pretrained_3dino_hash = sha256_file(PRETRAINED_3DINO)
    for seed in SEEDS:
        records_by_seed[seed] = []
        for candidate in CANDIDATES:
            record = load_candidate_record(candidate, seed)
            records_by_seed[seed].append(record)
            record["checkpoint_sha256"] = sha256_file(record["checkpoint"])
            record["meta_sha256"] = sha256_file(record["meta_path"])
            record["pretrained_3dino_sha256"] = (
                pretrained_3dino_hash
                if record["kind"] in {"dino_full", "dino_adapter", "native_peft"}
                else None
            )
            candidate_manifest[f"{candidate['key']}_seed{seed}"] = {
                "checkpoint": str(record["checkpoint"].relative_to(ROOT)),
                "checkpoint_sha256": record["checkpoint_sha256"],
                "meta": str(record["meta_path"].relative_to(ROOT)),
                "meta_sha256": record["meta_sha256"],
                "model_name": record["model"], "family": record["family"],
                "partial_state_expected": record["partial_expected"],
                "best_val_acc_from_meta": record["meta"].get("best_val_acc"),
                "best_val_kappa_from_meta": record["meta"].get("best_val_kappa"),
            }
    folds_payload = make_fold_metadata(validation, csv_hash, out_dir)
    expected_manifest = {
        "campaign": "all nonempty subsets of 12 non-Swin candidate models; reduced ensemble method set; five matched seeds",
        "created_utc": now_utc(), "seeds": list(SEEDS), "csv_sha256": csv_hash,
        "n_candidates": len(CANDIDATES), "n_nonempty_subsets": (2 ** len(CANDIDATES) - 1),
        "candidate_models": [c["key"] for c in CANDIDATES],
        "candidate_families": {c["key"]: c["family"] for c in CANDIDATES},
        "limit_configs": int(args.limit_configs),
        "search_only": bool(args.search_only), "search_workers": int(args.search_workers),
        "search_executor": "ProcessPoolExecutor with bounded first-completed refill",
        "search_worker_native_threads": 1,
        "methods": list(ALL_METHODS), "singletons_method": "single_model",
        "methods_for_multi_model_subsets": list(ALL_METHODS),
        "method_count": len(ALL_METHODS),
        "compute_backend": {
            "ensemble_search": "NumPy/SciPy/scikit-learn on CPU",
            "candidate_inference": "PyTorch CUDA when a candidate prediction cache is missing",
            "data_loader_workers": 0,
        },
        "cpu_search_workers": int(args.search_workers),
        "meta_learner_specs": {
            "weighted_soft": "NLL simplex fit by SciPy SLSQP, maxiter=300",
            "weighted_soft_per_class": "class-specific NLL simplex fits by SciPy SLSQP, maxiter=300",
            "logistic_c01": "scikit-learn multinomial logistic, L2 C=0.1, lbfgs, max_iter=2000, CPU",
            "mlp_tiny_h4_a1": "scikit-learn one hidden layer of 4 ReLU units, L2 alpha=1, lbfgs, max_iter=500, CPU",
            "decision_tree_d2": "scikit-learn max_depth=2, min_samples_leaf=20, random_state=42, CPU",
            "random_forest_64_d3": "64 trees, max_depth=3, min_samples_leaf=10, max_features=1.0, n_jobs=1, random_state=42, CPU",
        },
        "soft_median_note": "For two member models, the elementwise median equals the arithmetic mean; both requested method labels are retained.",
        "weighted_soft_per_class": "one method applied to all candidate subsets; per KL grade, candidate weights form a simplex, followed by row normalization",
        "selection": "separate Top 10 by mean patient-grouped repeated-4-fold-CV Accuracy and QWK, averaged first over five repeats within each candidate seed and then over seeds 42-46",
        "overlap_policy": "deduplicate a configuration appearing in both Top-10 lists; evaluate it once on test per matched seed",
        "test_policy": "no test candidate inference until the validation Top-10 union has been frozen",
        "cv_split_seeds": list(SEEDS), "cv_folds": 4, "cv_repeats": 5,
        "validation_rows": len(validation), "validation_patients": int(validation["id"].nunique()),
        "test_rows": len(test_frame), "test_patients": int(test_frame["id"].nunique()),
        "test_patient_overlap_with_validation": 0,
        "device": torch.cuda.get_device_name(device), "eval_batch_size_requested": args.eval_batch_size,
        "checkpoint_selection_caveat": "Each candidate checkpoint was itself validation-selected; CV scores condition on those checkpoints and do not undo checkpoint-selection dependence.",
        "test_results_used_for_selection": False,
        "candidate_checkpoints": candidate_manifest,
    }
    if manifest_path.is_file():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        for field in ("csv_sha256", "seeds", "candidate_models", "methods", "n_candidates", "limit_configs", "search_only", "search_workers", "meta_learner_specs", "compute_backend"):
            if prior.get(field) != expected_manifest.get(field):
                raise RuntimeError(f"Resume manifest conflicts on {field}")
        manifest = prior
        manifest["search_executor"] = expected_manifest["search_executor"]
        manifest["search_worker_native_threads"] = expected_manifest["search_worker_native_threads"]
    else:
        manifest = expected_manifest
        update_manifest(manifest_path, manifest, "running", "preflight")

    if args.preflight_only:
        for seed in SEEDS:
            for record in records_by_seed[seed]:
                print(f"Strict-loading {record['key']} seed{seed}", flush=True)
                model, payload = build_candidate_model(record)
                del model, payload
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        print(f"Preflight passed for {len(CANDIDATES) * len(SEEDS)} checkpoints")
        return

    try:
        update_manifest(manifest_path, manifest, "running", "validation_inference")
        val_probs: dict[int, np.ndarray] = {}
        for seed in SEEDS:
            arrs = []
            for record in records_by_seed[seed]:
                prediction = candidate_prediction(record, "validation", validation, out_dir, csv_hash, device, args.eval_batch_size)
                arrs.append(prediction["probs"])
            val_probs[seed] = np.stack(arrs, axis=0)
        update_manifest(manifest_path, manifest, "running", "validation_exhaustive_search", validation_predictions_cached=True)

        configs = enumerate_configs()
        if args.limit_configs:
            configs = configs[:args.limit_configs]
        config_index_by_id = {
            config_id(members, method): index
            for index, (members, method) in enumerate(configs)
        }
        journal = args.cv_results.resolve() if args.cv_results else out_dir / "cv_config_results.jsonl"
        done, journal_rows, duplicate_rows, repaired_partial_row = load_completed_config_ids(
            journal, set(config_index_by_id),
        )
        stop_path = out_dir / "STOP_ENSEMBLE"
        if stop_path.is_file():
            stop_path.unlink()
        if not args.resume and journal_rows:
            raise RuntimeError("Checkpoint journal exists; pass --resume to avoid rerunning saved configurations")
        done_indices: set[int] = {config_index_by_id[cid] for cid in done}
        pending = [(members, method) for members, method in configs if config_id(members, method) not in done]
        # The JSONL journal is the authoritative per-configuration checkpoint.
        # Bring the summary manifest in sync immediately, including after an
        # interruption between periodic progress reports.
        update_manifest(
            manifest_path, manifest, "running", "validation_exhaustive_search",
            validation_predictions_cached=True, completed_configs=len(done),
            total_configs=len(configs), checkpoint_file=str(journal.relative_to(ROOT)),
            journal_rows=journal_rows, journal_duplicate_rows=duplicate_rows,
            journal_trailing_partial_row_repaired=repaired_partial_row,
            contiguous_forward_next_index=next((i for i in range(len(configs)) if i not in done_indices), len(configs)),
        )
        print(
            f"Journal audit: {journal_rows} rows; {len(done)} unique config IDs; "
            f"{duplicate_rows} duplicate rows; trailing partial row repaired={repaired_partial_row}",
            flush=True,
        )
        y = validation["kl_grade"].to_numpy(dtype=np.int64)
        print(
            f"Exhaustive search: {len(configs)} configurations; {len(done)} already checkpointed; "
            f"{len(pending)} remain; {args.search_workers} CPU worker processes",
            flush=True,
        )
        completed = len(done)
        initial_completed = completed
        next_progress_report = (completed // 100 + 1) * 100
        start = time.monotonic()
        pending_iter = iter(pending)
        # Keep a bounded queue so idle workers can take another configuration
        # immediately, without waiting for an entire fixed-size batch to drain.
        max_in_flight = max(1, args.search_workers * 2)
        print(
            f"Executor: ProcessPoolExecutor; max in flight={max_in_flight}; "
            "each result is fsynced before its replacement task is submitted",
            flush=True,
        )
        with threadpool_limits(limits=1):
            with ProcessPoolExecutor(
                max_workers=args.search_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize_cv_process_worker,
                initargs=(val_probs, y, folds_payload),
            ) as pool:
                in_flight = {}
                stop_requested = False

                def submit_next() -> bool:
                    nonlocal stop_requested
                    if stop_path.is_file():
                        if not stop_requested:
                            print("Stop requested; draining and checkpointing in-flight configurations.", flush=True)
                        stop_requested = True
                        return False
                    try:
                        members, method = next(pending_iter)
                    except StopIteration:
                        return False
                    future = pool.submit(evaluate_config_cv_in_process, members, method)
                    in_flight[future] = (members, method)
                    return True

                for _ in range(min(max_in_flight, len(pending))):
                    submit_next()

                while in_flight:
                    finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                    for future in finished:
                        in_flight.pop(future)
                        row = future.result()
                        save_jsonl_append(journal, row)
                        journal_rows += 1
                        done.add(row["config_id"])
                        done_indices.add(config_index_by_id[row["config_id"]])
                        completed += 1

                        if completed >= next_progress_report or completed >= len(configs):
                            elapsed = time.monotonic() - start
                            rate = (completed - initial_completed) / max(elapsed, 1e-6)
                            forward_next = 0
                            while forward_next in done_indices:
                                forward_next += 1
                            print(
                                f"CV configs {completed}/{len(configs)}; {rate:.2f} cfg/s; "
                                f"contiguous forward next index {forward_next}; elapsed {elapsed/3600:.2f} h",
                                flush=True,
                            )
                            update_manifest(
                                manifest_path, manifest, "running", "validation_exhaustive_search",
                                completed_configs=completed, total_configs=len(configs),
                                contiguous_forward_next_index=forward_next, journal_rows=journal_rows,
                            )
                            next_progress_report = (completed // 100 + 1) * 100

                        # Persist first, then immediately replace this finished
                        # task so the executor has no batch-boundary barrier.
                        submit_next()
        if stop_requested:
            forward_next = 0
            while forward_next in done_indices:
                forward_next += 1
            update_manifest(
                manifest_path, manifest, "stopped", "validation_exhaustive_search",
                completed_configs=len(done), total_configs=len(configs),
                pending_configs=len(configs) - len(done),
                contiguous_forward_next_index=forward_next, journal_rows=journal_rows,
            )
            print(
                f"Stopped cleanly after draining workers; {len(done)}/{len(configs)} configs checkpointed.",
                flush=True,
            )
            return
        update_manifest(manifest_path, manifest, "running", "validation_exhaustive_search", completed_configs=completed, total_configs=len(configs))

        rows: list[dict[str, Any]] = []
        with journal.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        if len(rows) != len(configs):
            raise RuntimeError(f"Search journal has {len(rows)} results; expected {len(configs)}")
        result_frame = pd.DataFrame([{k: v for k, v in row.items() if k != "per_seed"} for row in rows])
        result_frame.to_csv(out_dir / "validation_cv_all_configurations.csv", index=False)
        write_json(out_dir / "validation_cv_all_configurations.json", {"rows": rows})

        by_accuracy = result_frame.sort_values(
            ["val_accuracy_mean", "val_kappa_mean", "val_auc_macro_mean", "val_f1_macro_mean", "config_id"],
            ascending=[False, False, False, False, True], kind="mergesort",
        ).head(10)
        by_kappa = result_frame.sort_values(
            ["val_kappa_mean", "val_accuracy_mean", "val_auc_macro_mean", "val_f1_macro_mean", "config_id"],
            ascending=[False, False, False, False, True], kind="mergesort",
        ).head(10)
        selected_ids = list(dict.fromkeys([*by_accuracy["config_id"].tolist(), *by_kappa["config_id"].tolist()]))
        selected_rows = {row["config_id"]: row for row in rows if row["config_id"] in set(selected_ids)}
        top_acc = by_accuracy.to_dict(orient="records")
        top_qwk = by_kappa.to_dict(orient="records")
        write_json(out_dir / "top10_by_accuracy.json", {"ranking_metric": "mean repeated grouped-CV Accuracy over seeds 42-46", "configs": top_acc})
        write_json(out_dir / "top10_by_kappa.json", {"ranking_metric": "mean repeated grouped-CV QWK over seeds 42-46", "configs": top_qwk})
        write_json(out_dir / "top20_union.json", {
            "accuracy_top10_ids": by_accuracy["config_id"].tolist(),
            "kappa_top10_ids": by_kappa["config_id"].tolist(),
            "deduplicated_config_ids": selected_ids,
            "n_unique_configs": len(selected_ids),
            "configs": [selected_rows[cid] for cid in selected_ids],
        })
        if args.search_only:
            update_manifest(
                manifest_path, manifest, "complete", "validation_search_only_complete",
                validation_search_complete=True, test_inference_skipped=True,
                completed_configs=len(configs), total_configs=len(configs),
            )
            print(f"Validation search complete; test inference intentionally skipped. Outputs: {out_dir}", flush=True)
            return
        update_manifest(manifest_path, manifest, "running", "test_inference", validation_search_complete=True, top10_accuracy_ids=by_accuracy["config_id"].tolist(), top10_kappa_ids=by_kappa["config_id"].tolist(), selected_union_size=len(selected_ids))

        selected = [selected_rows[cid] for cid in selected_ids]
        union_indices = sorted({int(i) for row in selected for i in row["member_indices"]})
        test_probs: dict[int, dict[int, np.ndarray]] = {s: {} for s in SEEDS}
        for seed in SEEDS:
            for idx in union_indices:
                record = records_by_seed[seed][idx]
                prediction = candidate_prediction(record, "test", test_frame, out_dir, csv_hash, device, args.eval_batch_size)
                test_probs[seed][idx] = prediction["probs"]

        update_manifest(manifest_path, manifest, "running", "selected_test_evaluation", candidate_test_inference_complete=True)
        test_rows: list[dict[str, Any]] = []
        for selection_order, row in enumerate(selected, start=1):
            members = tuple(int(i) for i in row["member_indices"])
            method = row["method"]
            cid = row["config_id"]
            config_dir = out_dir / "selected_test" / cid
            member_keys = [CANDIDATES[i]["key"] for i in members]
            for seed in SEEDS:
                p_val = np.transpose(val_probs[seed][list(members)], (1, 0, 2)).astype(np.float64)
                p_test = np.stack([test_probs[seed][i] for i in members], axis=1).astype(np.float64)
                y_val = validation["kl_grade"].to_numpy(dtype=np.int64)
                y_test = test_frame["kl_grade"].to_numpy(dtype=np.int64)
                recipe: Any = None
                recipe_meta: dict[str, Any] = {"fit_required": method not in {"single_model", *FIXED_METHODS}}
                if recipe_meta["fit_required"]:
                    recipe, fit_meta = fit_full_recipe(method, p_val, y_val, seed)
                    recipe_meta.update(fit_meta)
                else:
                    recipe_meta.update({"fit_required": False, "fit_split": "fixed recipe"})
                pred_probs = apply_full_recipe(method, recipe, p_test)
                bundle = metric_bundle(y_test, pred_probs)
                score_metrics = {m: float(bundle[m]) if bundle.get(m) is not None else None for m in METRIC_FIELDS}
                test_rows.append({
                    "config_id": cid, "selection_order_union": selection_order,
                    "method": method, "stage": row["stage"], "members": member_keys,
                    "candidate_seed": seed, **score_metrics,
                    "validation_cv_accuracy_mean": row["val_accuracy_mean"],
                    "validation_cv_kappa_mean": row["val_kappa_mean"],
                    "recipe": recipe_meta,
                })
                seed_dir = config_dir / f"seed{seed}"
                seed_dir.mkdir(parents=True, exist_ok=True)
                write_json(seed_dir / "test_metrics.json", {
                    "config_id": cid, "method": method, "members": member_keys,
                    "candidate_seed": seed, **score_metrics,
                    "validation_cv": {m: row.get(f"val_{m}_mean") for m in METRIC_FIELDS},
                    "fitted_recipe": recipe_meta,
                    "test_labels_used_for_selection": False,
                })
                np.savez_compressed(
                    seed_dir / "test_predictions.npz",
                    sample_ids=sample_ids(test_frame),
                    patient_ids=test_frame["id"].astype(str).to_numpy(dtype=str),
                    labels=y_test, predictions=bundle["predictions"], probs=bundle["probs"],
                )
                write_json(seed_dir / "weights_or_model.json", recipe_meta)
                if method not in {"single_model", *FIXED_METHODS} and not isinstance(recipe, np.ndarray):
                    joblib.dump(recipe, seed_dir / "fitted_meta_learner.joblib")
                plot_confusion(np.asarray(bundle["confusion_matrix"], dtype=np.int64), f"{method} test seed {seed}", seed_dir / "confusion_matrix.png")
            print(f"Finished selected config {selection_order}/{len(selected)}: {cid} ({method})", flush=True)

        test_df = pd.DataFrame([{k: v for k, v in r.items() if k != "recipe"} for r in test_rows])
        test_df.to_csv(out_dir / "test_metrics_by_config_seed.csv", index=False)
        write_json(out_dir / "test_results_full.json", {"rows": test_rows})
        summary_rows = []
        for cid, group in test_df.groupby("config_id", sort=False):
            summary = {"config_id": cid, "method": group.iloc[0]["method"], "members": group.iloc[0]["members"]}
            for metric in METRIC_FIELDS:
                values = group[metric].dropna().to_numpy(dtype=np.float64)
                summary[f"test_{metric}_mean"] = float(np.mean(values)) if len(values) else None
                summary[f"test_{metric}_sd_across_seeds"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            summary_rows.append(summary)
        pd.DataFrame(summary_rows).to_csv(out_dir / "test_mean_sd_by_selected_config.csv", index=False)
        write_json(out_dir / "test_mean_sd_by_selected_config.json", {"rows": summary_rows})
        update_manifest(manifest_path, manifest, "complete", "complete", test_results_used_for_selection=False, n_selected_unique=len(selected_ids), test_evaluated_seeds=list(SEEDS), completed_utc=now_utc())
        print("\nTop 10 by validation Accuracy:")
        print(by_accuracy[["config_id", "method", "n_members", "val_accuracy_mean", "val_kappa_mean"]].to_string(index=False))
        print("\nTop 10 by validation QWK:")
        print(by_kappa[["config_id", "method", "n_members", "val_kappa_mean", "val_accuracy_mean"]].to_string(index=False))
        print(f"\nCompleted; outputs: {out_dir}")
    except Exception as exc:
        update_manifest(manifest_path, manifest, "failed", manifest.get("phase", "unknown"), error=repr(exc), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()

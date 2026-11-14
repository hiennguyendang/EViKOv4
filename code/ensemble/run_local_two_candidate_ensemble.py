"""Run the seed-42 two-candidate validation ensemble pilot on the local GPU.

This script generates the approved patient-grouped repeated 4-fold split
metadata, runs validation-only inference for the two downloaded checkpoints,
then evaluates the documented ensemble methods from cached probabilities.
It never loads or evaluates the test split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
BASELINES = CODE / "baselines"
sys.path.insert(0, str(BASELINES))
sys.path.insert(0, str(CODE))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

CSV_PATH = ROOT / "data" / "unified_xray_mri_label.csv"
MRI_ROOT = ROOT / "data" / "SAG_3D_DESS_v2_full" / "MRI_Numpy"
PRETRAINED_3DINO = ROOT / "pretrained" / "3dino_vit_weights.pth"
DENSENET_RUN = ROOT / "checkpoints" / "1. DenseNet121 MoCo full fine-tuning" / "seed42"
OURS_RUN = ROOT / "checkpoints" / "13. 3DINO + DenseBus Weighted Sum + DA-VPT" / "seed42"
FOLD_PATH = ROOT / "data" / "ensemble_cv" / "validation_grouped_stratified_4fold_repeats5_seed42-46.json"
OUTPUT_ROOT = ROOT / "output" / "local_ensemble_seed42_two_candidates_evalbs4"

CSV_SHA256_EXPECTED = "b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a"
DENSENET_KEY = "densenet121_moco_full_ft_seed42"
OURS_KEY = "3dino_densebus_weighted_sum_davpt_b2_c050_seed42"
CLASS_IDS = list(range(5))
METHODS = (
    "single_densenet",
    "single_3dino_ours",
    "hard_vote_pair",
    "soft_mean_pair",
    "soft_median_pair",
    "weighted_soft_pair",
    "logistic_stacking_pair",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(json_safe(payload), handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(tmp, path)


def write_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(tmp, path)


def load_cached_predictions(
    path: Path,
    candidate: dict[str, Any],
    expected_validation: pd.DataFrame,
    csv_hash: str,
) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as stored:
        prediction = {key: stored[key] for key in stored.files}
    required = {
        "sample_ids", "patient_ids", "sides", "mri_paths", "labels",
        "predictions", "probs", "logits",
    }
    if required - set(prediction):
        raise RuntimeError(f"Cached prediction is missing fields: {sorted(required - set(prediction))}")
    ids = np.asarray([
        f"{row.id}:{row.side}:{row.mri_path}"
        for row in expected_validation.itertuples(index=False)
    ], dtype=str)
    if not np.array_equal(prediction["sample_ids"], ids):
        raise RuntimeError(f"Cached predictions are not aligned with the current validation CSV: {path}")
    if not np.array_equal(prediction["labels"], expected_validation["kl_grade"].to_numpy(dtype=np.int64)):
        raise RuntimeError(f"Cached labels do not match current validation rows: {path}")
    if prediction["probs"].shape != (len(expected_validation), 5):
        raise RuntimeError(f"Cached probability shape is invalid: {prediction['probs'].shape}")
    if not np.isfinite(prediction["probs"]).all() or not np.allclose(
        prediction["probs"].sum(axis=1), 1.0, atol=1e-5
    ):
        raise RuntimeError(f"Cached probabilities are invalid: {path}")
    if not np.array_equal(prediction["predictions"], prediction["probs"].argmax(axis=1)):
        raise RuntimeError(f"Cached predicted labels disagree with cached probabilities: {path}")
    accuracy = float(np.mean(prediction["predictions"] == prediction["labels"]))
    expected_accuracy = float(candidate["meta"].get("best_val_acc", -1.0))
    if abs(accuracy - expected_accuracy) > 0.01:
        raise RuntimeError(
            f"Cached validation Accuracy differs from meta.json by >1pp: "
            f"recorded={expected_accuracy:.6f}, cached={accuracy:.6f}"
        )
    return prediction


def load_validation_frame(csv_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    required = {"id", "side", "mri_path", "kl_grade", "subset"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    split = frame["subset"].astype(str).str.strip().str.lower()
    validation = frame.loc[split.isin({"val", "valid", "validation"})].copy()
    validation.reset_index(drop=True, inplace=True)
    if validation.empty:
        raise ValueError("No validation samples found in the pinned CSV")
    if validation[["id", "side", "mri_path", "kl_grade"]].isna().any().any():
        raise ValueError("Validation rows contain missing group, identity, path, or label fields")
    validation["kl_grade"] = validation["kl_grade"].astype(int)
    if not set(validation["kl_grade"].unique()).issubset(CLASS_IDS):
        raise ValueError("Validation labels are outside the five-class KL0..KL4 range")
    if validation["mri_path"].duplicated().any():
        duplicates = validation.loc[validation["mri_path"].duplicated(), "mri_path"].tolist()
        raise ValueError(f"Validation has duplicate MRI paths: {duplicates[:5]}")
    return validation


def _partition_digest(folds: list[dict[str, Any]]) -> str:
    heldout = [sorted(int(i) for i in fold["validation_indices"]) for fold in folds]
    canonical = json.dumps(heldout, separators=(",", ":"), sort_keys=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def create_fold_metadata(csv_path: Path, fold_path: Path, candidate_seed: int) -> dict[str, Any]:
    csv_hash = sha256_file(csv_path)
    if csv_hash != CSV_SHA256_EXPECTED:
        raise RuntimeError(
            "The local validation split CSV does not match the validated dataset hash: "
            f"expected={CSV_SHA256_EXPECTED}, actual={csv_hash}"
        )
    validation = load_validation_frame(csv_path)
    if "id" not in validation.columns:
        raise ValueError("Patient/group column 'id' is required for leakage-safe folds")

    labels = validation["kl_grade"].to_numpy(dtype=np.int64)
    groups = validation["id"].astype(str).to_numpy()
    split_seeds = [candidate_seed + i for i in range(5)]
    repeat_records: list[dict[str, Any]] = []
    seen_partition_digests: set[str] = set()

    for repeat_index, split_seed in enumerate(split_seeds, start=1):
        splitter = StratifiedGroupKFold(
            n_splits=4, shuffle=True, random_state=int(split_seed)
        )
        fold_records: list[dict[str, Any]] = []
        heldout_all: list[int] = []
        for fold_index, (fit_indices, validation_indices) in enumerate(
            splitter.split(np.zeros(len(validation)), labels, groups), start=1
        ):
            fit_indices = np.sort(fit_indices.astype(np.int64))
            validation_indices = np.sort(validation_indices.astype(np.int64))
            fit_groups = set(groups[fit_indices])
            validation_groups = set(groups[validation_indices])
            overlap = fit_groups & validation_groups
            if overlap:
                raise RuntimeError(
                    f"Patient/group leakage in repeat {repeat_index}, fold {fold_index}: "
                    f"{sorted(overlap)[:5]}"
                )
            if set(np.unique(labels[fit_indices])) != set(CLASS_IDS):
                raise RuntimeError(
                    f"A fit fold lacks at least one KL class: repeat={repeat_index}, fold={fold_index}"
                )
            if set(np.unique(labels[validation_indices])) != set(CLASS_IDS):
                raise RuntimeError(
                    f"A held-out fold lacks at least one KL class: repeat={repeat_index}, fold={fold_index}"
                )
            heldout_all.extend(validation_indices.tolist())
            fold_records.append({
                "fold": fold_index,
                "fit_indices": fit_indices.tolist(),
                "validation_indices": validation_indices.tolist(),
                "fit_patient_ids": sorted(fit_groups),
                "validation_patient_ids": sorted(validation_groups),
                "fit_class_counts": np.bincount(labels[fit_indices], minlength=5).tolist(),
                "validation_class_counts": np.bincount(labels[validation_indices], minlength=5).tolist(),
            })

        if sorted(heldout_all) != list(range(len(validation))):
            raise RuntimeError(f"Repeat {repeat_index} does not hold out every row exactly once")
        digest = _partition_digest(fold_records)
        if digest in seen_partition_digests:
            raise RuntimeError(
                f"Repeated CV generated a duplicate partition at repeat {repeat_index}; "
                "refusing to count it as a new repeat"
            )
        seen_partition_digests.add(digest)
        repeat_records.append({
            "repeat": repeat_index,
            "split_seed": int(split_seed),
            "partition_sha256": digest,
            "folds": fold_records,
        })

    samples = []
    for row_index, row in validation.iterrows():
        samples.append({
            "row_index": int(row_index),
            "patient_id": str(row["id"]),
            "side": str(row["side"]),
            "mri_path": str(row["mri_path"]),
            "label": int(row["kl_grade"]),
        })
    payload = {
        "schema_version": 1,
        "purpose": "validation-only ensemble-layer repeated grouped CV",
        "csv_path": str(csv_path.relative_to(ROOT)),
        "csv_sha256": csv_hash,
        "validation_rows": int(len(validation)),
        "validation_patients": int(validation["id"].nunique()),
        "group_column": "id",
        "stratification_column": "kl_grade",
        "class_counts": {
            str(int(k)): int(v)
            for k, v in validation["kl_grade"].value_counts().sort_index().items()
        },
        "n_splits": 4,
        "n_repeats": 5,
        "candidate_tuning_seed": int(candidate_seed),
        "cv_split_seeds": split_seeds,
        "splitter": "sklearn.model_selection.StratifiedGroupKFold(shuffle=True)",
        "augmentation": "none; cached deterministic validation predictions are split",
        "samples": samples,
        "repeats": repeat_records,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    payload["metadata_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    if fold_path.exists():
        existing = json.loads(fold_path.read_text(encoding="utf-8"))
        if existing.get("metadata_sha256") != payload["metadata_sha256"]:
            raise FileExistsError(
                f"Existing fold metadata differs from the requested split; preserving it: {fold_path}"
            )
        return existing
    write_json(fold_path, payload)
    return payload


class DenseNetFullFineTuneForInference(nn.Module):
    """Rebuild the full-state DenseNet transfer architecture without SSL init.

    The downloaded full fine-tuning checkpoint contains the complete encoder
    and classifier state. A separately downloaded MoCo initialization file is
    therefore not needed for inference; strict state loading verifies this.
    The module names intentionally match SSLDenseNetTransfer.
    """

    def __init__(self) -> None:
        super().__init__()
        from densenet_MoCo.src.backbones import DenseNetFeatureEncoder

        self.encoder = DenseNetFeatureEncoder(num_classes=5)
        self.classifier = nn.Linear(self.encoder.feature_dim, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder.forward_features(x))


class IndexedDataset(Dataset):
    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        image, label = self.dataset[index]
        return image, label, index


def load_candidate_metadata(
    run_dir: Path, expected_name: str | tuple[str, ...], expected_seed: int = 42
) -> dict[str, Any]:
    meta_path = run_dir / "meta.json"
    checkpoint = run_dir / "best.pt"
    if not meta_path.is_file() or not checkpoint.is_file():
        raise FileNotFoundError(f"Expected meta.json and best.pt in {run_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected_names = {expected_name} if isinstance(expected_name, str) else set(expected_name)
    if meta.get("model_name") not in expected_names:
        raise ValueError(
            f"Unexpected model_name in {meta_path}: {meta.get('model_name')}; "
            f"expected one of {sorted(expected_names)}"
        )
    config = meta.get("config", {})
    if int(config.get("seed", -1)) != int(expected_seed):
        raise ValueError(f"Candidate is not seed {expected_seed}: {meta_path}")
    if config.get("data_pipeline") != "ijepa_r1" or config.get("mode") != "ordinal":
        raise ValueError(f"Candidate is not five-class R1: {meta_path}")
    return {"meta": meta, "meta_path": meta_path, "checkpoint": checkpoint}


def load_densenet_candidate(candidate: dict[str, Any], device: torch.device) -> nn.Module:
    from common.checkpoint import load_checkpoint

    model = DenseNetFullFineTuneForInference()
    model, checkpoint = load_checkpoint(
        model, str(candidate["checkpoint"]), device=torch.device("cpu"),
        strict=True, verbose=False,
    )
    if bool(checkpoint.get("partial_model_state", False)):
        raise RuntimeError("DenseNet checkpoint unexpectedly contains a partial model state")
    model.to(device).eval()
    return model


def load_3dino_candidate(candidate: dict[str, Any], device: torch.device) -> nn.Module:
    from common.checkpoint import load_checkpoint
    from types import SimpleNamespace
    from densetransformer_3dino.src.model import build_model

    meta = candidate["meta"]
    model_kwargs = dict(meta.get("model_kwargs", {}))
    if model_kwargs.get("dense_mix") != "weighted_sum":
        raise ValueError("The selected Ours candidate is not DenseBus weighted_sum")
    if model_kwargs.get("prompt_mode") != "davpt" or not model_kwargs.get("use_prompt_ml"):
        raise ValueError("The selected Ours candidate is not the DA-VPT configuration")
    pretrained = PRETRAINED_3DINO
    if not pretrained.is_file():
        raise FileNotFoundError(f"3DINO pretrained backbone is missing: {pretrained}")
    cfg = SimpleNamespace(
        pretrained_path=str(pretrained),
        num_classes=5,
        model_kwargs=model_kwargs,
    )
    model = build_model(cfg)
    model, checkpoint = load_checkpoint(
        model, str(candidate["checkpoint"]), device=torch.device("cpu"),
        strict=True, verbose=False,
    )
    if not bool(checkpoint.get("partial_model_state", False)):
        raise RuntimeError("Expected a PEFT/trainable-only 3DINO checkpoint")
    model.to(device).eval()
    return model


def infer_validation(
    model: nn.Module,
    validation: pd.DataFrame,
    data_root: Path,
    device: torch.device,
    batch_size: int,
    use_bf16: bool,
    num_workers: int,
) -> dict[str, np.ndarray]:
    from common.data import CustomDataset
    from ijepa.data import build_transforms

    _, eval_transform = build_transforms()
    base_dataset = CustomDataset(
        validation.reset_index(drop=True), str(data_root), eval_transform, mode="ordinal"
    )
    loader = DataLoader(
        IndexedDataset(base_dataset),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    model.eval()
    logits_rows: list[np.ndarray] = []
    label_rows: list[np.ndarray] = []
    index_rows: list[np.ndarray] = []
    with torch.inference_mode():
        for images, labels, indices in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(images)
            else:
                logits = model(images)
            if logits.shape != (images.shape[0], 5):
                raise RuntimeError(f"Expected [B,5] logits, got {tuple(logits.shape)}")
            logits_rows.append(logits.float().cpu().numpy())
            label_rows.append(labels.cpu().numpy())
            index_rows.append(indices.numpy())

    order = np.concatenate(index_rows).astype(np.int64)
    if not np.array_equal(order, np.arange(len(validation), dtype=np.int64)):
        raise RuntimeError("Validation inference changed the stable sample order")
    logits_np = np.concatenate(logits_rows, axis=0)
    labels_np = np.concatenate(label_rows, axis=0).astype(np.int64)
    probs = torch.softmax(torch.from_numpy(logits_np), dim=1).numpy().astype(np.float32)
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError("Inference produced invalid class probabilities")

    predicted = probs.argmax(axis=1).astype(np.int64)
    sample_ids = np.asarray([
        f"{row.id}:{row.side}:{row.mri_path}"
        for row in validation.itertuples(index=False)
    ], dtype=str)
    patient_ids = validation["id"].astype(str).to_numpy(dtype=str)
    return {
        "sample_ids": sample_ids,
        "patient_ids": patient_ids,
        "sides": validation["side"].astype(str).to_numpy(dtype=str),
        "mri_paths": validation["mri_path"].astype(str).to_numpy(dtype=str),
        "labels": labels_np,
        "predictions": predicted,
        "probs": probs,
        "logits": logits_np.astype(np.float32),
    }


def _metrics(labels: np.ndarray, predictions: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    from common.metrics import compute_comprehensive_metrics

    metrics = compute_comprehensive_metrics(predictions, labels, probs, test_loss=0.0)
    metrics.pop("test_loss", None)
    return json_safe(metrics)


def _plot_confusion(cm: np.ndarray, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(range(5), [f"KL{i}" for i in CLASS_IDS])
    ax.set_yticks(range(5), [f"KL{i}" for i in CLASS_IDS])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    threshold = max(float(cm.max()) / 2.0, 0.5)
    for row in range(5):
        for col in range(5):
            ax.text(col, row, str(int(cm[row, col])), ha="center", va="center",
                    color="white" if cm[row, col] > threshold else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _normalized(probs: np.ndarray) -> np.ndarray:
    probs = np.clip(probs.astype(np.float64), 1e-12, None)
    return (probs / probs.sum(axis=1, keepdims=True)).astype(np.float32)


def _nll(labels: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.log(p).mean())


def fit_weighted_soft(
    labels: np.ndarray, dense_probs: np.ndarray, ours_probs: np.ndarray
) -> tuple[float, float]:
    from scipy.optimize import minimize_scalar

    def objective(weight_dense: float) -> float:
        mixture = _normalized(weight_dense * dense_probs + (1.0 - weight_dense) * ours_probs)
        return _nll(labels, mixture)

    result = minimize_scalar(
        objective, bounds=(0.0, 1.0), method="bounded",
        options={"xatol": 1e-8, "maxiter": 500},
    )
    candidates = [0.0, 1.0, float(result.x)]
    best_weight = min(candidates, key=objective)
    return best_weight, objective(best_weight)


def _hard_vote(dense_probs: np.ndarray, ours_probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dense_label = dense_probs.argmax(axis=1)
    ours_label = ours_probs.argmax(axis=1)
    vote_probs = np.zeros_like(dense_probs, dtype=np.float32)
    rows = np.arange(len(dense_label))
    vote_probs[rows, dense_label] += 0.5
    vote_probs[rows, ours_label] += 0.5
    predictions = vote_probs.argmax(axis=1)
    ties = (dense_label != ours_label)
    if ties.any():
        mean_probs = (dense_probs[ties] + ours_probs[ties]) / 2.0
        tie_rows = np.flatnonzero(ties)
        for local_row, output_row in enumerate(tie_rows):
            tied_classes = np.flatnonzero(vote_probs[output_row] == vote_probs[output_row].max())
            predictions[output_row] = tied_classes[np.argmax(mean_probs[local_row, tied_classes])]
    return predictions.astype(np.int64), vote_probs


def _fold_predictions(
    labels: np.ndarray,
    dense_probs: np.ndarray,
    ours_probs: np.ndarray,
    fold_metadata: dict[str, Any],
    output_dir: Path,
    candidate_manifest: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    all_repeat_rows: list[dict[str, Any]] = []
    weight_details: list[dict[str, Any]] = []
    prediction_archive_root = output_dir / "cv_predictions"
    confusion_root = output_dir / "confusion_matrices"

    for repeat in fold_metadata["repeats"]:
        repeat_number = int(repeat["repeat"])
        heldout_predictions: dict[str, np.ndarray] = {
            method: np.zeros((len(labels), 5), dtype=np.float32) for method in METHODS
        }
        hard_labels = np.full(len(labels), -1, dtype=np.int64)
        weighted_labels = np.full(len(labels), -1, dtype=np.int64)
        logistic_labels = np.full(len(labels), -1, dtype=np.int64)
        repeat_weight_rows = []

        for fold in repeat["folds"]:
            fit_indices = np.asarray(fold["fit_indices"], dtype=np.int64)
            val_indices = np.asarray(fold["validation_indices"], dtype=np.int64)
            d_fit, o_fit = dense_probs[fit_indices], ours_probs[fit_indices]
            d_val, o_val = dense_probs[val_indices], ours_probs[val_indices]
            y_fit = labels[fit_indices]

            heldout_predictions["single_densenet"][val_indices] = d_val
            heldout_predictions["single_3dino_ours"][val_indices] = o_val
            heldout_predictions["soft_mean_pair"][val_indices] = _normalized((d_val + o_val) / 2.0)
            median_probs = _normalized(np.median(np.stack([d_val, o_val], axis=0), axis=0))
            heldout_predictions["soft_median_pair"][val_indices] = median_probs

            fold_hard_labels, fold_hard_probs = _hard_vote(d_val, o_val)
            hard_labels[val_indices] = fold_hard_labels
            heldout_predictions["hard_vote_pair"][val_indices] = fold_hard_probs

            weight_dense, fit_nll = fit_weighted_soft(y_fit, d_fit, o_fit)
            weighted_val = _normalized(weight_dense * d_val + (1.0 - weight_dense) * o_val)
            heldout_predictions["weighted_soft_pair"][val_indices] = weighted_val
            weighted_labels[val_indices] = weighted_val.argmax(axis=1)
            repeat_weight_rows.append({
                "fold": int(fold["fold"]),
                "dense_weight": float(weight_dense),
                "ours_weight": float(1.0 - weight_dense),
                "fit_negative_log_likelihood": float(fit_nll),
                "fit_samples": int(len(fit_indices)),
                "validation_samples": int(len(val_indices)),
            })

            features_fit = np.concatenate([d_fit, o_fit], axis=1)
            features_val = np.concatenate([d_val, o_val], axis=1)
            logistic = LogisticRegression(
                C=0.1, penalty="l2", solver="lbfgs", max_iter=2000,
                random_state=int(repeat["split_seed"]),
            )
            logistic.fit(features_fit, y_fit)
            if set(logistic.classes_.tolist()) != set(CLASS_IDS):
                raise RuntimeError(
                    f"Meta-learner fit missing class in repeat={repeat_number}, fold={fold['fold']}"
                )
            raw_logistic = logistic.predict_proba(features_val)
            logistic_probs = np.zeros((len(val_indices), 5), dtype=np.float32)
            logistic_probs[:, logistic.classes_.astype(int)] = raw_logistic.astype(np.float32)
            logistic_probs = _normalized(logistic_probs)
            heldout_predictions["logistic_stacking_pair"][val_indices] = logistic_probs
            logistic_labels[val_indices] = logistic_probs.argmax(axis=1)

            weight_details.append({
                "repeat": repeat_number,
                "split_seed": int(repeat["split_seed"]),
                "fold": int(fold["fold"]),
                "weighted_soft": repeat_weight_rows[-1],
                "logistic_stacking": {
                    "C": 0.1,
                    "penalty": "l2",
                    "solver": "lbfgs",
                    "feature_order": [
                        *[f"{DENSENET_KEY}:KL{i}" for i in CLASS_IDS],
                        *[f"{OURS_KEY}:KL{i}" for i in CLASS_IDS],
                    ],
                    "classes": logistic.classes_.astype(int).tolist(),
                    "coef": logistic.coef_.tolist(),
                    "intercept": logistic.intercept_.tolist(),
                    "fit_samples": int(len(fit_indices)),
                    "validation_samples": int(len(val_indices)),
                },
            })

        if np.any(hard_labels < 0) or np.any(weighted_labels < 0) or np.any(logistic_labels < 0):
            raise RuntimeError(f"Incomplete out-of-fold predictions in repeat {repeat_number}")

        # Fixed methods and candidates use the same validation observations in
        # each repeat; learned methods use only the current repeat's fit folds.
        hard_probs = heldout_predictions["hard_vote_pair"]
        for method in METHODS:
            probs = _normalized(heldout_predictions[method])
            if method == "hard_vote_pair":
                predictions = hard_labels.copy()
            elif method == "weighted_soft_pair":
                predictions = weighted_labels.copy()
            elif method == "logistic_stacking_pair":
                predictions = logistic_labels.copy()
            else:
                predictions = probs.argmax(axis=1)
            metrics = _metrics(labels, predictions, probs)
            all_repeat_rows.append({
                "repeat": repeat_number,
                "split_seed": int(repeat["split_seed"]),
                "method": method,
                "accuracy": metrics.get("accuracy"),
                "kappa": metrics.get("kappa"),
                "mae": metrics.get("mae"),
                "rmse": metrics.get("rmse"),
                "off_by_one_accuracy": metrics.get("off_by_one_accuracy"),
                "f1_macro": metrics.get("f1_macro"),
                "auc_macro": metrics.get("auc_macro"),
                "confusion_matrix": metrics.get("confusion_matrix"),
                "per_class_metrics": metrics.get("per_class_metrics"),
            })
            pred_dir = prediction_archive_root / f"repeat_{repeat_number:02d}"
            write_npz(
                pred_dir / f"{method}.npz",
                sample_ids=candidate_manifest["sample_ids"],
                patient_ids=candidate_manifest["patient_ids"],
                labels=labels,
                predictions=predictions,
                probs=probs,
            )
            _plot_confusion(
                np.asarray(metrics["confusion_matrix"], dtype=np.int64),
                confusion_root / f"repeat_{repeat_number:02d}" / f"{method}.png",
                f"{method} — validation CV repeat {repeat_number}",
            )
        mean_probs = heldout_predictions["soft_mean_pair"]
        median_probs = heldout_predictions["soft_median_pair"]
        if not np.allclose(mean_probs, median_probs, atol=1e-7):
            raise RuntimeError("For two candidates, coordinate-wise median must equal soft mean")

    return all_repeat_rows, weight_details


def summarize_repeat_rows(rows: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame([
        {k: v for k, v in row.items() if k not in {"confusion_matrix", "per_class_metrics"}}
        for row in rows
    ])
    metrics = [
        "accuracy", "kappa", "mae", "rmse", "off_by_one_accuracy", "f1_macro", "auc_macro"
    ]
    summary_rows = []
    for method, group in frame.groupby("method", sort=False):
        row: dict[str, Any] = {"method": method, "n_repeats": int(group["repeat"].nunique())}
        for metric in metrics:
            values = group[metric].dropna().to_numpy(dtype=np.float64)
            row[f"{metric}_mean"] = float(values.mean()) if values.size else None
            row[f"{metric}_sd_sample"] = (
                float(values.std(ddof=1)) if values.size > 1 else 0.0 if values.size == 1 else None
            )
        summary_rows.append(row)
    return frame, pd.DataFrame(summary_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--data-root", type=Path, default=MRI_ROOT)
    parser.add_argument("--pretrained-3dino", type=Path, default=PRETRAINED_3DINO)
    parser.add_argument("--fold-metadata", type=Path, default=FOLD_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--candidate-seed", type=int, default=42)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--resume", action="store_true",
                        help="reuse validated candidate probability caches in the output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.candidate_seed != 42:
        raise ValueError("This pilot is explicitly for the two seed-42 candidate checkpoints")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch reports no available GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The current GPU/PyTorch build does not support the required BF16 inference")
    if args.eval_batch_size < 1 or args.num_workers < 0:
        raise ValueError("eval-batch-size must be positive and num-workers non-negative")
    for path in (args.csv, args.data_root, args.pretrained_3dino):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.resume:
        raise FileExistsError(
            f"Output directory is non-empty; preserving existing artifacts: {args.out_dir}"
        )

    csv_hash = sha256_file(args.csv)
    validation = load_validation_frame(args.csv)
    missing_images = [
        str(path) for path in (args.data_root / p for p in validation["mri_path"].astype(str))
        if not path.is_file()
    ]
    if missing_images:
        raise FileNotFoundError(f"Missing {len(missing_images)} validation MRI files; examples={missing_images[:5]}")

    dense_candidate = load_candidate_metadata(DENSENET_RUN, "densenet_moco_full")
    ours_candidate = load_candidate_metadata(OURS_RUN, "densetransformer_3dino")
    fold_metadata = create_fold_metadata(args.csv, args.fold_metadata, args.candidate_seed)
    if fold_metadata["validation_rows"] != len(validation):
        raise RuntimeError("Fold metadata sample count does not match the validation CSV")
    if fold_metadata["csv_sha256"] != csv_hash:
        raise RuntimeError("Fold metadata was generated from a different CSV")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.manual_seed(args.candidate_seed)
    torch.cuda.manual_seed_all(args.candidate_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    use_bf16 = True

    run_manifest = {
        "purpose": "seed-42 validation ensemble method pilot; no test inference",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_seed": 42,
        "csv_sha256": csv_hash,
        "validation_rows": int(len(validation)),
        "validation_patients": int(validation["id"].nunique()),
        "validation_class_counts": {
            str(int(k)): int(v)
            for k, v in validation["kl_grade"].value_counts().sort_index().items()
        },
        "fold_metadata_path": str(args.fold_metadata.relative_to(ROOT)),
        "fold_metadata_file_sha256": sha256_file(args.fold_metadata),
        "fold_metadata_payload_sha256": fold_metadata["metadata_sha256"],
        "gpu": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "amp": "bfloat16",
        "eval_batch_size": int(args.eval_batch_size),
        "num_workers": int(args.num_workers),
        "test_split_loaded_or_evaluated": False,
        "candidates": {},
        "ensemble_methods": list(METHODS),
        "ensemble_training": {
            "weighted_soft": "bounded scalar weight fit by fit-fold multiclass NLL; weights sum to 1",
            "hard_vote_tie": "tie between voted classes resolved by mean probability among tied classes",
            "soft_median_two_candidates": "coordinate median; equals arithmetic mean for exactly two candidates",
            "logistic_stacking": "multinomial LogisticRegression, L2, C=0.1, fit only on current repeat/fold fit rows",
        },
        "validation_checkpoint_selection_caveat": (
            "Both best.pt checkpoints were selected using validation labels; grouped CV evaluates "
            "the ensemble layer conditional on those selected checkpoints."
        ),
    }
    write_json(args.out_dir / "run_manifest.json", run_manifest)

    candidates = [
        (DENSENET_KEY, dense_candidate, load_densenet_candidate),
        (OURS_KEY, ours_candidate, load_3dino_candidate),
    ]
    predictions: dict[str, dict[str, np.ndarray]] = {}
    for key, candidate, builder in candidates:
        pred_path = args.out_dir / "candidate_predictions" / f"{key}.npz"
        candidate_manifest_path = pred_path.with_suffix(".manifest.json")
        if args.resume and pred_path.is_file():
            prediction = load_cached_predictions(pred_path, candidate, validation, csv_hash)
            checkpoint_hash = sha256_file(candidate["checkpoint"])
            meta_hash = sha256_file(candidate["meta_path"])
            if candidate_manifest_path.is_file():
                cache_manifest = json.loads(candidate_manifest_path.read_text(encoding="utf-8"))
                for field, expected in (
                    ("checkpoint_sha256", checkpoint_hash),
                    ("meta_sha256", meta_hash),
                    ("csv_sha256", csv_hash),
                ):
                    if cache_manifest.get(field) != expected:
                        raise RuntimeError(f"Cached prediction provenance mismatch ({field}): {pred_path}")
            else:
                write_json(candidate_manifest_path, {
                    "candidate": key,
                    "checkpoint_sha256": checkpoint_hash,
                    "meta_sha256": meta_hash,
                    "csv_sha256": csv_hash,
                    "cache_validated_on_resume": True,
                    "inferred_val_accuracy": float(
                        np.mean(prediction["predictions"] == prediction["labels"])
                    ),
                })
            predictions[key] = prediction
            expected_accuracy = float(candidate["meta"].get("best_val_acc", -1.0))
            actual_accuracy = float(np.mean(prediction["predictions"] == prediction["labels"]))
            print(f"[CACHE] {key}: validation Accuracy={actual_accuracy:.6f}", flush=True)
            run_manifest["candidates"][key] = {
                "checkpoint": str(candidate["checkpoint"].relative_to(ROOT)),
                "checkpoint_sha256": checkpoint_hash,
                "meta": str(candidate["meta_path"].relative_to(ROOT)),
                "meta_sha256": meta_hash,
                "recorded_best_val_accuracy": expected_accuracy,
                "inferred_val_accuracy": actual_accuracy,
                "prediction_artifact": str(pred_path.relative_to(ROOT)),
                "prediction_cache_reused": True,
                "pretrained_backbone": str(args.pretrained_3dino.relative_to(ROOT)) if key == OURS_KEY else None,
                "pretrained_backbone_sha256": sha256_file(args.pretrained_3dino) if key == OURS_KEY else None,
            }
            write_json(args.out_dir / "run_manifest.json", run_manifest)
            continue

        print(f"[GPU] loading {key}", flush=True)
        model = builder(candidate, device)
        print(f"[GPU] inferring validation {key}: n={len(validation)}", flush=True)
        prediction = infer_validation(
            model, validation, args.data_root, device, args.eval_batch_size,
            use_bf16, args.num_workers,
        )
        if not np.array_equal(prediction["labels"], validation["kl_grade"].to_numpy(dtype=np.int64)):
            raise RuntimeError(f"Label/order mismatch for {key}")
        expected_accuracy = float(candidate["meta"].get("best_val_acc", -1.0))
        actual_accuracy = float(np.mean(prediction["predictions"] == prediction["labels"]))
        if abs(expected_accuracy - actual_accuracy) > 0.01:
            raise RuntimeError(
                f"Validation Accuracy from reconstructed model differs from meta.json by >1pp: "
                f"{key}: recorded={expected_accuracy:.6f}, inferred={actual_accuracy:.6f}"
            )
        write_npz(pred_path, **prediction)
        checkpoint_hash = sha256_file(candidate["checkpoint"])
        meta_hash = sha256_file(candidate["meta_path"])
        write_json(candidate_manifest_path, {
            "candidate": key,
            "checkpoint_sha256": checkpoint_hash,
            "meta_sha256": meta_hash,
            "csv_sha256": csv_hash,
            "inferred_val_accuracy": actual_accuracy,
        })
        predictions[key] = prediction
        run_manifest["candidates"][key] = {
            "checkpoint": str(candidate["checkpoint"].relative_to(ROOT)),
            "checkpoint_sha256": checkpoint_hash,
            "meta": str(candidate["meta_path"].relative_to(ROOT)),
            "meta_sha256": meta_hash,
            "recorded_best_val_accuracy": expected_accuracy,
            "inferred_val_accuracy": actual_accuracy,
            "prediction_artifact": str(pred_path.relative_to(ROOT)),
            "prediction_cache_reused": False,
            "pretrained_backbone": str(args.pretrained_3dino.relative_to(ROOT)) if key == OURS_KEY else None,
            "pretrained_backbone_sha256": sha256_file(args.pretrained_3dino) if key == OURS_KEY else None,
        }
        write_json(args.out_dir / "run_manifest.json", run_manifest)
        del model
        torch.cuda.empty_cache()

    dense_probs = predictions[DENSENET_KEY]["probs"]
    ours_probs = predictions[OURS_KEY]["probs"]
    labels = predictions[DENSENET_KEY]["labels"]
    for key in ("sample_ids", "patient_ids", "mri_paths", "labels"):
        if not np.array_equal(predictions[DENSENET_KEY][key], predictions[OURS_KEY][key]):
            raise RuntimeError(f"Candidate prediction arrays are misaligned at {key}")

    prediction_manifest = {
        "sample_ids": predictions[DENSENET_KEY]["sample_ids"],
        "patient_ids": predictions[DENSENET_KEY]["patient_ids"],
    }
    repeat_rows, weight_details = _fold_predictions(
        labels, dense_probs, ours_probs, fold_metadata, args.out_dir,
        prediction_manifest,
    )
    repeat_frame, summary_frame = summarize_repeat_rows(repeat_rows)
    repeat_frame.to_csv(args.out_dir / "ensemble_cv_repeat_metrics.csv", index=False)
    summary_frame.to_csv(args.out_dir / "ensemble_cv_summary.csv", index=False)
    write_json(args.out_dir / "ensemble_cv_repeat_metrics.json", {"rows": repeat_rows})
    write_json(args.out_dir / "fit_parameters_by_fold.json", {"folds": weight_details})
    write_json(args.out_dir / "run_manifest.json", run_manifest)
    print("\n[CV SUMMARY]", flush=True)
    print(summary_frame.to_string(index=False), flush=True)
    print(f"\nArtifacts: {args.out_dir}", flush=True)
    print(f"Fold metadata: {args.fold_metadata}", flush=True)


if __name__ == "__main__":
    main()

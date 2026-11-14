"""Repeated grouped-CV search and fixed-recipe five-seed ensemble evaluation.

All candidate-seed validation predictions are generated first. The declared
meta-learners are compared with repeated patient-grouped 4-fold CV. Top-5
ensemble configurations are selected using seed-42 validation CV only, fitted
on the complete seed-42 validation predictions, and frozen before test
inference begins. The frozen recipes are then evaluated on seed-42..46 test
predictions. Test results are reported for all five seeds and are never used
to select or change a recipe.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
sys.path.insert(0, str(CODE / "ensemble"))

import run_local_two_candidate_ensemble as pilot
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

SEEDS = (42, 43, 44, 45, 46)
CSV_PATH = ROOT / "data" / "unified_xray_mri_label.csv"
MRI_ROOT = ROOT / "data" / "SAG_3D_DESS_v2_full" / "MRI_Numpy"
FOLD_PATH = ROOT / "data" / "ensemble_cv" / "validation_grouped_stratified_4fold_repeats5_seed42-46.json"
PRETRAINED_3DINO = ROOT / "pretrained" / "3dino_vit_weights.pth"
OUTPUT_ROOT = ROOT / "output" / "local_ensemble_two_candidate_5seed_meta_20261108"
ACTIVE_OUT_DIR = OUTPUT_ROOT

DENSENET_ROOT = ROOT / "checkpoints" / "1. DenseNet121 MoCo full fine-tuning"
OURS_ROOT = ROOT / "checkpoints" / "13. 3DINO + DenseBus Weighted Sum + DA-VPT"
DENSENET_NAMES = ("densenet_moco_full", "densenet121_moco_full")
EXPECTED_DINO_SHA256 = "b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695c"

SINGLE_METHODS = ("single_densenet", "single_3dino_ours")
CV_METHODS = (
    *SINGLE_METHODS,
    "hard_vote_pair",
    "soft_mean_pair",
    "soft_median_pair",
    "weighted_soft_pair",
    "logistic_stacking_pair",
    "mlp_tiny_h4_l2_1",
    "mlp_small_h8_l2_10",
    "decision_tree_d2_leaf20",
    "random_forest_64_d3_leaf10",
    "extra_trees_64_d3_leaf10",
    "hist_gb_40_d2_leaf15_l2_1",
)
RANKABLE_METHODS = tuple(method for method in CV_METHODS if method not in SINGLE_METHODS and method != "soft_median_pair")
METRIC_KEYS = ("accuracy", "kappa", "mae", "rmse", "off_by_one_accuracy", "f1_macro", "auc_macro")
CLASS_IDS = tuple(range(5))


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_status(out_dir: Path, manifest: dict[str, Any], status: str, phase: str) -> None:
    manifest["status"] = status
    manifest["phase"] = phase
    manifest["updated_utc"] = now_utc()
    pilot.write_json(out_dir / "run_manifest.json", manifest)


def split_frame(frame: pd.DataFrame, names: set[str]) -> pd.DataFrame:
    subset = frame["subset"].astype(str).str.strip().str.lower()
    result = frame.loc[subset.isin(names)].copy().reset_index(drop=True)
    if result.empty:
        raise ValueError(f"No rows found for subset names {sorted(names)}")
    result["kl_grade"] = result["kl_grade"].astype(int)
    if result[["id", "side", "mri_path", "kl_grade"]].isna().any().any():
        raise ValueError(f"Rows in {sorted(names)} have missing IDs, paths, sides, or labels")
    if not set(result["kl_grade"].unique()).issubset(CLASS_IDS):
        raise ValueError(f"Rows in {sorted(names)} contain labels outside KL0..KL4")
    if result["mri_path"].duplicated().any():
        raise ValueError(f"Rows in {sorted(names)} contain duplicate MRI paths")
    return result


def load_splits(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    actual_hash = sha256_file(csv_path)
    if actual_hash != pilot.CSV_SHA256_EXPECTED:
        raise RuntimeError(
            f"CSV hash mismatch: expected={pilot.CSV_SHA256_EXPECTED}, actual={actual_hash}"
        )
    frame = pd.read_csv(csv_path)
    required = {"id", "side", "mri_path", "kl_grade", "subset"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"CSV is missing required fields: {sorted(missing)}")
    validation = split_frame(frame, {"val", "valid", "validation"})
    test = split_frame(frame, {"test", "testing"})
    overlap = set(validation["id"].astype(str)) & set(test["id"].astype(str))
    if overlap:
        raise RuntimeError(f"Patient IDs overlap between validation and test: {sorted(overlap)[:5]}")
    return validation, test, actual_hash


def expected_ids(frame: pd.DataFrame) -> np.ndarray:
    return np.asarray([
        f"{row.id}:{row.side}:{row.mri_path}"
        for row in frame.itertuples(index=False)
    ], dtype=str)


def check_images(frame: pd.DataFrame, data_root: Path, split_name: str) -> None:
    missing = [
        str(data_root / str(path))
        for path in frame["mri_path"].astype(str)
        if not (data_root / str(path)).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} {split_name} MRI files; examples={missing[:5]}"
        )


def candidate_bundle(seed: int) -> list[dict[str, Any]]:
    dense_dir = DENSENET_ROOT / f"seed{seed}"
    ours_dir = OURS_ROOT / f"seed{seed}"
    dense = pilot.load_candidate_metadata(dense_dir, DENSENET_NAMES, expected_seed=seed)
    ours = pilot.load_candidate_metadata(ours_dir, "densetransformer_3dino", expected_seed=seed)
    for name, candidate in (("DenseNet", dense), ("3DINO Ours", ours)):
        config = candidate["meta"].get("config", {})
        if int(config.get("seed", -1)) != seed:
            raise ValueError(f"{name} folder seed {seed} disagrees with meta.json")
        if config.get("data_pipeline") != "ijepa_r1" or config.get("mode") != "ordinal":
            raise ValueError(f"{name} seed {seed} is not a five-class R1 checkpoint")
    kwargs = ours["meta"].get("model_kwargs", {})
    expected = {
        "dense_mix": "weighted_sum",
        "prompt_mode": "davpt",
        "use_prompt_ml": True,
        "num_prompts": 5,
        "ml_beta": 0.05,
        "ml_lambda": 0.05,
        "ml_last_n": 1,
    }
    for key, value in expected.items():
        if kwargs.get(key) != value:
            raise ValueError(f"3DINO seed {seed}: expected model_kwargs.{key}={value!r}, got {kwargs.get(key)!r}")
    dense.update({"key": f"densenet_seed{seed}", "family": "densenet", "seed": seed})
    ours.update({"key": f"ours_seed{seed}", "family": "ours", "seed": seed})
    return [dense, ours]


def get_estimator(method: str, random_state: int):
    if method == "logistic_stacking_pair":
        return LogisticRegression(C=0.1, penalty="l2", solver="lbfgs", max_iter=2000, random_state=random_state)
    if method == "mlp_tiny_h4_l2_1":
        return MLPClassifier(hidden_layer_sizes=(4,), activation="relu", solver="lbfgs", alpha=1.0,
                             max_iter=500, random_state=random_state)
    if method == "mlp_small_h8_l2_10":
        return MLPClassifier(hidden_layer_sizes=(8,), activation="relu", solver="lbfgs", alpha=10.0,
                             max_iter=500, random_state=random_state)
    if method == "decision_tree_d2_leaf20":
        return DecisionTreeClassifier(max_depth=2, min_samples_leaf=20, random_state=random_state)
    if method == "random_forest_64_d3_leaf10":
        return RandomForestClassifier(n_estimators=64, max_depth=3, min_samples_leaf=10,
                                      max_features=1.0, n_jobs=1, random_state=random_state)
    if method == "extra_trees_64_d3_leaf10":
        return ExtraTreesClassifier(n_estimators=64, max_depth=3, min_samples_leaf=10,
                                    max_features=1.0, n_jobs=1, random_state=random_state)
    if method == "hist_gb_40_d2_leaf15_l2_1":
        return HistGradientBoostingClassifier(loss="log_loss", learning_rate=0.05, max_iter=40,
                                              max_leaf_nodes=7, max_depth=2, min_samples_leaf=15,
                                              l2_regularization=1.0, early_stopping=False,
                                              random_state=random_state)
    raise KeyError(f"Unknown learned ensemble method: {method}")


def fit_estimator(method: str, features: np.ndarray, labels: np.ndarray, random_state: int):
    estimator = get_estimator(method, random_state)
    captured: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimator.fit(features, labels)
        captured = [f"{item.category.__name__}: {item.message}" for item in caught]
    if set(np.asarray(estimator.classes_, dtype=int).tolist()) != set(CLASS_IDS):
        raise RuntimeError(f"{method} fit did not learn all five KL classes")
    return estimator, captured


def estimator_probs(estimator, features: np.ndarray) -> np.ndarray:
    raw = estimator.predict_proba(features)
    output = np.zeros((len(features), 5), dtype=np.float32)
    output[:, np.asarray(estimator.classes_, dtype=int)] = np.asarray(raw, dtype=np.float32)
    return pilot._normalized(output)


def probabilities_for(
    method: str,
    dense_probs: np.ndarray,
    ours_probs: np.ndarray,
    estimator=None,
    dense_weight: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if method == "single_densenet":
        probs = dense_probs
        pred = probs.argmax(axis=1)
    elif method == "single_3dino_ours":
        probs = ours_probs
        pred = probs.argmax(axis=1)
    elif method == "hard_vote_pair":
        pred, probs = pilot._hard_vote(dense_probs, ours_probs)
    elif method in {"soft_mean_pair", "soft_median_pair"}:
        if method == "soft_mean_pair":
            probs = pilot._normalized((dense_probs + ours_probs) / 2.0)
        else:
            probs = pilot._normalized(np.median(np.stack([dense_probs, ours_probs], axis=0), axis=0))
        pred = probs.argmax(axis=1)
    elif method == "weighted_soft_pair":
        if dense_weight is None:
            raise ValueError("Frozen dense_weight is required for weighted soft voting")
        probs = pilot._normalized(dense_weight * dense_probs + (1.0 - dense_weight) * ours_probs)
        pred = probs.argmax(axis=1)
    else:
        if estimator is None:
            raise ValueError(f"Frozen estimator is required for {method}")
        features = np.concatenate([dense_probs, ours_probs], axis=1)
        probs = estimator_probs(estimator, features)
        pred = probs.argmax(axis=1)
    return np.asarray(pred, dtype=np.int64), np.asarray(probs, dtype=np.float32)


def metrics_row(seed: int, repeat: dict[str, Any], method: str, labels: np.ndarray,
                predictions: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    metrics = pilot._metrics(labels, predictions, probs)
    row = {
        "candidate_seed": int(seed),
        "repeat": int(repeat["repeat"]),
        "split_seed": int(repeat["split_seed"]),
        "method": method,
        "n_samples": int(len(labels)),
    }
    row.update({key: metrics.get(key) for key in METRIC_KEYS})
    row["confusion_matrix"] = metrics.get("confusion_matrix")
    row["per_class_metrics"] = metrics.get("per_class_metrics")
    return row


def run_repeated_cv(
    seed: int,
    dense_prediction: dict[str, np.ndarray],
    ours_prediction: dict[str, np.ndarray],
    fold_metadata: dict[str, Any],
    output_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    labels = dense_prediction["labels"].astype(np.int64)
    if not np.array_equal(labels, ours_prediction["labels"]):
        raise RuntimeError(f"Candidate validation labels differ at seed {seed}")
    dense_probs = dense_prediction["probs"]
    ours_probs = ours_prediction["probs"]
    rows: list[dict[str, Any]] = []
    fit_details: list[dict[str, Any]] = []
    cv_prediction_root = output_dir / "validation_cv_predictions" / f"seed{seed}"

    for repeat in fold_metadata["repeats"]:
        n = len(labels)
        oof_probs = {method: np.zeros((n, 5), dtype=np.float32) for method in CV_METHODS}
        oof_predictions = {method: np.full(n, -1, dtype=np.int64) for method in CV_METHODS}
        for fold in repeat["folds"]:
            fit_ids = np.asarray(fold["fit_indices"], dtype=np.int64)
            val_ids = np.asarray(fold["validation_indices"], dtype=np.int64)
            y_fit = labels[fit_ids]
            d_fit, o_fit = dense_probs[fit_ids], ours_probs[fit_ids]
            d_val, o_val = dense_probs[val_ids], ours_probs[val_ids]

            for method in SINGLE_METHODS:
                pred, probs = probabilities_for(method, d_val, o_val)
                oof_predictions[method][val_ids] = pred
                oof_probs[method][val_ids] = probs
            for method in ("hard_vote_pair", "soft_mean_pair", "soft_median_pair"):
                pred, probs = probabilities_for(method, d_val, o_val)
                oof_predictions[method][val_ids] = pred
                oof_probs[method][val_ids] = probs

            dense_weight, fit_nll = pilot.fit_weighted_soft(y_fit, d_fit, o_fit)
            pred, probs = probabilities_for("weighted_soft_pair", d_val, o_val, dense_weight=dense_weight)
            oof_predictions["weighted_soft_pair"][val_ids] = pred
            oof_probs["weighted_soft_pair"][val_ids] = probs
            fit_details.append({
                "candidate_seed": seed, "repeat": int(repeat["repeat"]),
                "split_seed": int(repeat["split_seed"]), "fold": int(fold["fold"]),
                "method": "weighted_soft_pair", "dense_weight": float(dense_weight),
                "ours_weight": float(1.0 - dense_weight), "fit_nll": float(fit_nll),
                "fit_samples": int(len(fit_ids)), "heldout_samples": int(len(val_ids)),
            })

            features_fit = np.concatenate([d_fit, o_fit], axis=1)
            features_val = np.concatenate([d_val, o_val], axis=1)
            learner_seed = int(repeat["split_seed"]) * 100 + int(fold["fold"])
            for method in RANKABLE_METHODS:
                if method in {"hard_vote_pair", "soft_mean_pair", "weighted_soft_pair"}:
                    continue
                estimator, fit_warnings = fit_estimator(method, features_fit, y_fit, learner_seed)
                probs = estimator_probs(estimator, features_val)
                oof_probs[method][val_ids] = probs
                oof_predictions[method][val_ids] = probs.argmax(axis=1)
                fit_details.append({
                    "candidate_seed": seed, "repeat": int(repeat["repeat"]),
                    "split_seed": int(repeat["split_seed"]), "fold": int(fold["fold"]),
                    "method": method, "params": estimator.get_params(deep=False),
                    "fit_samples": int(len(fit_ids)), "heldout_samples": int(len(val_ids)),
                    "warnings": fit_warnings,
                })

        for method in CV_METHODS:
            if np.any(oof_predictions[method] < 0):
                raise RuntimeError(f"Incomplete OOF predictions: seed={seed}, repeat={repeat['repeat']}, method={method}")
            row = metrics_row(seed, repeat, method, labels, oof_predictions[method], oof_probs[method])
            rows.append(row)
            pilot.write_npz(
                cv_prediction_root / f"repeat_{int(repeat['repeat']):02d}" / f"{method}.npz",
                sample_ids=dense_prediction["sample_ids"],
                patient_ids=dense_prediction["patient_ids"],
                labels=labels,
                predictions=oof_predictions[method],
                probs=oof_probs[method],
            )
        if not np.allclose(oof_probs["soft_mean_pair"], oof_probs["soft_median_pair"], atol=1e-7):
            raise RuntimeError("For two candidates, soft mean and coordinate median must be identical")
    return rows, fit_details


def summarize_cv(rows: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    bare = pd.DataFrame([{k: v for k, v in row.items() if k not in {"confusion_matrix", "per_class_metrics"}}
                         for row in rows])
    by_seed: list[dict[str, Any]] = []
    for (seed, method), group in bare.groupby(["candidate_seed", "method"], sort=False):
        item: dict[str, Any] = {"candidate_seed": int(seed), "method": method, "n_repeats": int(group["repeat"].nunique())}
        for metric in METRIC_KEYS:
            values = group[metric].dropna().to_numpy(dtype=np.float64)
            item[f"{metric}_cv_mean"] = float(values.mean()) if values.size else None
            item[f"{metric}_cv_sd_across_repeats"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
        by_seed.append(item)
    by_seed_frame = pd.DataFrame(by_seed)

    across_seed: list[dict[str, Any]] = []
    for method, group in by_seed_frame.groupby("method", sort=False):
        item = {"method": method, "n_candidate_seeds": int(group["candidate_seed"].nunique())}
        for metric in METRIC_KEYS:
            vals = group[f"{metric}_cv_mean"].dropna().to_numpy(dtype=np.float64)
            item[f"{metric}_mean_across_seeds"] = float(vals.mean()) if vals.size else None
            item[f"{metric}_sd_across_seeds"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
        across_seed.append(item)
    return bare, by_seed_frame, pd.DataFrame(across_seed)


def freeze_top5(
    by_seed_frame: pd.DataFrame,
    validation_predictions: dict[int, dict[str, dict[str, np.ndarray]]],
    output_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    seed42 = by_seed_frame[(by_seed_frame["candidate_seed"] == 42) & by_seed_frame["method"].isin(RANKABLE_METHODS)].copy()
    if seed42.empty:
        raise RuntimeError("No rankable ensemble methods were scored for seed 42")
    seed42.sort_values(
        ["accuracy_cv_mean", "kappa_cv_mean", "auc_macro_cv_mean", "f1_macro_cv_mean"],
        ascending=[False, False, False, False], inplace=True,
        kind="mergesort",
    )
    top_methods = seed42.head(5)["method"].tolist()
    pred42_dense = validation_predictions[42]["densenet"]
    pred42_ours = validation_predictions[42]["ours"]
    dense_probs = pred42_dense["probs"]
    ours_probs = pred42_ours["probs"]
    labels = pred42_dense["labels"].astype(np.int64)
    features = np.concatenate([dense_probs, ours_probs], axis=1)
    model_dir = output_dir / "frozen_ensemble_models"
    model_dir.mkdir(parents=True, exist_ok=True)

    frozen: dict[str, Any] = {
        "tuning_seed": 42,
        "fit_split": "complete validation split",
        "purpose": "freeze each predeclared method before test inference; top-5 is the validation-selected shortlist",
        "methods": {},
    }
    for method in RANKABLE_METHODS:
        if method == "weighted_soft_pair":
            weight, nll = pilot.fit_weighted_soft(labels, dense_probs, ours_probs)
            frozen["methods"][method] = {
                "dense_weight": float(weight), "ours_weight": float(1.0 - weight), "fit_nll": float(nll)
            }
        elif method in {"hard_vote_pair", "soft_mean_pair"}:
            frozen["methods"][method] = {"fixed": True}
        else:
            estimator, fit_warnings = fit_estimator(method, features, labels, random_state=42)
            import joblib
            model_path = model_dir / f"{method}.joblib"
            joblib.dump(estimator, model_path)
            frozen["methods"][method] = {
                "model_path": str(model_path.relative_to(ROOT)),
                "model_sha256": sha256_file(model_path),
                "params": estimator.get_params(deep=False),
                "classes": np.asarray(estimator.classes_, dtype=int).tolist(),
                "fit_warnings": fit_warnings,
                "fit_samples": int(len(labels)),
                "feature_order": [
                    *[f"densenet_seed42:KL{i}" for i in CLASS_IDS],
                    *[f"ours_seed42:KL{i}" for i in CLASS_IDS],
                ],
            }
    frozen["methods"]["soft_median_pair"] = {
        "equivalent_to": "soft_mean_pair",
        "reason": "coordinate-wise median of exactly two probability vectors equals their arithmetic mean",
    }

    top_records: list[dict[str, Any]] = []
    for rank, method in enumerate(top_methods, start=1):
        selected_row = seed42.loc[seed42["method"] == method].iloc[0].to_dict()
        record = {
            "rank": rank,
            "method": method,
            "validation_seed42_cv_accuracy_mean": float(selected_row["accuracy_cv_mean"]),
            "validation_seed42_cv_accuracy_sd": float(selected_row["accuracy_cv_sd_across_repeats"]),
            "validation_seed42_cv_qwk_mean": float(selected_row["kappa_cv_mean"]),
            "validation_seed42_cv_macro_f1_mean": float(selected_row["f1_macro_cv_mean"]),
            "validation_seed42_cv_macro_auc_mean": float(selected_row["auc_macro_cv_mean"]),
        }
        record["frozen_recipe"] = frozen["methods"][method]
        top_records.append(record)

    pilot.write_json(output_dir / "top5_ensemble_configs.json", {"ranking_seed": 42, "configs": top_records})
    pilot.write_json(output_dir / "frozen_ensemble_configs.json", frozen)
    pilot.write_json(output_dir / "validation_seed42_method_ranking.json", {
        "ranking_metric": "repeated grouped-CV Accuracy; ties by QWK, macro AUC, macro F1",
        "soft_median_pair_excluded_from_ranking_because_it_equals_soft_mean_pair": True,
        "ranked_methods": seed42.to_dict(orient="records"),
    })
    return top_records, frozen


def metrics_without_arrays(metrics: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metrics.items()
            if key not in {"confusion_matrix", "per_class_metrics"} and isinstance(value, (int, float))}


def main() -> None:
    global ACTIVE_OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--data-root", type=Path, default=MRI_ROOT)
    parser.add_argument("--pretrained-3dino", type=Path, default=PRETRAINED_3DINO)
    parser.add_argument("--fold-metadata", type=Path, default=FOLD_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    ACTIVE_OUT_DIR = args.out_dir
    args.out_dir = args.out_dir.resolve()
    ACTIVE_OUT_DIR = args.out_dir

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This campaign requires CUDA and BF16 support")
    if args.eval_batch_size < 1 or args.num_workers < 0:
        raise ValueError("eval-batch-size must be positive and num-workers non-negative")
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"Output directory is non-empty; use --resume to reuse it: {args.out_dir}")
    for path in (args.csv, args.data_root, args.pretrained_3dino, args.fold_metadata):
        if not path.exists():
            raise FileNotFoundError(path)

    if sha256_file(args.pretrained_3dino).lower() != EXPECTED_DINO_SHA256:
        raise RuntimeError("Local 3DINO pretrained file does not match the project-pinned SHA256")
    validation, test, csv_hash = load_splits(args.csv)
    check_images(validation, args.data_root, "validation")
    check_images(test, args.data_root, "test")
    fold_metadata = pilot.create_fold_metadata(args.csv, args.fold_metadata, candidate_seed=42)
    if fold_metadata.get("validation_rows") != len(validation) or fold_metadata.get("csv_sha256") != csv_hash:
        raise RuntimeError("Repeated-CV metadata does not match the pinned validation CSV")

    bundles = {seed: candidate_bundle(seed) for seed in SEEDS}
    all_candidates = [candidate for seed in SEEDS for candidate in bundles[seed]]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "run_manifest.json"
    if args.resume and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("csv_sha256") != csv_hash:
            raise RuntimeError("Existing run manifest uses a different CSV hash")
        if manifest.get("seeds") != list(SEEDS):
            raise RuntimeError("Existing run manifest has different model seeds")
    else:
        manifest = {
            "purpose": "two-candidate five-seed ensemble meta-learner campaign",
            "created_utc": now_utc(),
            "status": "running",
            "phase": "preflight",
            "seeds": list(SEEDS),
            "candidate_families": ["DenseNet121 MoCo full fine-tuning", "3DINO DenseBus weighted sum + DA-VPT B2_c050"],
            "csv_sha256": csv_hash,
            "validation_rows": int(len(validation)),
            "validation_patients": int(validation["id"].nunique()),
            "test_rows": int(len(test)),
            "test_patients": int(test["id"].nunique()),
            "test_patient_overlap_with_validation": 0,
            "fold_metadata_path": str(args.fold_metadata.relative_to(ROOT)),
            "fold_metadata_file_sha256": sha256_file(args.fold_metadata),
            "fold_metadata_payload_sha256": fold_metadata["metadata_sha256"],
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "amp": "bfloat16",
            "eval_batch_size": int(args.eval_batch_size),
            "num_workers": int(args.num_workers),
            "pretrained_3dino_sha256": sha256_file(args.pretrained_3dino),
            "candidate_checkpoints": {},
            "validation_cv_methods": list(CV_METHODS),
            "test_selection_rule": "All predeclared ensemble methods are evaluated on test after their recipes are frozen from validation; the Top 5 shortlist is selected by seed-42 repeated grouped-CV Accuracy, with ties by QWK, macro AUC, macro F1. Test results never select or change methods.",
            "test_inference_started": False,
            "test_results_used_for_selection": False,
            "validation_checkpoint_selection_caveat": "Every candidate checkpoint was selected using validation labels; CV results are conditional on those checkpoint choices.",
        }
    for candidate in all_candidates:
        manifest["candidate_checkpoints"][candidate["key"]] = {
            "checkpoint": str(candidate["checkpoint"].relative_to(ROOT)),
            "checkpoint_sha256": sha256_file(candidate["checkpoint"]),
            "meta": str(candidate["meta_path"].relative_to(ROOT)),
            "meta_sha256": sha256_file(candidate["meta_path"]),
            "model_name": candidate["meta"]["model_name"],
            "seed": candidate["seed"],
        }
    write_status(args.out_dir, manifest, "running", "validation_inference")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    validation_predictions: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    for seed in SEEDS:
        validation_predictions[seed] = {}
        for candidate in bundles[seed]:
            cache = args.out_dir / "candidate_predictions" / "validation" / f"{candidate['key']}.npz"
            cache_manifest_path = cache.with_suffix(".manifest.json")
            if args.resume and cache.is_file() and cache_manifest_path.is_file():
                cache_manifest = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
                expected_provenance = {
                    "checkpoint_sha256": sha256_file(candidate["checkpoint"]),
                    "meta_sha256": sha256_file(candidate["meta_path"]),
                    "csv_sha256": csv_hash,
                    "split": "validation",
                }
                if any(cache_manifest.get(k) != v for k, v in expected_provenance.items()):
                    raise RuntimeError(f"Validation cache provenance mismatch: {cache}")
                with np.load(cache, allow_pickle=False) as z:
                    prediction = {key: z[key] for key in z.files}
                if not np.array_equal(prediction.get("sample_ids"), expected_ids(validation)):
                    raise RuntimeError(f"Validation prediction IDs do not match CSV: {cache}")
                if not np.array_equal(prediction.get("labels"), validation["kl_grade"].to_numpy(dtype=np.int64)):
                    raise RuntimeError(f"Validation labels do not match CSV: {cache}")
                if prediction.get("probs", np.empty(0)).shape != (len(validation), 5):
                    raise RuntimeError(f"Validation probability shape is invalid: {cache}")
                if not np.isfinite(prediction["probs"]).all() or not np.allclose(
                    prediction["probs"].sum(axis=1), 1.0, atol=1e-5
                ):
                    raise RuntimeError(f"Validation probabilities are invalid: {cache}")
                if not np.array_equal(prediction["predictions"], prediction["probs"].argmax(axis=1)):
                    raise RuntimeError(f"Validation predictions disagree with probabilities: {cache}")
                actual_acc = float(np.mean(prediction["predictions"] == prediction["labels"]))
                prediction["inferred_accuracy"] = actual_acc
                print(f"[CACHE] {candidate['key']} validation acc={actual_acc:.6f}", flush=True)
            else:
                print(f"[GPU] infer validation {candidate['key']} n={len(validation)}", flush=True)
                model = (pilot.load_densenet_candidate(candidate, device) if candidate["family"] == "densenet"
                         else pilot.load_3dino_candidate(candidate, device))
                prediction = pilot.infer_validation(
                    model, validation, args.data_root, device, args.eval_batch_size,
                    use_bf16=True, num_workers=args.num_workers,
                )
                del model
                torch.cuda.empty_cache()
                prediction["inferred_accuracy"] = float(np.mean(prediction["predictions"] == prediction["labels"]))
                pilot.write_npz(cache, **{k: v for k, v in prediction.items() if k != "inferred_accuracy"})
                pilot.write_json(cache_manifest_path, {
                    "candidate": candidate["key"], "split": "validation",
                    "checkpoint_sha256": sha256_file(candidate["checkpoint"]),
                    "meta_sha256": sha256_file(candidate["meta_path"]), "csv_sha256": csv_hash,
                    "inferred_accuracy": prediction["inferred_accuracy"],
                })
            recorded = float(candidate["meta"].get("best_val_acc", -1.0))
            prediction["recorded_best_val_accuracy"] = recorded
            if abs(prediction["inferred_accuracy"] - recorded) > 0.01:
                raise RuntimeError(f"{candidate['key']} local validation inference differs from meta.json by >1pp")
            validation_predictions[seed][candidate["family"]] = prediction
            manifest.setdefault("candidate_validation_accuracy", {})[candidate["key"]] = {
                "recorded": recorded, "inferred": prediction["inferred_accuracy"],
                "difference": prediction["inferred_accuracy"] - recorded,
            }
            write_status(args.out_dir, manifest, "running", "validation_inference")

    write_status(args.out_dir, manifest, "running", "repeated_grouped_cv")
    cv_rows: list[dict[str, Any]] = []
    all_fit_details: list[dict[str, Any]] = []
    for seed in SEEDS:
        seed_rows, seed_details = run_repeated_cv(
            seed,
            validation_predictions[seed]["densenet"],
            validation_predictions[seed]["ours"],
            fold_metadata,
            args.out_dir,
        )
        cv_rows.extend(seed_rows)
        all_fit_details.extend(seed_details)
        write_status(args.out_dir, manifest, "running", f"cv_seed_{seed}_complete")

    repeat_frame = pd.DataFrame([{k: v for k, v in row.items() if k not in {"confusion_matrix", "per_class_metrics"}}
                                 for row in cv_rows])
    by_seed_rows: list[dict[str, Any]] = []
    for (seed, method), group in repeat_frame.groupby(["candidate_seed", "method"], sort=False):
        record: dict[str, Any] = {"candidate_seed": int(seed), "method": method, "n_repeats": int(group["repeat"].nunique())}
        for metric in METRIC_KEYS:
            values = group[metric].dropna().to_numpy(dtype=np.float64)
            record[f"{metric}_cv_mean"] = float(values.mean()) if values.size else None
            record[f"{metric}_cv_sd_across_repeats"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
        by_seed_rows.append(record)
    by_seed_frame = pd.DataFrame(by_seed_rows)
    _, _, across_seed_frame = summarize_cv(cv_rows)
    repeat_frame.to_csv(args.out_dir / "validation_cv_repeat_metrics.csv", index=False)
    by_seed_frame.to_csv(args.out_dir / "validation_cv_summary_by_seed.csv", index=False)
    across_seed_frame.to_csv(args.out_dir / "validation_cv_summary_across_seeds.csv", index=False)
    pilot.write_json(args.out_dir / "validation_cv_repeat_metrics.json", {"rows": cv_rows})
    pilot.write_json(args.out_dir / "cv_fit_details.json", {"fits": all_fit_details})

    top5, frozen = freeze_top5(by_seed_frame, validation_predictions, args.out_dir)
    manifest["top5_validation_selected"] = top5
    manifest["validation_frozen_utc"] = now_utc()
    manifest["frozen_recipe_seed"] = 42
    manifest["frozen_recipe_reused_for_seeds"] = list(SEEDS)
    write_status(args.out_dir, manifest, "running", "validation_frozen_test_inference")
    print("[FROZEN TOP5] " + ", ".join(item["method"] for item in top5), flush=True)

    manifest["test_inference_started"] = True
    manifest["test_inference_started_utc"] = now_utc()
    write_status(args.out_dir, manifest, "running", "test_inference")
    test_predictions: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    for seed in SEEDS:
        test_predictions[seed] = {}
        for candidate in bundles[seed]:
            cache = args.out_dir / "candidate_predictions" / "test" / f"{candidate['key']}.npz"
            cache_manifest_path = cache.with_suffix(".manifest.json")
            if args.resume and cache.is_file() and cache_manifest_path.is_file():
                cache_manifest = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
                expected_provenance = {
                    "checkpoint_sha256": sha256_file(candidate["checkpoint"]),
                    "meta_sha256": sha256_file(candidate["meta_path"]),
                    "csv_sha256": csv_hash,
                    "split": "test",
                }
                if any(cache_manifest.get(k) != v for k, v in expected_provenance.items()):
                    raise RuntimeError(f"Test cache provenance mismatch: {cache}")
                with np.load(cache, allow_pickle=False) as z:
                    prediction = {key: z[key] for key in z.files}
                if not np.array_equal(prediction.get("sample_ids"), expected_ids(test)):
                    raise RuntimeError(f"Test prediction IDs do not match CSV: {cache}")
                if not np.array_equal(prediction.get("labels"), test["kl_grade"].to_numpy(dtype=np.int64)):
                    raise RuntimeError(f"Test labels do not match CSV: {cache}")
                if prediction.get("probs", np.empty(0)).shape != (len(test), 5):
                    raise RuntimeError(f"Test probability shape is invalid: {cache}")
                if not np.isfinite(prediction["probs"]).all() or not np.allclose(
                    prediction["probs"].sum(axis=1), 1.0, atol=1e-5
                ):
                    raise RuntimeError(f"Test probabilities are invalid: {cache}")
                if not np.array_equal(prediction["predictions"], prediction["probs"].argmax(axis=1)):
                    raise RuntimeError(f"Test predictions disagree with probabilities: {cache}")
                print(f"[CACHE] {candidate['key']} test", flush=True)
            else:
                print(f"[GPU] infer test {candidate['key']} n={len(test)}", flush=True)
                model = (pilot.load_densenet_candidate(candidate, device) if candidate["family"] == "densenet"
                         else pilot.load_3dino_candidate(candidate, device))
                prediction = pilot.infer_validation(
                    model, test, args.data_root, device, args.eval_batch_size,
                    use_bf16=True, num_workers=args.num_workers,
                )
                del model
                torch.cuda.empty_cache()
                pilot.write_npz(cache, **prediction)
                pilot.write_json(cache_manifest_path, {
                    "candidate": candidate["key"], "split": "test",
                    "checkpoint_sha256": sha256_file(candidate["checkpoint"]),
                    "meta_sha256": sha256_file(candidate["meta_path"]), "csv_sha256": csv_hash,
                })
            test_predictions[seed][candidate["family"]] = prediction
            write_status(args.out_dir, manifest, "running", "test_inference")

    write_status(args.out_dir, manifest, "running", "frozen_recipe_test_evaluation")
    import joblib
    frozen_estimators: dict[str, Any] = {}
    for method, info in frozen["methods"].items():
        if "model_path" in info:
            frozen_estimators[method] = joblib.load(ROOT / info["model_path"])
    test_methods = list(CV_METHODS)
    test_rows: list[dict[str, Any]] = []
    test_results_json: list[dict[str, Any]] = []
    for seed in SEEDS:
        dense = test_predictions[seed]["densenet"]
        ours = test_predictions[seed]["ours"]
        if not np.array_equal(dense["sample_ids"], ours["sample_ids"]):
            raise RuntimeError(f"Test prediction IDs are misaligned at seed {seed}")
        if not np.array_equal(dense["labels"], ours["labels"]):
            raise RuntimeError(f"Test prediction labels are misaligned at seed {seed}")
        labels = dense["labels"].astype(np.int64)
        for method in test_methods:
            info = frozen["methods"].get(method, {})
            estimator = frozen_estimators.get(method)
            dense_weight = info.get("dense_weight")
            predictions, probs = probabilities_for(
                method, dense["probs"], ours["probs"], estimator=estimator,
                dense_weight=float(dense_weight) if dense_weight is not None else None,
            )
            metrics = pilot._metrics(labels, predictions, probs)
            row = {"candidate_seed": seed, "method": method}
            row.update(metrics_without_arrays(metrics))
            test_rows.append(row)
            test_results_json.append({
                "candidate_seed": seed, "method": method, "metrics": metrics,
                "recipe_fit_seed": 42 if method not in SINGLE_METHODS + ("hard_vote_pair", "soft_mean_pair", "soft_median_pair") else None,
                "recipe_config": info,
            })
            pred_path = args.out_dir / "test_method_predictions" / method / f"seed{seed}.npz"
            pilot.write_npz(pred_path, sample_ids=dense["sample_ids"], patient_ids=dense["patient_ids"],
                            labels=labels, predictions=predictions, probs=probs)
            cm = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
            pilot._plot_confusion(cm, args.out_dir / "test_confusion_matrices" / method / f"seed{seed}.png",
                                  f"{method} - test seed {seed}")

    test_frame = pd.DataFrame(test_rows)
    test_frame.to_csv(args.out_dir / "test_metrics_by_seed.csv", index=False)
    summary_rows: list[dict[str, Any]] = []
    for method, group in test_frame.groupby("method", sort=False):
        item: dict[str, Any] = {"method": method, "n_seeds": int(group["candidate_seed"].nunique()), "seeds": list(SEEDS)}
        for metric in METRIC_KEYS:
            values = group[metric].dropna().to_numpy(dtype=np.float64)
            item[f"{metric}_mean"] = float(values.mean()) if values.size else None
            item[f"{metric}_sd_sample"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
        summary_rows.append(item)
    test_summary = pd.DataFrame(summary_rows)
    test_summary.to_csv(args.out_dir / "test_mean_sd_across_seeds.csv", index=False)
    pilot.write_json(args.out_dir / "test_metrics_by_seed.json", {"rows": test_results_json})
    pilot.write_json(args.out_dir / "test_mean_sd_across_seeds.json", {"rows": summary_rows})

    manifest["test_methods_evaluated"] = test_methods
    manifest["test_inference_completed_utc"] = now_utc()
    manifest["test_results_used_for_selection"] = False
    manifest["mean_sd_definition"] = "mean and sample SD across candidate training seeds 42..46; SD is seed-to-seed variability, not a patient-level confidence interval"
    write_status(args.out_dir, manifest, "complete", "complete")
    print("\n[TEST MEAN +/- SAMPLE SD ACROSS SEEDS]", flush=True)
    print(test_summary.to_string(index=False), flush=True)
    print(f"\nCompleted artifacts: {args.out_dir}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        out = ACTIVE_OUT_DIR
        try:
            if out.exists() and (out / "run_manifest.json").is_file():
                manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
                manifest["error"] = f"{type(exc).__name__}: {exc}"
                manifest["traceback"] = traceback.format_exc()
                write_status(out, manifest, "failed", manifest.get("phase", "unknown"))
        except Exception:
            pass
        raise

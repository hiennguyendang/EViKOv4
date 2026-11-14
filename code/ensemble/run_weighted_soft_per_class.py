"""Fit and evaluate class-wise weighted soft voting on cached candidate scores.

Weights are fitted independently for each candidate model seed. Repeated
patient-grouped CV reports validation generalization; full-validation weights
are then used on the matching cached test probabilities. This script is CPU
only and does not load or infer candidate checkpoints.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

# Make CPU-only execution explicit before importing torch through the shared
# ensemble helpers.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "ensemble"))

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

import rerun_two_candidate_5seed_per_seed_refit as prior

campaign = prior.campaign
pilot = prior.pilot
SEEDS = campaign.SEEDS
SOURCE_DEFAULT = ROOT / "output" / "local_ensemble_two_candidate_5seed_meta_20261108"
OUTPUT_DEFAULT = ROOT / "output" / "local_ensemble_weighted_soft_per_class_20261108_v2"
ACTIVE_OUT_DIR = OUTPUT_DEFAULT
METRICS = campaign.METRIC_KEYS
CLASS_IDS = campaign.CLASS_IDS


def classwise_probabilities(
    dense_probs: np.ndarray,
    ours_probs: np.ndarray,
    dense_weights: np.ndarray,
) -> np.ndarray:
    weights = np.asarray(dense_weights, dtype=np.float64).reshape(1, 5)
    mixed = weights * np.asarray(dense_probs, dtype=np.float64) + (
        1.0 - weights
    ) * np.asarray(ours_probs, dtype=np.float64)
    mixed = np.clip(mixed, 1e-15, None)
    return mixed / mixed.sum(axis=1, keepdims=True)


def fit_classwise_weights(
    labels: np.ndarray,
    dense_probs: np.ndarray,
    ours_probs: np.ndarray,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Minimize validation NLL with one bounded DenseNet weight per KL class."""
    labels = np.asarray(labels, dtype=np.int64)

    dense_probs64 = np.asarray(dense_probs, dtype=np.float64)
    ours_probs64 = np.asarray(ours_probs, dtype=np.float64)
    delta = dense_probs64 - ours_probs64
    rows = np.arange(len(labels))

    def objective_and_gradient(weights: np.ndarray) -> tuple[float, np.ndarray]:
        mixed = np.asarray(weights, dtype=np.float64).reshape(1, 5) * dense_probs64 + (
            1.0 - np.asarray(weights, dtype=np.float64).reshape(1, 5)
        ) * ours_probs64
        mixed = np.clip(mixed, 1e-15, None)
        row_sums = mixed.sum(axis=1)
        nll = -np.log(mixed[rows, labels] / row_sums).mean()
        # d[-log(q_y / sum_k q_k)]/dw_j, averaged over patients.
        gradient = delta / row_sums[:, None]
        gradient[rows, labels] -= delta[rows, labels] / mixed[rows, labels]
        return float(nll), gradient.mean(axis=0)

    def objective(weights: np.ndarray) -> float:
        return objective_and_gradient(weights)[0]

    def gradient(weights: np.ndarray) -> np.ndarray:
        return objective_and_gradient(weights)[1]

    scalar_weight, _ = pilot.fit_weighted_soft(labels, dense_probs, ours_probs)
    starts = [
        np.full(5, scalar_weight, dtype=np.float64),
        np.full(5, 0.5, dtype=np.float64),
        np.full(5, 0.25, dtype=np.float64),
        np.full(5, 0.75, dtype=np.float64),
        np.zeros(5, dtype=np.float64),
        np.ones(5, dtype=np.float64),
        np.linspace(0.05, 0.95, 5, dtype=np.float64),
        np.linspace(0.95, 0.05, 5, dtype=np.float64),
    ]
    candidates: list[tuple[float, np.ndarray, dict[str, Any]]] = [
        (objective(start), start, {"success": True, "source": "initial_point"})
        for start in starts
    ]
    for start in starts:
        result = minimize(
            objective,
            x0=start,
            jac=gradient,
            method="L-BFGS-B",
            bounds=[(0.0, 1.0)] * 5,
            options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8, "maxls": 50},
        )
        weights = np.clip(np.asarray(result.x, dtype=np.float64), 0.0, 1.0)
        candidates.append((objective(weights), weights, {
            "success": bool(result.success),
            "message": str(result.message),
            "iterations": int(result.nit),
            "function_evaluations": int(result.nfev),
            "source": "L-BFGS-B",
        }))
    best_nll, best_weights, best_info = min(candidates, key=lambda item: item[0])
    return best_weights.astype(np.float64), float(best_nll), best_info


def weight_fields(weights: np.ndarray) -> dict[str, float]:
    return {
        f"densenet_weight_kl{class_id}": float(weights[class_id])
        for class_id in CLASS_IDS
    } | {
        f"ours_weight_kl{class_id}": float(1.0 - weights[class_id])
        for class_id in CLASS_IDS
    }


def make_metrics_row(seed: int, repeat: dict[str, Any], labels: np.ndarray,
                     predictions: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    metrics = pilot._metrics(labels, predictions, probs)
    row: dict[str, Any] = {
        "candidate_seed": int(seed),
        "repeat": int(repeat["repeat"]),
        "split_seed": int(repeat["split_seed"]),
        "method": "weighted_soft_per_class",
        "n_samples": int(len(labels)),
    }
    row.update({key: metrics.get(key) for key in METRICS})
    row["confusion_matrix"] = metrics.get("confusion_matrix")
    row["per_class_metrics"] = metrics.get("per_class_metrics")
    return row


def load_all_predictions(source_dir: Path, source_manifest: dict[str, Any],
                         csv_hash: str, validation: pd.DataFrame, test: pd.DataFrame):
    validation_predictions: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    test_predictions: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    validation_ids = campaign.expected_ids(validation)
    test_ids = campaign.expected_ids(test)
    validation_patients = validation["id"].astype(str).to_numpy()
    test_patients = test["id"].astype(str).to_numpy()
    validation_labels = validation["kl_grade"].to_numpy(dtype=np.int64)
    test_labels = test["kl_grade"].to_numpy(dtype=np.int64)

    for seed in SEEDS:
        validation_predictions[seed] = {}
        test_predictions[seed] = {}
        for family in ("densenet", "ours"):
            key = f"{family}_seed{seed}"
            candidate = source_manifest["candidate_checkpoints"][key]
            provenance_base = {
                "checkpoint_sha256": candidate["checkpoint_sha256"],
                "meta_sha256": candidate["meta_sha256"],
                "csv_sha256": csv_hash,
            }
            for split, destination, sample_ids, patient_ids, labels in (
                ("validation", validation_predictions, validation_ids, validation_patients, validation_labels),
                ("test", test_predictions, test_ids, test_patients, test_labels),
            ):
                prediction = prior.load_prediction_cache(
                    source_dir,
                    split,
                    key,
                    {**provenance_base, "split": split},
                    sample_ids,
                    patient_ids,
                    labels,
                )
                destination[seed][family] = prediction
    return validation_predictions, test_predictions


def main() -> None:
    global ACTIVE_OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=SOURCE_DEFAULT)
    parser.add_argument("--fold-metadata", type=Path, default=campaign.FOLD_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    source_dir = args.source_run.resolve()
    fold_path = args.fold_metadata.resolve()
    output_dir = args.out_dir.resolve()
    ACTIVE_OUT_DIR = output_dir
    if args.cpu_threads < 1:
        raise ValueError("cpu-threads must be at least 1")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is non-empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    source_manifest_path = source_dir / "run_manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("status") != "complete" or source_manifest.get("seeds") != list(SEEDS):
        raise RuntimeError("Source candidate prediction campaign is incomplete or has different seeds")
    if source_manifest.get("test_results_used_for_selection") is not False:
        raise RuntimeError("Source candidate campaign indicates test results were used for selection")

    validation, test, csv_hash = campaign.load_splits(campaign.CSV_PATH)
    if csv_hash != source_manifest.get("csv_sha256"):
        raise RuntimeError("Current CSV hash differs from source prediction campaign")
    fold_metadata = json.loads(fold_path.read_text(encoding="utf-8"))
    if fold_metadata.get("csv_sha256") != csv_hash or fold_metadata.get("validation_rows") != len(validation):
        raise RuntimeError("Grouped-CV metadata does not match the current validation CSV")
    if fold_metadata.get("n_splits") != 4 or fold_metadata.get("n_repeats") != 5:
        raise RuntimeError("Expected repeated grouped stratified 4-fold CV with five repeats")
    if set(validation["id"].astype(str)) & set(test["id"].astype(str)):
        raise RuntimeError("Patient IDs overlap between validation and test")

    manifest: dict[str, Any] = {
        "purpose": "post-hoc CPU evaluation of class-wise weighted soft voting",
        "created_utc": campaign.now_utc(),
        "status": "running",
        "phase": "preflight",
        "device": "CPU only; CUDA_VISIBLE_DEVICES is empty",
        "cpu_threads": int(args.cpu_threads),
        "seeds": list(SEEDS),
        "candidate_families": ["DenseNet121 MoCo full fine-tuning", "3DINO DenseBus weighted sum + DA-VPT B2_c050"],
        "method": "weighted_soft_per_class",
        "definition": "For class k, q_ik = w_k * p_dense_ik + (1-w_k) * p_ours_ik; normalize q_i across the five classes. Fit five bounded weights by minimizing validation NLL.",
        "optimizer": "scipy L-BFGS-B with analytic float64 gradient, bounds [0,1]^5, eight deterministic starts including the scalar-weight solution",
        "fit_policy": "Repeated patient-grouped stratified 4-fold CV on validation, then refit each seed's five weights on the full matching validation split and evaluate on the matching cached test predictions.",
        "post_hoc_test_caveat": "This method was added after test results for other methods had been inspected. Its test scores are exploratory and must not be used to revise the Top 5 or claim confirmatory superiority.",
        "top5_changed": False,
        "candidate_inference_reused": True,
        "source_run": str(source_dir.relative_to(ROOT)) if source_dir.is_relative_to(ROOT) else str(source_dir),
        "source_run_manifest_sha256": prior.sha256_file(source_manifest_path),
        "fold_metadata_path": str(fold_path.relative_to(ROOT)) if fold_path.is_relative_to(ROOT) else str(fold_path),
        "fold_metadata_sha256": prior.sha256_file(fold_path),
        "csv_sha256": csv_hash,
        "validation_rows": int(len(validation)),
        "validation_patients": int(validation["id"].nunique()),
        "test_rows": int(len(test)),
        "test_patients": int(test["id"].nunique()),
        "test_patient_overlap_with_validation": 0,
        "test_results_used_for_selection": False,
    }
    manifest_path = output_dir / "run_manifest.json"
    prior.update_manifest(manifest_path, manifest, "running", "load_cached_predictions")

    with threadpool_limits(limits=args.cpu_threads):
        validation_predictions, test_predictions = load_all_predictions(
            source_dir, source_manifest, csv_hash, validation, test
        )

        cv_rows: list[dict[str, Any]] = []
        cv_fold_weights: list[dict[str, Any]] = []
        for seed in SEEDS:
            dense = validation_predictions[seed]["densenet"]
            ours = validation_predictions[seed]["ours"]
            labels = dense["labels"].astype(np.int64)
            if not np.array_equal(labels, ours["labels"]):
                raise RuntimeError(f"Validation labels are misaligned at seed {seed}")
            for repeat in fold_metadata["repeats"]:
                n = len(labels)
                oof_probs = np.zeros((n, 5), dtype=np.float32)
                oof_predictions = np.full(n, -1, dtype=np.int64)
                for fold in repeat["folds"]:
                    fit_ids = np.asarray(fold["fit_indices"], dtype=np.int64)
                    val_ids = np.asarray(fold["validation_indices"], dtype=np.int64)
                    weights, fit_nll, optimizer = fit_classwise_weights(
                        labels[fit_ids], dense["probs"][fit_ids], ours["probs"][fit_ids]
                    )
                    probs = classwise_probabilities(
                        dense["probs"][val_ids], ours["probs"][val_ids], weights
                    )
                    oof_probs[val_ids] = probs
                    oof_predictions[val_ids] = probs.argmax(axis=1)
                    cv_fold_weights.append({
                        "candidate_seed": seed,
                        "repeat": int(repeat["repeat"]),
                        "split_seed": int(repeat["split_seed"]),
                        "fold": int(fold["fold"]),
                        "fit_samples": int(len(fit_ids)),
                        "fit_nll": fit_nll,
                        **weight_fields(weights),
                        "optimizer": optimizer,
                    })
                if np.any(oof_predictions < 0):
                    raise RuntimeError(f"Incomplete OOF predictions for seed {seed}, repeat {repeat['repeat']}")
                cv_rows.append(make_metrics_row(seed, repeat, labels, oof_predictions, oof_probs))
                pilot.write_npz(
                    output_dir / "validation_cv_predictions" / f"seed{seed}" / f"repeat_{int(repeat['repeat']):02d}.npz",
                    sample_ids=dense["sample_ids"], patient_ids=dense["patient_ids"],
                    labels=labels, predictions=oof_predictions, probs=oof_probs,
                )

        cv_frame = pd.DataFrame([
            {key: value for key, value in row.items() if key not in {"confusion_matrix", "per_class_metrics"}}
            for row in cv_rows
        ])
        cv_frame.to_csv(output_dir / "validation_cv_repeat_metrics.csv", index=False)
        pd.DataFrame(cv_fold_weights).to_csv(output_dir / "validation_cv_fold_weights.csv", index=False)
        pilot.write_json(output_dir / "validation_cv_repeat_metrics.json", {"rows": cv_rows})
        cv_summary: list[dict[str, Any]] = []
        for seed, group in cv_frame.groupby("candidate_seed", sort=True):
            item: dict[str, Any] = {"candidate_seed": int(seed), "n_repeats": int(group["repeat"].nunique())}
            for metric in METRICS:
                values = group[metric].dropna().to_numpy(dtype=np.float64)
                item[f"{metric}_mean_across_repeats"] = float(values.mean()) if values.size else None
                item[f"{metric}_sd_across_repeats"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
            cv_summary.append(item)
        pd.DataFrame(cv_summary).to_csv(output_dir / "validation_cv_summary_by_seed.csv", index=False)

        prior.update_manifest(manifest_path, manifest, "running", "fit_full_validation_and_test")
        full_weights: list[dict[str, Any]] = []
        test_rows: list[dict[str, Any]] = []
        test_json_rows: list[dict[str, Any]] = []
        for seed in SEEDS:
            dense_val = validation_predictions[seed]["densenet"]
            ours_val = validation_predictions[seed]["ours"]
            labels_val = dense_val["labels"].astype(np.int64)
            weights, fit_nll, optimizer = fit_classwise_weights(
                labels_val, dense_val["probs"], ours_val["probs"]
            )
            weight_record = {
                "candidate_seed": seed,
                "fit_samples": int(len(labels_val)),
                "fit_nll": fit_nll,
                **weight_fields(weights),
                "optimizer": optimizer,
            }
            full_weights.append(weight_record)
            dense_test = test_predictions[seed]["densenet"]
            ours_test = test_predictions[seed]["ours"]
            if not np.array_equal(dense_test["sample_ids"], ours_test["sample_ids"]):
                raise RuntimeError(f"Test sample IDs are misaligned at seed {seed}")
            probs = classwise_probabilities(dense_test["probs"], ours_test["probs"], weights)
            predictions = probs.argmax(axis=1)
            labels_test = dense_test["labels"].astype(np.int64)
            metrics = pilot._metrics(labels_test, predictions, probs)
            row: dict[str, Any] = {"candidate_seed": seed, "method": "weighted_soft_per_class"}
            row.update(campaign.metrics_without_arrays(metrics))
            test_rows.append(row)
            test_json_rows.append({
                "candidate_seed": seed,
                "method": "weighted_soft_per_class",
                "metrics": metrics,
                "recipe_fit_seed": seed,
                "recipe_config": weight_record,
            })
            pilot.write_npz(
                output_dir / "test_method_predictions" / f"seed{seed}.npz",
                sample_ids=dense_test["sample_ids"], patient_ids=dense_test["patient_ids"],
                labels=labels_test, predictions=predictions, probs=probs,
            )
            pilot._plot_confusion(
                np.asarray(metrics["confusion_matrix"], dtype=np.int64),
                output_dir / "test_confusion_matrices" / f"seed{seed}.png",
                f"weighted_soft_per_class - test seed {seed}",
            )

        pd.DataFrame(full_weights).to_csv(output_dir / "validation_fitted_weights_by_seed.csv", index=False)
        pilot.write_json(output_dir / "validation_fitted_weights_by_seed.json", {"rows": full_weights})
        test_frame = pd.DataFrame(test_rows)
        test_frame.to_csv(output_dir / "test_metrics_by_seed.csv", index=False)
        pilot.write_json(output_dir / "test_metrics_by_seed.json", {"rows": test_json_rows})
        summary: dict[str, Any] = {
            "method": "weighted_soft_per_class",
            "n_seeds": len(SEEDS),
            "seeds": list(SEEDS),
        }
        for metric in METRICS:
            values = test_frame[metric].dropna().to_numpy(dtype=np.float64)
            summary[f"{metric}_mean"] = float(values.mean()) if values.size else None
            summary[f"{metric}_sd_sample"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
        pd.DataFrame([summary]).to_csv(output_dir / "test_mean_sd_across_seeds.csv", index=False)
        pilot.write_json(output_dir / "test_mean_sd_across_seeds.json", {"rows": [summary]})

    manifest["test_methods_evaluated"] = ["weighted_soft_per_class"]
    manifest["test_results_used_for_selection"] = False
    manifest["completed_utc"] = campaign.now_utc()
    prior.update_manifest(manifest_path, manifest, "complete", "complete")
    print("[FULL-VALIDATION CLASS-WISE WEIGHTS]")
    print(pd.DataFrame(full_weights).drop(columns="optimizer").to_string(index=False))
    print("\n[REPEATED GROUPED-CV BY CANDIDATE SEED]")
    print(pd.DataFrame(cv_summary).to_string(index=False))
    print("\n[TEST METRICS BY SEED]")
    print(test_frame.to_string(index=False))
    print("\n[TEST MEAN +/- SAMPLE SD]")
    print(pd.DataFrame([summary]).to_string(index=False))
    print(f"\nCompleted CPU-only artifacts: {output_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        try:
            if ACTIVE_OUT_DIR.exists() and (ACTIVE_OUT_DIR / "run_manifest.json").is_file():
                manifest = json.loads((ACTIVE_OUT_DIR / "run_manifest.json").read_text(encoding="utf-8"))
                manifest["error"] = f"{type(exc).__name__}: {exc}"
                manifest["traceback"] = traceback.format_exc()
                prior.update_manifest(
                    ACTIVE_OUT_DIR / "run_manifest.json", manifest, "failed", manifest.get("phase", "unknown")
                )
        except Exception:
            pass
        raise

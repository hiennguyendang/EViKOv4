"""Refit fixed ensemble methods separately for each candidate model seed.

The method list, hyperparameters, and validation-seed-42 Top-5 shortlist are
read from the completed campaign. Each learned recipe is then fitted on the
full validation predictions of the matching candidate seed and evaluated on
that seed's cached test predictions. Candidate inference is reused verbatim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "ensemble"))

import joblib
import numpy as np
import pandas as pd

import run_local_two_candidate_5seed_meta as campaign
import run_local_two_candidate_ensemble as pilot

SOURCE_DEFAULT = ROOT / "output" / "local_ensemble_two_candidate_5seed_meta_20261108"
OUTPUT_DEFAULT = ROOT / "output" / "local_ensemble_two_candidate_5seed_meta_per_seed_refit_20261108"
ACTIVE_OUT_DIR = OUTPUT_DEFAULT
STATIC_METHODS = {
    "single_densenet", "single_3dino_ours", "hard_vote_pair",
    "soft_mean_pair", "soft_median_pair",
}
LEARNED_METHODS = tuple(method for method in campaign.CV_METHODS if method not in STATIC_METHODS)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def update_manifest(path: Path, manifest: dict[str, Any], status: str, phase: str) -> None:
    manifest["status"] = status
    manifest["phase"] = phase
    manifest["updated_utc"] = now_utc()
    write_json(path, manifest)


def load_prediction_cache(
    source_dir: Path,
    split: str,
    candidate_key: str,
    expected_manifest: dict[str, Any],
    expected_sample_ids: np.ndarray,
    expected_patient_ids: np.ndarray,
    expected_labels: np.ndarray,
) -> dict[str, np.ndarray]:
    cache = source_dir / "candidate_predictions" / split / f"{candidate_key}.npz"
    cache_manifest_path = cache.with_suffix(".manifest.json")
    if not cache.is_file() or not cache_manifest_path.is_file():
        raise FileNotFoundError(f"Missing cached {split} prediction or provenance: {cache}")
    cache_manifest = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
    for key in ("checkpoint_sha256", "meta_sha256", "csv_sha256", "split"):
        if cache_manifest.get(key) != expected_manifest.get(key):
            raise RuntimeError(f"{candidate_key} {split} cache provenance mismatch for {key}")
    with np.load(cache, allow_pickle=False) as archive:
        prediction = {key: archive[key] for key in archive.files}
    required = {"sample_ids", "patient_ids", "labels", "predictions", "probs"}
    if not required.issubset(prediction):
        raise RuntimeError(f"Cache {cache} lacks fields {sorted(required - set(prediction))}")
    if not np.array_equal(prediction["sample_ids"].astype(str), expected_sample_ids.astype(str)):
        raise RuntimeError(f"Cached {split} sample IDs differ from the current CSV: {candidate_key}")
    if not np.array_equal(prediction["patient_ids"].astype(str), expected_patient_ids.astype(str)):
        raise RuntimeError(f"Cached {split} patient IDs differ from the current CSV: {candidate_key}")
    if not np.array_equal(prediction["labels"].astype(np.int64), expected_labels.astype(np.int64)):
        raise RuntimeError(f"Cached {split} labels differ from the current CSV: {candidate_key}")
    probs = prediction["probs"]
    if probs.shape != (len(expected_labels), 5) or not np.isfinite(probs).all():
        raise RuntimeError(f"Cached {split} probabilities have invalid shape or values: {candidate_key}")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError(f"Cached {split} probabilities are not normalized: {candidate_key}")
    if not np.array_equal(prediction["predictions"], probs.argmax(axis=1)):
        raise RuntimeError(f"Cached {split} predictions disagree with probabilities: {candidate_key}")
    return prediction


def fit_seed_recipes(
    seed: int,
    dense: dict[str, np.ndarray],
    ours: dict[str, np.ndarray],
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    labels = dense["labels"].astype(np.int64)
    if not np.array_equal(labels, ours["labels"]):
        raise RuntimeError(f"Validation labels are misaligned for seed {seed}")
    dense_probs, ours_probs = dense["probs"], ours["probs"]
    features = np.concatenate([dense_probs, ours_probs], axis=1)
    recipes: dict[str, Any] = {}
    estimators: dict[str, Any] = {}
    seed_model_dir = output_dir / "fitted_meta_models" / f"seed{seed}"
    seed_model_dir.mkdir(parents=True, exist_ok=True)

    for method in campaign.CV_METHODS:
        if method in STATIC_METHODS:
            recipes[method] = {"fit_required": False, "recipe": "fixed"}
            continue
        if method == "weighted_soft_pair":
            weight, nll = pilot.fit_weighted_soft(labels, dense_probs, ours_probs)
            recipes[method] = {
                "fit_required": True,
                "fit_seed": int(seed),
                "fit_split": "complete validation split",
                "fit_samples": int(len(labels)),
                "dense_weight": float(weight),
                "ours_weight": float(1.0 - weight),
                "fit_nll": float(nll),
            }
            continue

        estimator, fit_warnings = campaign.fit_estimator(
            method, features, labels, random_state=42
        )
        model_path = seed_model_dir / f"{method}.joblib"
        joblib.dump(estimator, model_path)
        recipes[method] = {
            "fit_required": True,
            "fit_seed": int(seed),
            "fit_split": "complete validation split",
            "fit_samples": int(len(labels)),
            "fit_random_state": 42,
            "params": estimator.get_params(deep=False),
            "classes": np.asarray(estimator.classes_, dtype=int).tolist(),
            "fit_warnings": fit_warnings,
            "model_path": str(model_path.relative_to(ROOT)),
            "model_sha256": sha256_file(model_path),
            "feature_order": [
                *[f"densenet_seed{seed}:KL{i}" for i in campaign.CLASS_IDS],
                *[f"ours_seed{seed}:KL{i}" for i in campaign.CLASS_IDS],
            ],
        }
        estimators[method] = estimator

    recipes["soft_median_pair"] = {
        "fit_required": False,
        "equivalent_to": "soft_mean_pair",
        "reason": "Coordinate-wise median of two probability vectors equals their arithmetic mean.",
    }
    return recipes, estimators


def main() -> None:
    global ACTIVE_OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=SOURCE_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()
    source_dir = args.source_run.resolve()
    output_dir = args.out_dir.resolve()
    ACTIVE_OUT_DIR = output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is non-empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    source_manifest_path = source_dir / "run_manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("status") != "complete":
        raise RuntimeError("Source campaign is not marked complete")
    if source_manifest.get("seeds") != list(campaign.SEEDS):
        raise RuntimeError("Source campaign has a different seed set")
    if source_manifest.get("test_results_used_for_selection") is not False:
        raise RuntimeError("Source campaign indicates test results were used for selection")

    validation, test, csv_hash = campaign.load_splits(campaign.CSV_PATH)
    if csv_hash != source_manifest.get("csv_sha256"):
        raise RuntimeError("Current CSV hash differs from source campaign")
    validation_ids = campaign.expected_ids(validation)
    test_ids = campaign.expected_ids(test)
    validation_patient_ids = validation["id"].astype(str).to_numpy()
    test_patient_ids = test["id"].astype(str).to_numpy()
    validation_labels = validation["kl_grade"].to_numpy(dtype=np.int64)
    test_labels = test["kl_grade"].to_numpy(dtype=np.int64)

    selection_path = source_dir / "top5_ensemble_configs.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("ranking_seed") != 42 or len(selection.get("configs", [])) != 5:
        raise RuntimeError("Source Top-5 selection is missing or does not use seed 42")
    top5_methods = [item["method"] for item in selection["configs"]]
    if any(method not in campaign.RANKABLE_METHODS for method in top5_methods):
        raise RuntimeError("Source Top-5 contains an unknown or non-rankable method")

    manifest: dict[str, Any] = {
        "purpose": "same ensemble methods and seed-42-selected Top-5, refitted per candidate seed",
        "created_utc": now_utc(),
        "status": "running",
        "phase": "preflight",
        "source_run": str(source_dir.relative_to(ROOT)) if source_dir.is_relative_to(ROOT) else str(source_dir),
        "source_run_manifest_sha256": sha256_file(source_manifest_path),
        "source_top5_sha256": sha256_file(selection_path),
        "seeds": list(campaign.SEEDS),
        "method_list": list(campaign.CV_METHODS),
        "top5_methods_frozen_from_seed42_cv": top5_methods,
        "top5_method_selection_changed": False,
        "method_hyperparameters_changed": False,
        "recipe_fit_policy": "For each model seed, fit each learned recipe on that seed pair's full validation probabilities and labels; evaluate on the matching seed pair's cached test probabilities.",
        "candidate_model_inference_reused_from_source_run": True,
        "csv_sha256": csv_hash,
        "validation_rows": int(len(validation)),
        "validation_patients": int(validation["id"].nunique()),
        "test_rows": int(len(test)),
        "test_patients": int(test["id"].nunique()),
        "test_patient_overlap_with_validation": 0,
        "candidate_checkpoint_hashes": source_manifest.get("candidate_checkpoints", {}),
        "test_results_used_for_selection": False,
        "mean_sd_definition": "mean and sample SD across paired candidate model seeds 42..46; SD is seed-to-seed variability, not a patient-level confidence interval",
    }
    manifest_path = output_dir / "run_manifest.json"
    update_manifest(manifest_path, manifest, "running", "load_cached_predictions")

    validation_predictions: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    test_predictions: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    for seed in campaign.SEEDS:
        validation_predictions[seed] = {}
        test_predictions[seed] = {}
        for family, prefix in (("densenet", "densenet"), ("ours", "ours")):
            candidate_key = f"{prefix}_seed{seed}"
            candidate_info = source_manifest["candidate_checkpoints"][candidate_key]
            for split, expected_ids, expected_patient_ids, labels, container in (
                ("validation", validation_ids, validation_patient_ids, validation_labels, validation_predictions),
                ("test", test_ids, test_patient_ids, test_labels, test_predictions),
            ):
                expected_provenance = {
                    "checkpoint_sha256": candidate_info["checkpoint_sha256"],
                    "meta_sha256": candidate_info["meta_sha256"],
                    "csv_sha256": csv_hash,
                    "split": split,
                }
                prediction = load_prediction_cache(
                    source_dir, split, candidate_key, expected_provenance,
                    expected_ids, expected_patient_ids, labels,
                )
                container[seed][family] = prediction

    update_manifest(manifest_path, manifest, "running", "fit_recipes_per_seed")
    per_seed_recipes: dict[str, Any] = {}
    per_seed_estimators: dict[int, dict[str, Any]] = {}
    weight_rows: list[dict[str, Any]] = []
    for seed in campaign.SEEDS:
        recipes, estimators = fit_seed_recipes(
            seed,
            validation_predictions[seed]["densenet"],
            validation_predictions[seed]["ours"],
            output_dir,
        )
        per_seed_recipes[str(seed)] = recipes
        per_seed_estimators[seed] = estimators
        weighted = recipes["weighted_soft_pair"]
        weight_rows.append({
            "candidate_seed": seed,
            "dense_weight": weighted["dense_weight"],
            "ours_weight": weighted["ours_weight"],
            "validation_fit_nll": weighted["fit_nll"],
        })
    write_json(output_dir / "validation_fitted_recipes_by_seed.json", {
        "fit_policy": manifest["recipe_fit_policy"],
        "top5_methods_frozen_from_seed42_cv": top5_methods,
        "methods": per_seed_recipes,
    })
    pd.DataFrame(weight_rows).to_csv(output_dir / "weighted_soft_weights_by_seed.csv", index=False)

    update_manifest(manifest_path, manifest, "running", "test_evaluation")
    test_rows: list[dict[str, Any]] = []
    test_json_rows: list[dict[str, Any]] = []
    for seed in campaign.SEEDS:
        dense = test_predictions[seed]["densenet"]
        ours = test_predictions[seed]["ours"]
        if not np.array_equal(dense["sample_ids"], ours["sample_ids"]):
            raise RuntimeError(f"Test candidate IDs are misaligned for seed {seed}")
        if not np.array_equal(dense["labels"], ours["labels"]):
            raise RuntimeError(f"Test candidate labels are misaligned for seed {seed}")
        recipes = per_seed_recipes[str(seed)]
        for method in campaign.CV_METHODS:
            recipe = recipes.get(method, {})
            estimator = per_seed_estimators[seed].get(method)
            dense_weight = recipe.get("dense_weight")
            predictions, probs = campaign.probabilities_for(
                method, dense["probs"], ours["probs"], estimator=estimator,
                dense_weight=float(dense_weight) if dense_weight is not None else None,
            )
            metrics = pilot._metrics(test_labels, predictions, probs)
            row = {"candidate_seed": seed, "method": method}
            row.update(campaign.metrics_without_arrays(metrics))
            test_rows.append(row)
            test_json_rows.append({
                "candidate_seed": seed,
                "method": method,
                "metrics": metrics,
                "recipe_fit_seed": seed if recipe.get("fit_required") else None,
                "recipe_config": recipe,
            })
            pred_path = output_dir / "test_method_predictions" / method / f"seed{seed}.npz"
            pilot.write_npz(
                pred_path,
                sample_ids=dense["sample_ids"], patient_ids=dense["patient_ids"],
                labels=test_labels, predictions=predictions, probs=probs,
            )
            pilot._plot_confusion(
                np.asarray(metrics["confusion_matrix"], dtype=np.int64),
                output_dir / "test_confusion_matrices" / method / f"seed{seed}.png",
                f"{method} - per-seed refit - test seed {seed}",
            )

    test_frame = pd.DataFrame(test_rows)
    test_frame.to_csv(output_dir / "test_metrics_by_seed.csv", index=False)
    summary_rows: list[dict[str, Any]] = []
    for method, group in test_frame.groupby("method", sort=False):
        item: dict[str, Any] = {
            "method": method,
            "n_seeds": int(group["candidate_seed"].nunique()),
            "seeds": list(campaign.SEEDS),
        }
        for metric in campaign.METRIC_KEYS:
            values = group[metric].dropna().to_numpy(dtype=np.float64)
            item[f"{metric}_mean"] = float(values.mean()) if values.size else None
            item[f"{metric}_sd_sample"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
        summary_rows.append(item)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "test_mean_sd_across_seeds.csv", index=False)
    write_json(output_dir / "test_metrics_by_seed.json", {"rows": test_json_rows})
    write_json(output_dir / "test_mean_sd_across_seeds.json", {"rows": summary_rows})
    write_json(output_dir / "top5_ensemble_configs.json", {
        **selection,
        "note": "Top-5 list and method definitions are unchanged from the seed-42 CV source campaign; learned recipes are refit separately per candidate seed.",
    })

    manifest["test_methods_evaluated"] = list(campaign.CV_METHODS)
    manifest["test_prediction_files"] = len(test_json_rows)
    manifest["test_confusion_matrices"] = len(test_json_rows)
    manifest["test_results_used_for_selection"] = False
    manifest["completed_utc"] = now_utc()
    update_manifest(manifest_path, manifest, "complete", "complete")
    print("[WEIGHTED SOFT WEIGHTS FIT PER SEED]")
    print(pd.DataFrame(weight_rows).to_string(index=False))
    print("\n[TEST MEAN +/- SAMPLE SD ACROSS SEEDS]")
    print(summary.to_string(index=False))
    print(f"\nCompleted artifacts: {output_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        try:
            if ACTIVE_OUT_DIR.exists() and (ACTIVE_OUT_DIR / "run_manifest.json").is_file():
                error_manifest = json.loads((ACTIVE_OUT_DIR / "run_manifest.json").read_text(encoding="utf-8"))
                error_manifest["error"] = f"{type(exc).__name__}: {exc}"
                error_manifest["traceback"] = traceback.format_exc()
                update_manifest(ACTIVE_OUT_DIR / "run_manifest.json", error_manifest, "failed", error_manifest.get("phase", "unknown"))
        except Exception:
            pass
        raise

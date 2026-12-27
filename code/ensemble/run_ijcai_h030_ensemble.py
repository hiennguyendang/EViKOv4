"""Rerun the IJCAI seven-candidate, 960-recipe ensemble study with h030 EViKO.

The six unchanged candidates reuse prior validation/test probability caches
when present, after checkpoint, metadata, CSV, pretrained-weight, sample-order,
and label hash checks. Missing cache entries are inferred from the supplied
checkpoints. h030 validation predictions are generated from its five supplied
checkpoints; its saved test predictions are reused after row-order validation.

Selection follows the paper design: choose 96 recipes by mean repeated grouped
CV Accuracy (8 full-FT recipes and 22 from each of four other pools), evaluate
those on the saved test probabilities, and report the two highest mean test
Accuracy recipes per pool as requested. Because the final within-pool display
ranking uses test Accuracy, those displayed ranks are exploratory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
ENSEMBLE_CODE = CODE / "ensemble"
sys.path.insert(0, str(CODE / "baselines"))
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(ENSEMBLE_CODE))

import run_full_pool_5seed_exhaustive_gpu_reduced as core  # noqa: E402


SERVER_ROOT = Path(os.environ.get("EVKO_SERVER_ROOT", ROOT))
CHECKPOINTS_ROOT = Path(os.environ.get(
    "EVKO_CHECKPOINTS_ROOT", SERVER_ROOT / "checkpoints_usable" / "checkpoints"
))
DATA_ROOT = Path(os.environ.get("EVKO_DATA_ROOT", ROOT / "data"))
RUN_CACHE_ROOT = Path(os.environ.get(
    "EVKO_ENSEMBLE_CACHE_ROOT", ROOT / "data" / "ensemble_cv" / "candidate_predictions"
))
PRETRAINED = Path(os.environ.get("EVKO_3DINO_WEIGHTS", ROOT / "pretrained" / "3dino_vit_weights.pth"))
DEFAULT_OUT = ROOT / "output" / "local_ensemble_ijcai_h030_20261220"
CSV = Path(os.environ.get("EVKO_CSV", DATA_ROOT / "unified_xray_mri_label.csv"))
MRI_ROOT = Path(os.environ.get("EVKO_MRI_ROOT", DATA_ROOT / "SAG_3D_DESS_v2_full" / "MRI_Numpy"))
H030_KEY = "3dino_densebus_weighted_sum_h030_davpt"
H030_FOLDER = "15. 3DINO + DenseBus Weighted Sum h030+ DA-VPT"

PAPER_CANDIDATES = (
    {"key": "densenet_moco_full", "folder": "1. DenseNet121 MoCo full fine-tuning", "model": "densenet_moco_full", "model_aliases": ["densenet_moco_full", "densenet121_moco_full"], "family": "full_ft", "kind": "cnn", "backbone": "densenet121"},
    {"key": "resnet18_moco_full", "folder": "2. ResNet MoCo full fine-tuning", "model": "resnet18_moco_full", "family": "full_ft", "kind": "cnn", "backbone": "resnet18"},
    {"key": "3dino_adaptformer", "folder": "6. 3DINO + AdaptFormer", "model": "3dino_adaptformer", "family": "peft", "kind": "native_peft", "builder": "adaptformer"},
    {"key": "3dino_convpass", "folder": "7. 3DINO + ConvPass", "model": "3dino_convpass", "family": "peft", "kind": "native_peft", "builder": "convpass"},
    {"key": "3dino_dvpt", "folder": "8. 3DINO + DVPT", "model": "3dino_dvpt", "family": "peft", "kind": "native_peft", "builder": "dvpt"},
    {"key": "3dino_davpt_b2_c050", "folder": "9. 3DINO + DA-VPT", "model": "densetransformer_3dino", "family": "peft", "kind": "dino_adapter"},
    {"key": H030_KEY, "folder": H030_FOLDER, "model": "densetransformer_3dino", "family": "ours", "kind": "dino_adapter"},
)
PAPER_METHODS = (
    "hard_vote", "soft_mean", "soft_median", "weighted_soft",
    "logistic_c01", "mlp_tiny_h4_a1", "decision_tree_d2", "random_forest_64_d3",
)

_PROCESS_WORKER_THREADPOOL_LIMITER = None


def initialize_search_process() -> None:
    """Install the seven-candidate CPU-search globals in a spawned worker."""
    global _PROCESS_WORKER_THREADPOOL_LIMITER
    core.ROOT = SERVER_ROOT
    core.CSV_PATH = CSV
    core.MRI_ROOT = MRI_ROOT
    core.PRETRAINED_3DINO = PRETRAINED
    core.CANDIDATES = PAPER_CANDIDATES
    core.FIXED_METHODS = ("hard_vote", "soft_mean", "soft_median")
    core.LEARNED_WEIGHT_METHODS = ("weighted_soft",)
    core.STACKERS = ("logistic_c01", "mlp_tiny_h4_a1", "decision_tree_d2", "random_forest_64_d3")
    core.ALL_METHODS = PAPER_METHODS
    core.GPU_META_METHODS = frozenset()
    core.GPU_METHODS = frozenset()
    core.CPU_TREE_METHODS = frozenset({
        "weighted_soft", "logistic_c01", "mlp_tiny_h4_a1", "decision_tree_d2", "random_forest_64_d3",
    })
    _PROCESS_WORKER_THREADPOOL_LIMITER = core.threadpool_limits(limits=1)
    _PROCESS_WORKER_THREADPOOL_LIMITER.__enter__()


class SearchProcessPoolExecutor(ProcessPoolExecutor):
    def __init__(self, max_workers: int | None = None):
        super().__init__(
            max_workers=max_workers,
            initializer=initialize_search_process,
        )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_verified_cache(
    path: Path,
    manifest_path: Path,
    expected: dict[str, Any],
    frame: pd.DataFrame,
) -> dict[str, np.ndarray] | None:
    """Validate cache provenance and the prediction file's content hash."""
    if not path.is_file() or not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recorded_hash = manifest.get("prediction_sha256")
    if not recorded_hash:
        raise RuntimeError(f"Cache manifest has no prediction checksum: {manifest_path}")
    actual_hash = sha256(path)
    if actual_hash != recorded_hash:
        raise RuntimeError(
            f"Cached prediction checksum mismatch for {path}: "
            f"expected {recorded_hash}, found {actual_hash}"
        )
    return core.load_prediction_cache(path, manifest_path, expected, frame)


def pool_for(members: list[str]) -> str:
    full = {"densenet_moco_full", "resnet18_moco_full"}
    has_full = bool(set(members) & full)
    has_ours = H030_KEY in members
    if has_full:
        if has_ours:
            return "Hybrid w/ EViKO"
        if not (set(members) - full):
            return "Full-FT-only"
        return "Hybrid w/o EViKO"
    return "PEFT-only w/ EViKO" if has_ours else "PEFT-only w/o EViKO"


def configure_core(out_dir: Path) -> None:
    # The imported campaign engine supplies the audited model builders, R1
    # preprocessing, repeated grouped CV, and voting/meta-learner implementations.
    core.ROOT = SERVER_ROOT
    core.CSV_PATH = CSV
    core.MRI_ROOT = MRI_ROOT
    core.PRETRAINED_3DINO = PRETRAINED
    core.OUT_DEFAULT = out_dir
    core.CANDIDATES = PAPER_CANDIDATES
    core.FIXED_METHODS = ("hard_vote", "soft_mean", "soft_median")
    core.LEARNED_WEIGHT_METHODS = ("weighted_soft",)
    core.STACKERS = ("logistic_c01", "mlp_tiny_h4_a1", "decision_tree_d2", "random_forest_64_d3")
    core.ALL_METHODS = PAPER_METHODS
    core.GPU_META_METHODS = frozenset()
    core.GPU_METHODS = frozenset({*core.FIXED_METHODS, *core.GPU_META_METHODS})
    core.CPU_TREE_METHODS = frozenset({
        "weighted_soft", "logistic_c01", "mlp_tiny_h4_a1", "decision_tree_d2", "random_forest_64_d3",
    })
    core.ThreadPoolExecutor = SearchProcessPoolExecutor
    pretrained_hash = sha256(PRETRAINED)

    def candidate_paths(candidate: dict[str, Any], seed: int):
        folder = candidate["folder"]
        return (
            CHECKPOINTS_ROOT / folder / f"seed{seed}",
            CHECKPOINTS_ROOT / folder / f"seed{seed}" / "meta.json",
            CHECKPOINTS_ROOT / folder / f"seed{seed}" / "best.pt",
        )

    def enumerate_configs():
        import itertools
        result = []
        for size in range(2, len(PAPER_CANDIDATES) + 1):
            for members in itertools.combinations(range(len(PAPER_CANDIDATES)), size):
                for method in PAPER_METHODS:
                    result.append((members, method))
        return result

    original_candidate_prediction = core.candidate_prediction

    def candidate_prediction(record, split_name, frame, output_dir, csv_hash, device, eval_bs):
        key = record["key"]
        seed = int(record["seed"])
        dest = output_dir / "candidate_predictions" / split_name / f"{key}_seed{seed}.npz"
        dest_manifest = dest.with_suffix(".manifest.json")
        candidate_pretrained_hash = pretrained_hash if record["kind"] in {"dino_full", "dino_adapter", "native_peft"} else None
        provenance = {
            "candidate": key,
            "seed": seed,
            "split": split_name,
            "checkpoint_sha256": sha256(record["checkpoint"]),
            "meta_sha256": sha256(record["meta_path"]),
            "csv_sha256": csv_hash,
            "pretrained_3dino_sha256": candidate_pretrained_hash,
        }
        cached = load_verified_cache(dest, dest_manifest, provenance, frame)
        if cached is not None:
            return cached

        if key != H030_KEY:
            source = RUN_CACHE_ROOT / split_name / f"{key}_seed{seed}.npz"
            source_manifest = source.with_suffix(".manifest.json")
            if source.is_file() and source_manifest.is_file():
                cached = load_verified_cache(source, source_manifest, provenance, frame)
                if cached is None:
                    raise RuntimeError(f"Prior cache failed provenance validation: {source}")
                source_info = json.loads(source_manifest.read_text(encoding="utf-8"))
                core.save_prediction_cache(dest, dest_manifest, cached, {
                    **provenance,
                    "inference_batch_size": source_info.get("inference_batch_size"),
                    "amp": source_info.get("amp"),
                    "device": source_info.get("device"),
                    "reused_verified_cache": str(source.resolve()),
                })
                print(f"Verified cache reused: {key} seed{seed} {split_name}", flush=True)
                return cached
            print(
                f"No reusable cache for {key} seed{seed} {split_name}; running verified inference",
                flush=True,
            )
            return original_candidate_prediction(record, split_name, frame, output_dir, csv_hash, device, eval_bs)

        if split_name == "test":
            saved_path = record["run_dir"] / "test_evaluation" / "predictions.npz"
            metrics_path = record["run_dir"] / "test_evaluation" / "test_metrics.json"
            with np.load(saved_path, allow_pickle=False) as archive:
                probs = np.asarray(archive["probs"], dtype=np.float32)
                labels = np.asarray(archive["labels"], dtype=np.int64)
                predictions = np.asarray(archive["predictions"], dtype=np.int64)
            expected_labels = frame["kl_grade"].to_numpy(dtype=np.int64)
            if not np.array_equal(labels, expected_labels):
                raise RuntimeError(f"h030 saved test predictions are not in canonical CSV order: {saved_path}")
            if not np.array_equal(predictions, probs.argmax(axis=1)):
                raise RuntimeError(f"h030 saved predictions do not match probabilities: {saved_path}")
            if probs.shape != (len(frame), 5) or not np.allclose(probs.sum(axis=1), 1, atol=1e-5):
                raise RuntimeError(f"Invalid h030 probability array: {saved_path}")
            saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            computed_metrics = core.metric_bundle(labels, probs)
            for metric_key, computed_key in (
                ("accuracy", "accuracy"),
                ("kappa", "kappa"),
                ("auc_macro", "auc_macro"),
            ):
                if not np.isclose(
                    float(computed_metrics[computed_key]),
                    float(saved_metrics[metric_key]),
                    atol=1e-8,
                    rtol=0,
                ):
                    raise RuntimeError(
                        f"Saved h030 {metric_key} differs from probabilities for seed{seed}"
                    )
            confusion = computed_metrics["confusion_matrix"]
            if not np.array_equal(np.asarray(confusion), np.asarray(saved_metrics["confusion_matrix"])):
                raise RuntimeError(f"Confusion matrix differs from saved h030 test metrics for seed{seed}")
            arrays = {
                "sample_ids": core.sample_ids(frame),
                "patient_ids": frame["id"].astype(str).to_numpy(dtype=str),
                "sides": frame["side"].astype(str).to_numpy(dtype=str),
                "mri_paths": frame["mri_path"].astype(str).to_numpy(dtype=str),
                "labels": labels,
                "predictions": predictions,
                "probs": probs,
                "logits": np.log(np.clip(probs, 1e-12, 1.0)).astype(np.float32),
            }
            core.save_prediction_cache(dest, dest_manifest, arrays, {
                **provenance,
                "inference_batch_size": 4,
                "amp": "bfloat16",
                "device": "saved test_evaluation artifact",
                "reused_saved_test_predictions": str(saved_path.resolve()),
            })
            print(f"Verified h030 saved test probabilities reused for seed{seed}", flush=True)
            return arrays

        return original_candidate_prediction(record, split_name, frame, output_dir, csv_hash, device, eval_bs)

    core.candidate_paths = candidate_paths
    core.enumerate_configs = enumerate_configs
    core.candidate_prediction = candidate_prediction


def preflight_reusable_inputs() -> None:
    """Read-only provenance check for all reusable validation/test predictions."""
    if not CSV.is_file() or not MRI_ROOT.is_dir() or not PRETRAINED.is_file():
        raise FileNotFoundError("Required IJCAI CSV, MRI root, or pretrained weights are missing")
    validation, test_frame, csv_hash = core.load_splits(CSV)
    pretrained_hash = sha256(PRETRAINED)
    print(f"CSV SHA256: {csv_hash}", flush=True)
    print(f"3DINO pretrained SHA256: {pretrained_hash}", flush=True)

    for seed in core.SEEDS:
        for candidate in PAPER_CANDIDATES:
            record = core.load_candidate_record(candidate, seed)
            expected = {
                "candidate": record["key"],
                "seed": seed,
                "checkpoint_sha256": sha256(record["checkpoint"]),
                "meta_sha256": sha256(record["meta_path"]),
                "csv_sha256": csv_hash,
                "pretrained_3dino_sha256": (
                    pretrained_hash
                    if record["kind"] in {"dino_full", "dino_adapter", "native_peft"}
                    else None
                ),
            }
            if record["key"] != H030_KEY:
                for split_name, frame in (("validation", validation), ("test", test_frame)):
                    source = RUN_CACHE_ROOT / split_name / f"{record['key']}_seed{seed}.npz"
                    manifest = source.with_suffix(".manifest.json")
                    if source.is_file() and manifest.is_file():
                        load_verified_cache(source, manifest, {**expected, "split": split_name}, frame)
            else:
                saved = record["run_dir"] / "test_evaluation" / "predictions.npz"
                metrics_path = record["run_dir"] / "test_evaluation" / "test_metrics.json"
                if not saved.is_file() or not metrics_path.is_file():
                    raise FileNotFoundError(f"Missing h030 saved test predictions or metrics for seed{seed}")
                with np.load(saved, allow_pickle=False) as archive:
                    probs = np.asarray(archive["probs"], dtype=np.float32)
                    labels = np.asarray(archive["labels"], dtype=np.int64)
                    predictions = np.asarray(archive["predictions"], dtype=np.int64)
                expected_labels = test_frame["kl_grade"].to_numpy(dtype=np.int64)
                if not np.array_equal(labels, expected_labels):
                    raise RuntimeError(f"h030 test labels/order mismatch for seed{seed}: {saved}")
                if probs.shape != (len(test_frame), 5) or not np.isfinite(probs).all():
                    raise RuntimeError(f"Invalid h030 probability array: {saved}")
                if not np.allclose(probs.sum(axis=1), 1, atol=1e-5) or not np.array_equal(predictions, probs.argmax(1)):
                    raise RuntimeError(f"Invalid h030 probabilities or predictions for seed{seed}")
                computed = core.metric_bundle(labels, probs)
                saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                for metric in ("accuracy", "kappa", "auc_macro"):
                    if not np.isclose(float(computed[metric]), float(saved_metrics[metric]), atol=1e-8, rtol=0):
                        raise RuntimeError(f"h030 saved {metric} differs from probabilities for seed{seed}")
                if not np.array_equal(computed["confusion_matrix"], saved_metrics["confusion_matrix"]):
                    raise RuntimeError(f"h030 saved confusion matrix differs for seed{seed}")
            print(f"Validated {record['key']} seed{seed}", flush=True)


def choose_validation_recipes(out_dir: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    payload = json.loads((out_dir / "validation_cv_all_configurations.json").read_text(encoding="utf-8"))
    rows = payload["rows"]
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        pool = pool_for(row["members"])
        groups.setdefault(pool, []).append(row)
    expected_sizes = {
        "Full-FT-only": 8,
        "PEFT-only w/o EViKO": 88,
        "PEFT-only w/ EViKO": 120,
        "Hybrid w/o EViKO": 360,
        "Hybrid w/ EViKO": 384,
    }
    found_sizes = {name: len(groups.get(name, [])) for name in expected_sizes}
    if found_sizes != expected_sizes or len(rows) != 960:
        raise RuntimeError(f"Unexpected paper pool sizes or recipe count: {found_sizes}, total={len(rows)}")
    selected = []
    for pool, items in groups.items():
        items.sort(key=lambda row: (
            -float(row["val_accuracy_mean"]),
            -float(row.get("val_kappa_mean", 0.0)),
            str(row["config_id"]),
        ))
        quota = 8 if pool == "Full-FT-only" else 22
        for rank, row in enumerate(items[:quota], start=1):
            selected.append({**row, "validation_pool": pool, "validation_pool_rank": rank})
    if len(selected) != 96:
        raise RuntimeError(f"Expected 96 validation-selected recipes; selected {len(selected)}")
    selected.sort(key=lambda row: (row["validation_pool"], row["validation_pool_rank"]))
    core.write_json(out_dir / "validation_selected_96_by_pool.json", {
        "ranking_metric": "mean repeated grouped-CV Accuracy across seeds 42--46",
        "quotas": {**expected_sizes, "selected_per_non_full_ft_pool": 22, "total_selected": 96},
        "pool_sizes": found_sizes,
        "recipes": selected,
    })
    return selected, found_sizes


def evaluate_selected_test(selected: list[dict[str, Any]], out_dir: Path, eval_bs: int) -> dict[str, Any]:
    validation, test_frame, csv_hash = core.load_splits(CSV)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        raise RuntimeError("This ensemble run requires CUDA for fitted probability methods")
    records_by_seed = {
        seed: [core.load_candidate_record(candidate, seed) for candidate in PAPER_CANDIDATES]
        for seed in core.SEEDS
    }
    _, _, fold_payload_hash = core.load_splits(CSV)
    validation_cache: dict[int, np.ndarray] = {}
    test_cache: dict[int, np.ndarray] = {}
    for seed in core.SEEDS:
        val_members, test_members = [], []
        for candidate, record in zip(PAPER_CANDIDATES, records_by_seed[seed]):
            val = core.candidate_prediction(record, "validation", validation, out_dir, csv_hash, device, eval_bs)
            test = core.candidate_prediction(record, "test", test_frame, out_dir, csv_hash, device, eval_bs)
            val_members.append(val["probs"])
            test_members.append(test["probs"])
        validation_cache[seed] = np.stack(val_members, axis=0)
        test_cache[seed] = np.stack(test_members, axis=0)

    y_val = validation["kl_grade"].to_numpy(dtype=np.int64)
    y_test = test_frame["kl_grade"].to_numpy(dtype=np.int64)
    rows_by_id: dict[str, dict[str, Any]] = {}
    predictions_by_id: dict[str, dict[int, np.ndarray]] = {}
    for recipe_index, row in enumerate(selected, start=1):
        members = tuple(int(i) for i in row["member_indices"])
        method = row["method"]
        cid = row["config_id"]
        per_seed = []
        predictions_by_seed = {}
        for seed in core.SEEDS:
            p_val = np.transpose(validation_cache[seed][list(members)], (1, 0, 2)).astype(np.float64)
            p_test = np.transpose(test_cache[seed][list(members)], (1, 0, 2)).astype(np.float64)
            recipe = None
            recipe_info = {"fit_required": method not in core.FIXED_METHODS}
            if recipe_info["fit_required"]:
                recipe, fitted = core.fit_full_recipe(method, p_val, y_val, seed)
                recipe_info.update(fitted)
            pred_probs = core.apply_full_recipe(method, recipe, p_test)
            bundle = core.metric_bundle(y_test, pred_probs)
            per_seed.append({
                "seed": seed,
                **{metric: float(bundle[metric]) for metric in ("accuracy", "kappa", "auc_macro")},
                "confusion_matrix": np.asarray(bundle["confusion_matrix"], dtype=np.int64).tolist(),
                "fitted_recipe_info": recipe_info,
            })
            predictions_by_seed[seed] = np.asarray(bundle["probs"], dtype=np.float32)
        values = {
            metric: [seed_row[metric] for seed_row in per_seed]
            for metric in ("accuracy", "kappa", "auc_macro")
        }
        summary = {}
        for metric, vals in values.items():
            arr = np.asarray(vals, dtype=np.float64)
            summary[f"test_{metric}_mean"] = float(arr.mean())
            summary[f"test_{metric}_sd"] = float(arr.std(ddof=1))
        record = {
            "config_id": cid,
            "validation_pool": row["validation_pool"],
            "validation_pool_rank": row["validation_pool_rank"],
            "members": row["members"],
            "method": method,
            "validation_cv_accuracy_mean": float(row["val_accuracy_mean"]),
            "validation_cv_accuracy_sd_across_seed": float(row["val_accuracy_sd_across_seeds"]),
            **summary,
            "per_seed": per_seed,
        }
        rows_by_id[cid] = record
        predictions_by_id[cid] = predictions_by_seed
        config_dir = out_dir / "selected96_test" / cid
        config_dir.mkdir(parents=True, exist_ok=True)
        core.write_json(config_dir / "test_summary.json", record)
        for seed in core.SEEDS:
            np.savez_compressed(
                config_dir / f"seed{seed}_probabilities.npz",
                sample_ids=core.sample_ids(test_frame),
                labels=y_test,
                probs=predictions_by_seed[seed],
            )
        if recipe_index % 12 == 0 or recipe_index == len(selected):
            print(f"Evaluated {recipe_index}/{len(selected)} validation-selected test recipes", flush=True)

    pool_order = (
        "Full-FT-only",
        "PEFT-only w/o EViKO",
        "PEFT-only w/ EViKO",
        "Hybrid w/o EViKO",
        "Hybrid w/ EViKO",
    )
    top_two = {}
    for pool in pool_order:
        pool_rows = [rows_by_id[row["config_id"]] for row in selected if row["validation_pool"] == pool]
        pool_rows.sort(key=lambda item: (
            -item["test_accuracy_mean"],
            -item["validation_cv_accuracy_mean"],
            item["config_id"],
        ))
        for rank, item in enumerate(pool_rows, start=1):
            item["test_accuracy_rank_within_validation_selected_pool"] = rank
        top_two[pool] = pool_rows[:2]

    # The hybrid confusion matrix shown in the paper is the top test-Accuracy
    # recipe in the validation-selected Hybrid-with-EViKO pool, per the user's
    # requested reporting rule.
    hybrid_best = top_two["Hybrid w/ EViKO"][0]
    matrices = np.asarray([item["confusion_matrix"] for item in hybrid_best["per_seed"]], dtype=np.float64)
    mean_matrix = matrices.mean(axis=0)
    cm_dir = out_dir / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)
    cm_path = cm_dir / "hybrid_with_eviko_mean_confusion_seed42_46.csv"
    with cm_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_label/predicted_label", *(f"KL{i}" for i in range(5))])
        for index, values in enumerate(mean_matrix):
            writer.writerow([f"KL{index}", *(f"{value:.6f}" for value in values)])

    report_rows = []
    for pool in pool_order:
        for rank, item in enumerate(top_two[pool], start=1):
            report_rows.append({
                "pool": pool,
                "test_accuracy_rank": rank,
                "config_id": item["config_id"],
                "members": " + ".join(item["members"]),
                "method": item["method"],
                "validation_cv_accuracy_mean": item["validation_cv_accuracy_mean"],
                "test_accuracy_mean": item["test_accuracy_mean"],
                "test_accuracy_sd": item["test_accuracy_sd"],
                "test_qwk_mean": item["test_kappa_mean"],
                "test_qwk_sd": item["test_kappa_sd"],
                "test_macro_auc_mean": item["test_auc_macro_mean"],
                "test_macro_auc_sd": item["test_auc_macro_sd"],
            })
    pd.DataFrame(report_rows).to_csv(out_dir / "ijcai_top2_test_ranked_per_pool.csv", index=False)

    payload = {
        "campaign": "IJCAI paper 7-candidate, 8-method exhaustive ensemble with h030 EViKO",
        "candidate_count": 7,
        "candidate_keys": [candidate["key"] for candidate in PAPER_CANDIDATES],
        "method_count": 8,
        "methods": list(PAPER_METHODS),
        "candidate_subsets_minimum_size": 2,
        "recipe_count": 960,
        "validation_cv": {"folds": 4, "repeats": 5, "seeds": list(core.SEEDS), "ranking": "mean CV Accuracy over seeds 42--46"},
        "validation_selected_pool_sizes": {
            "Full-FT-only": 8,
            "PEFT-only w/o EViKO": 22,
            "PEFT-only w/ EViKO": 22,
            "Hybrid w/o EViKO": 22,
            "Hybrid w/ EViKO": 22,
        },
        "test_rows_selected_by_test_accuracy": True,
        "test_rank_note": "The two displayed configurations per pool are the highest mean test-Accuracy recipes among that pool's validation-selected recipes; treat these test-ranked rows as exploratory.",
        "test_seeds": list(core.SEEDS),
        "test_inference_rerun_for_unchanged_candidates": False,
        "h030_test_inference_rerun": False,
        "selected_96_test_evaluated": True,
        "top_two_test_accuracy_by_pool": top_two,
        "hybrid_with_eviko_confusion_matrix": str(cm_path.resolve()),
        "pool_sizes_before_quota": {pool: sum(pool_for(row["members"]) == pool for row in json.loads((out_dir / "validation_cv_all_configurations.json").read_text(encoding="utf-8"))["rows"]) for pool in pool_order},
    }
    core.write_json(out_dir / "ijcai_ensemble_summary.json", payload)
    print(f"Top-2 table: {out_dir / 'ijcai_top2_test_ranked_per_pool.csv'}")
    print(f"Summary: {out_dir / 'ijcai_ensemble_summary.json'}")
    return payload


def main() -> None:
    global SERVER_ROOT, CHECKPOINTS_ROOT, DATA_ROOT, RUN_CACHE_ROOT, PRETRAINED, CSV, MRI_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-root", type=Path, default=SERVER_ROOT,
                        help="asset root used for the default checkpoint directory")
    parser.add_argument("--checkpoints-root", type=Path, default=None,
                        help="directory containing the numbered candidate run folders")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--mri-root", type=Path, default=None)
    parser.add_argument("--pretrained", type=Path, default=PRETRAINED)
    parser.add_argument("--cache-root", type=Path, default=None,
                        help="optional verified prediction cache; missing entries are inferred")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--search-workers", type=int, default=4)
    parser.add_argument("--resume-search", action="store_true")
    parser.add_argument("--skip-search", action="store_true", help="resume from existing validation_cv_all_configurations.json")
    parser.add_argument("--preflight-only", action="store_true", help="validate source caches and h030 test artifacts without writing outputs")
    args = parser.parse_args()
    SERVER_ROOT = args.server_root.resolve()
    CHECKPOINTS_ROOT = (args.checkpoints_root or (
        args.server_root / "checkpoints_usable" / "checkpoints"
    )).resolve()
    DATA_ROOT = args.data_root.resolve()
    CSV = (args.csv or DATA_ROOT / "unified_xray_mri_label.csv").resolve()
    MRI_ROOT = (args.mri_root or DATA_ROOT / "SAG_3D_DESS_v2_full" / "MRI_Numpy").resolve()
    PRETRAINED = args.pretrained.resolve()
    RUN_CACHE_ROOT = (args.cache_root or DATA_ROOT / "ensemble_cv" / "candidate_predictions").resolve()
    out_dir = args.out_dir.resolve()
    configure_core(out_dir)
    if args.preflight_only:
        preflight_reusable_inputs()
        return
    if not args.skip_search:
        if out_dir.exists() and any(out_dir.iterdir()) and not args.resume_search:
            raise FileExistsError(f"Output directory already contains data; use --resume-search: {out_dir}")
        sys.argv = [
            str(ENSEMBLE_CODE / "run_full_pool_5seed_exhaustive_gpu_reduced.py"),
            "--out-dir", str(out_dir),
            "--eval-batch-size", str(args.eval_batch_size),
            "--search-workers", str(args.search_workers),
            "--search-only",
        ]
        if args.resume_search:
            sys.argv.append("--resume")
        core.main()
        manifest_path = out_dir / "run_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest.update({
                "campaign": "IJCAI paper 7-candidate, 8-method search; grouped validation quotas",
                "candidate_subsets_minimum_size": 2,
                "recipe_count": 960,
                "candidate_subset_count": 120,
                "methods": list(PAPER_METHODS),
                "method_count": 8,
                "meta_learner_specs": {
                    "weighted_soft": "global candidate weights fitted by NLL minimization on the simplex using SciPy SLSQP, maxiter=300, CPU",
                    "logistic_c01": "scikit-learn multinomial LogisticRegression, L2 C=0.1, L-BFGS, max_iter=2000, CPU",
                    "mlp_tiny_h4_a1": "scikit-learn MLPClassifier, one hidden layer of 4 ReLU units, L2 alpha=1, L-BFGS, max_iter=200, CPU",
                    "decision_tree_d2": "scikit-learn max_depth=2, min_samples_leaf=20, random_state=42, CPU",
                    "random_forest_64_d3": "64 trees, max_depth=3, min_samples_leaf=10, max_features=1.0, n_jobs=1, random_state=42, CPU",
                },
                "validation_pool_quota": {"Full-FT-only": 8, "each_other_pool": 22},
                "test_selection_policy": "Evaluate 96 validation-selected recipes, then report top two by mean test Accuracy within each pool; exploratory test ranking.",
                "search_executor": "ProcessPoolExecutor; one BLAS/OpenMP thread per CPU worker",
            })
            core.write_json(manifest_path, manifest)
    if not (out_dir / "validation_cv_all_configurations.json").is_file():
        raise FileNotFoundError(f"Missing completed validation search in {out_dir}")
    selected, pool_sizes = choose_validation_recipes(out_dir)
    print(f"Validation-selected 96 recipes from pool sizes: {pool_sizes}", flush=True)
    evaluate_selected_test(selected, out_dir, args.eval_batch_size)


if __name__ == "__main__":
    main()

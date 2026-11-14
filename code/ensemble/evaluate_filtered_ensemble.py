"""Rank and test a filtered subset of the exhaustive ensemble campaign."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import joblib

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
import run_full_pool_5seed_exhaustive as core  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_members(value: Any) -> list[str]:
    members = ast.literal_eval(value) if isinstance(value, str) else value
    if not isinstance(members, (list, tuple)) or not all(isinstance(x, str) for x in members):
        raise ValueError(f"Malformed ensemble members cell: {value!r}")
    return list(members)


def rank_filtered(
    source_dir: Path, cv_results: Path, output_dir: Path, excluded_candidates: set[str],
) -> dict[str, Any]:
    excluded_candidates = set(excluded_candidates)
    if not excluded_candidates:
        raise ValueError("At least one candidate must be excluded")
    csv_path = source_dir / "validation_cv_all_configurations.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing exhaustive validation table: {csv_path}")
    frame = pd.read_csv(csv_path)
    if len(frame) != 36_759 or frame["config_id"].nunique() != 36_759:
        raise RuntimeError(
            f"Expected 36,759 unique exhaustive configurations; found rows={len(frame)}, "
            f"unique={frame['config_id'].nunique()}"
        )
    frame["members_list"] = frame["members"].map(parse_members)
    eligible = frame.loc[
        frame["members_list"].map(lambda values: excluded_candidates.isdisjoint(values))
    ].copy()
    remaining_candidates = len(core.CANDIDATES) - len(excluded_candidates)
    expected_eligible = remaining_candidates + (
        ((2 ** remaining_candidates) - 1 - remaining_candidates) * len(core.ALL_METHODS)
    )
    if len(eligible) != expected_eligible:
        raise RuntimeError(
            f"Expected {expected_eligible} configs after excluding {sorted(excluded_candidates)}; "
            f"found {len(eligible)}"
        )

    by_accuracy = eligible.sort_values(
        ["val_accuracy_mean", "val_kappa_mean", "val_auc_macro_mean", "val_f1_macro_mean", "config_id"],
        ascending=[False, False, False, False, True], kind="mergesort",
    ).head(10).copy()
    by_kappa = eligible.sort_values(
        ["val_kappa_mean", "val_accuracy_mean", "val_auc_macro_mean", "val_f1_macro_mean", "config_id"],
        ascending=[False, False, False, False, True], kind="mergesort",
    ).head(10).copy()

    acc_ids = by_accuracy["config_id"].tolist()
    kappa_ids = by_kappa["config_id"].tolist()
    selected_ids = list(dict.fromkeys([*acc_ids, *kappa_ids]))
    rows_by_id = {}
    selected_set = set(selected_ids)
    for row in eligible.to_dict(orient="records"):
        if row["config_id"] not in selected_set:
            continue
        serialized = {
            key: value for key, value in row.items()
            if key not in {"members_list", "members", "member_indices"}
            and not (isinstance(value, float) and np.isnan(value))
        }
        serialized["members"] = row["members_list"]
        serialized["member_indices"] = [int(i) for i in ast.literal_eval(row["member_indices"])]
        rows_by_id[row["config_id"]] = serialized
    output_dir.mkdir(parents=True, exist_ok=True)
    core.write_json(output_dir / "top10_by_accuracy.json", {
        "ranking_metric": "mean repeated grouped-CV Accuracy over seeds 42-46",
        "excluded_candidates": sorted(excluded_candidates),
        "eligible_config_count": len(eligible),
        "configs": [rows_by_id[cid] for cid in acc_ids],
    })
    core.write_json(output_dir / "top10_by_kappa.json", {
        "ranking_metric": "mean repeated grouped-CV QWK over seeds 42-46",
        "excluded_candidates": sorted(excluded_candidates),
        "eligible_config_count": len(eligible),
        "configs": [rows_by_id[cid] for cid in kappa_ids],
    })
    core.write_json(output_dir / "top20_union.json", {
        "excluded_candidates": sorted(excluded_candidates),
        "accuracy_top10_ids": acc_ids,
        "kappa_top10_ids": kappa_ids,
        "deduplicated_config_ids": selected_ids,
        "n_unique_configs": len(selected_ids),
        "configs": [rows_by_id[cid] for cid in selected_ids],
    })
    by_accuracy.insert(0, "rank", np.arange(1, len(by_accuracy) + 1))
    by_kappa.insert(0, "rank", np.arange(1, len(by_kappa) + 1))
    by_accuracy.drop(columns=["members_list"], errors="ignore").to_csv(
        output_dir / "validation_top10_by_accuracy.csv", index=False,
    )
    by_kappa.drop(columns=["members_list"], errors="ignore").to_csv(
        output_dir / "validation_top10_by_kappa.csv", index=False,
    )

    manifest = {
        "campaign": "exhaustive 12-candidate ensemble ranking with selected candidate families excluded",
        "created_utc": core.now_utc(),
        "source_output_dir": str(source_dir),
        "source_validation_table": str(csv_path),
        "source_validation_table_sha256": sha256_file(csv_path),
        "source_cv_journal": str(cv_results),
        "source_cv_journal_sha256": sha256_file(cv_results),
        "candidate_exclusion_rule": f"exclude any config whose members intersect {sorted(excluded_candidates)!r}",
        "excluded_candidates": sorted(excluded_candidates),
        "all_configuration_count": len(frame),
        "eligible_configuration_count": len(eligible),
        "seeds": list(core.SEEDS),
        "cv_folds": 4,
        "cv_repeats": 5,
        "ranking_tie_breaks": {
            "accuracy": ["val_accuracy_mean desc", "val_kappa_mean desc", "val_auc_macro_mean desc", "val_f1_macro_mean desc", "config_id asc"],
            "kappa": ["val_kappa_mean desc", "val_accuracy_mean desc", "val_auc_macro_mean desc", "val_f1_macro_mean desc", "config_id asc"],
        },
        "accuracy_top10_ids": acc_ids,
        "kappa_top10_ids": kappa_ids,
        "selected_union_ids": selected_ids,
        "n_selected_unique": len(selected_ids),
        "test_metrics_used_for_selection": False,
        "status": "ranked_waiting_for_test",
        "phase": "validation_ranking_complete",
    }
    core.write_json(output_dir / "filtered_experiment_manifest.json", manifest)
    print(
        f"Filtered ranking complete: eligible={len(eligible)}; "
        f"Top-10 union={len(selected_ids)}; excluded={sorted(excluded_candidates)}; output={output_dir}",
        flush=True,
    )
    return manifest


def load_record_with_cache_provenance(
    candidate_index: int, seed: int, source_dir: Path,
) -> dict[str, Any]:
    candidate = core.CANDIDATES[candidate_index]
    record = core.load_candidate_record(candidate, seed)
    val_cache = source_dir / "candidate_predictions" / "validation" / f"{record['key']}_seed{seed}.npz"
    val_manifest = val_cache.with_suffix(".manifest.json")
    if not val_manifest.is_file():
        raise FileNotFoundError(f"Missing validation cache provenance: {val_manifest}")
    provenance = json.loads(val_manifest.read_text(encoding="utf-8"))
    if provenance.get("candidate") != record["key"] or int(provenance.get("seed", -1)) != seed:
        raise RuntimeError(f"Validation provenance mismatch for {record['key']} seed{seed}")
    record["checkpoint_sha256"] = provenance["checkpoint_sha256"]
    record["meta_sha256"] = provenance["meta_sha256"]
    record["pretrained_3dino_sha256"] = provenance.get("pretrained_3dino_sha256")
    return record


def evaluate_test(source_dir: Path, output_dir: Path, eval_batch_size: int) -> None:
    manifest_path = output_dir / "filtered_experiment_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Run --rank-only first: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    status = manifest.get("status")
    phase = manifest.get("phase")
    if status == "running" and phase not in {
        "filtered_test_candidate_inference", "filtered_selected_test_evaluation",
    }:
        raise RuntimeError(f"Unexpected running phase for filtered experiment: {phase}")
    if status not in {"ranked_waiting_for_test", "running", "complete", "test_failed"}:
        raise RuntimeError(f"Unexpected filtered experiment status: {status}")
    if manifest.get("source_output_dir") != str(source_dir):
        raise RuntimeError("Filtered experiment was ranked from a different source output directory")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for filtered Top-10 test inference")

    validation, test_frame, csv_hash = core.load_splits(core.CSV_PATH)
    if csv_hash != core.EXPECTED_CSV_SHA256:
        raise RuntimeError("Pinned CSV hash changed")
    selected = manifest["selected_union_ids"]
    union_payload = json.loads((output_dir / "top20_union.json").read_text(encoding="utf-8"))
    configs = union_payload["configs"]
    if [row["config_id"] for row in configs] != selected:
        raise RuntimeError("Filtered Top-20 union differs from its experiment manifest")
    excluded = set(manifest.get("excluded_candidates", []))
    if not excluded and manifest.get("excluded_candidate"):
        excluded = {manifest["excluded_candidate"]}
    if any(not excluded.isdisjoint(row["members"]) for row in configs):
        raise RuntimeError(f"Excluded candidates {sorted(excluded)} appear in the filtered selection")

    candidate_indices = sorted({int(i) for row in configs for i in row["member_indices"]})
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    validation_probs: dict[int, dict[int, np.ndarray]] = {seed: {} for seed in core.SEEDS}
    test_probs: dict[int, dict[int, np.ndarray]] = {seed: {} for seed in core.SEEDS}

    core.update_manifest(
        manifest_path, manifest, "running", "filtered_test_candidate_inference",
        test_seeds=list(core.SEEDS), candidate_indices=candidate_indices,
        candidate_keys=[core.CANDIDATES[i]["key"] for i in candidate_indices],
        test_inference_backend=torch.cuda.get_device_name(device),
        eval_batch_size=eval_batch_size,
    )
    for seed in core.SEEDS:
        for candidate_index in candidate_indices:
            record = load_record_with_cache_provenance(candidate_index, seed, source_dir)
            val_prediction = core.candidate_prediction(
                record, "validation", validation, source_dir, csv_hash, device, eval_batch_size,
            )
            test_prediction = core.candidate_prediction(
                record, "test", test_frame, source_dir, csv_hash, device, eval_batch_size,
            )
            validation_probs[seed][candidate_index] = val_prediction["probs"]
            test_probs[seed][candidate_index] = test_prediction["probs"]
        core.update_manifest(
            manifest_path, manifest, "running", "filtered_test_candidate_inference",
            completed_candidate_seeds=list(core.SEEDS[:core.SEEDS.index(seed) + 1]),
        )

    core.update_manifest(
        manifest_path, manifest, "running", "filtered_selected_test_evaluation",
        candidate_test_inference_complete=True,
    )
    y_validation = validation["kl_grade"].to_numpy(dtype=np.int64)
    y_test = test_frame["kl_grade"].to_numpy(dtype=np.int64)
    test_rows: list[dict[str, Any]] = []
    for selection_order, row in enumerate(configs, start=1):
        members = tuple(int(i) for i in row["member_indices"])
        method = str(row["method"])
        cid = str(row["config_id"])
        member_keys = [core.CANDIDATES[i]["key"] for i in members]
        config_dir = output_dir / "selected_test" / cid
        for seed in core.SEEDS:
            p_val = np.stack([validation_probs[seed][i] for i in members], axis=1).astype(np.float64)
            p_test = np.stack([test_probs[seed][i] for i in members], axis=1).astype(np.float64)
            recipe_meta: dict[str, Any] = {"fit_required": method not in {"single_model", *core.FIXED_METHODS}}
            recipe: Any = None
            if recipe_meta["fit_required"]:
                recipe, fit_meta = core.fit_full_recipe(method, p_val, y_validation, seed)
                recipe_meta.update(fit_meta)
            else:
                recipe_meta.update({"fit_required": False, "fit_split": "fixed recipe"})
            bundle = core.metric_bundle(y_test, core.apply_full_recipe(method, recipe, p_test))
            metrics = {metric: float(bundle[metric]) if bundle.get(metric) is not None else None for metric in core.METRIC_FIELDS}
            result_row = {
                "config_id": cid, "selection_order_union": selection_order,
                "method": method, "stage": row["stage"], "members": member_keys,
                "candidate_seed": seed, **metrics,
                "validation_cv_accuracy_mean": row["val_accuracy_mean"],
                "validation_cv_kappa_mean": row["val_kappa_mean"],
            }
            test_rows.append(result_row)
            seed_dir = config_dir / f"seed{seed}"
            core.write_json(seed_dir / "test_metrics.json", {
                **{k: v for k, v in result_row.items() if k != "selection_order_union"},
                "selection_order_union": selection_order,
                "validation_cv": {metric: row.get(f"val_{metric}_mean") for metric in core.METRIC_FIELDS},
                "fitted_recipe": recipe_meta,
                "test_labels_used_for_selection": False,
            })
            np.savez_compressed(
                seed_dir / "test_predictions.npz",
                sample_ids=core.sample_ids(test_frame),
                patient_ids=test_frame["id"].astype(str).to_numpy(),
                labels=y_test,
                predictions=bundle["predictions"],
                probs=bundle["probs"],
            )
            core.write_json(seed_dir / "weights_or_model.json", recipe_meta)
            if method not in {"single_model", *core.FIXED_METHODS} and not isinstance(recipe, np.ndarray):
                joblib.dump(recipe, seed_dir / "fitted_meta_learner.joblib")
            core.plot_confusion(
                np.asarray(bundle["confusion_matrix"], dtype=np.int64),
                f"{method} filtered test seed {seed}", seed_dir / "confusion_matrix.png",
            )
        print(f"Finished filtered config {selection_order}/{len(configs)}: {cid} ({method})", flush=True)

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(output_dir / "test_metrics_by_config_seed.csv", index=False)
    core.write_json(output_dir / "test_results_full.json", {"rows": test_rows})
    summary_rows = []
    for cid, group in test_df.groupby("config_id", sort=False):
        summary = {"config_id": cid, "method": group.iloc[0]["method"], "members": group.iloc[0]["members"]}
        for metric in core.METRIC_FIELDS:
            values = group[metric].dropna().to_numpy(dtype=np.float64)
            summary[f"test_{metric}_mean"] = float(np.mean(values)) if len(values) else None
            summary[f"test_{metric}_sd_across_seeds"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        summary_rows.append(summary)
    pd.DataFrame(summary_rows).to_csv(output_dir / "test_mean_sd_by_selected_config.csv", index=False)
    core.write_json(output_dir / "test_mean_sd_by_selected_config.json", {"rows": summary_rows})
    core.update_manifest(
        manifest_path, manifest, "complete", "complete",
        n_selected_unique=len(configs), test_evaluated_seeds=list(core.SEEDS),
        test_metrics_by_config_seed=str(output_dir / "test_metrics_by_config_seed.csv"),
        test_summary=str(output_dir / "test_mean_sd_by_selected_config.csv"),
        test_results_used_for_selection=False, completed_utc=core.now_utc(),
    )
    print(f"Filtered test evaluation complete: {output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="original exhaustive ensemble output directory")
    parser.add_argument("--cv-results", type=Path, required=True, help="merged 36,759-row CV journal")
    parser.add_argument("--output-dir", type=Path, required=True, help="separate filtered experiment directory")
    parser.add_argument(
        "--exclude-candidates", nargs="+", default=[
            "3dino_densebus_concat", "3dino_densebus_concat_davpt",
        ],
        help="candidate keys whose presence disqualifies a configuration",
    )
    parser.add_argument("--rank-only", action="store_true")
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--eval-batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.rank_only == args.evaluate_test:
        parser.error("choose exactly one of --rank-only or --evaluate-test")
    source_dir = args.source_dir.resolve()
    cv_results = args.cv_results.resolve()
    output_dir = args.output_dir.resolve()
    unknown_exclusions = set(args.exclude_candidates) - {candidate["key"] for candidate in core.CANDIDATES}
    if unknown_exclusions:
        parser.error(f"Unknown candidate keys: {sorted(unknown_exclusions)}")
    if not cv_results.is_file():
        raise FileNotFoundError(f"Missing merged CV journal: {cv_results}")
    if args.rank_only:
        rank_filtered(source_dir, cv_results, output_dir, set(args.exclude_candidates))
    else:
        if args.eval_batch_size < 1:
            parser.error("--eval-batch-size must be positive")
        manifest_path = output_dir / "filtered_experiment_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("source_cv_journal_sha256") != sha256_file(cv_results):
            raise RuntimeError("Filtered ranking was produced from a different CV journal")
        manifest_exclusions = set(manifest.get("excluded_candidates", []))
        if not manifest_exclusions and manifest.get("excluded_candidate"):
            manifest_exclusions = {manifest["excluded_candidate"]}
        if manifest_exclusions != set(args.exclude_candidates):
            raise RuntimeError(
                f"Requested exclusions {sorted(set(args.exclude_candidates))} do not match "
                f"the ranked experiment {sorted(manifest_exclusions)}"
            )
        evaluate_test(source_dir, output_dir, args.eval_batch_size)


if __name__ == "__main__":
    main()

"""Add per-seed test evaluation to grouped validation rankings."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
import run_full_pool_5seed_exhaustive as core  # noqa: E402
from evaluate_filtered_ensemble import load_record_with_cache_provenance  # noqa: E402
from rank_nonfitting_methods import CONCAT_CANDIDATES, NO_FIT_METHODS, parse_members  # noqa: E402
from render_test_result_tables import METHOD_LABELS, MODEL_LABELS  # noqa: E402

TOP_N = 10
ALL_ALLOWED_METHODS = set(core.ALL_METHODS) | {"single_model"}
METRIC_DIRECTIONS = {
    "accuracy": "higher", "kappa": "higher", "auc_macro": "higher",
    "f1_macro": "higher", "mae": "lower", "rmse": "lower",
    "off_by_one_accuracy": "higher",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def ranked_groups(source_csv: Path, experiment: str) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    all_rows = pd.read_csv(source_csv)
    if len(all_rows) != 36_759 or all_rows["config_id"].nunique() != 36_759:
        raise RuntimeError("Expected the complete 36,759-row validation table")
    all_rows["member_keys"] = all_rows["members"].map(parse_members)

    if experiment == "nonfitting":
        allowed = set(NO_FIT_METHODS)
        out_dir_name = "nonfitting_method_ranking"
        display_name = "Methods without ensemble fitting"
    elif experiment == "exclude_weighted_soft_per_class":
        allowed = ALL_ALLOWED_METHODS - {"weighted_soft_per_class"}
        out_dir_name = "exclude_weighted_soft_per_class_ranking"
        display_name = "All methods except weighted soft per class"
    else:
        raise ValueError(experiment)

    subset = all_rows.loc[all_rows["method"].isin(allowed)].copy()
    has_concat = subset["member_keys"].map(lambda keys: not CONCAT_CANDIDATES.isdisjoint(keys))
    groups = {
        "with_densebus_concat": subset.loc[has_concat].copy(),
        "without_densebus_concat": subset.loc[~has_concat].copy(),
    }
    if sum(len(frame) for frame in groups.values()) != len(subset):
        raise RuntimeError("DenseBus Concat groups do not partition the filtered results")

    for group_name, frame in groups.items():
        tie_metric = "val_kappa_mean" if group_name else "val_accuracy_mean"
        # Use the declared tie break for both ranking objectives.
        acc = frame.sort_values(
            ["val_accuracy_mean", "val_kappa_mean", "val_auc_macro_mean", "val_f1_macro_mean", "config_id"],
            ascending=[False, False, False, False, True], kind="mergesort",
        ).head(TOP_N).copy()
        qwk = frame.sort_values(
            ["val_kappa_mean", "val_accuracy_mean", "val_auc_macro_mean", "val_f1_macro_mean", "config_id"],
            ascending=[False, False, False, False, True], kind="mergesort",
        ).head(TOP_N).copy()
        acc.insert(0, "rank", np.arange(1, len(acc) + 1))
        qwk.insert(0, "rank", np.arange(1, len(qwk) + 1))
        groups[group_name] = frame
        groups[group_name].attrs["top_accuracy"] = acc
        groups[group_name].attrs["top_qwk"] = qwk
    metadata = {
        "experiment": experiment,
        "display_name": display_name,
        "output_dir_name": out_dir_name,
        "included_methods": sorted(allowed),
        "excluded_methods": sorted(ALL_ALLOWED_METHODS - allowed),
        "eligible_config_counts": {name: int(len(frame)) for name, frame in groups.items()},
        "total_eligible_config_count": int(len(subset)),
    }
    return groups, metadata


def validate_existing_nonfitting_rankings(groups: dict[str, pd.DataFrame], output_dir: Path) -> None:
    """Ensure the already published ranking has the same selected configs."""
    for group_name, frame in groups.items():
        for suffix, attr in (("accuracy", "top_accuracy"), ("qwk", "top_qwk")):
            path = output_dir / f"{group_name}_top10_{suffix}.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Existing non-fitting ranking is missing: {path}")
            existing = pd.read_csv(path)
            expected = frame.attrs[attr]
            if existing["config_id"].tolist() != expected["config_id"].tolist():
                raise RuntimeError(f"Existing non-fitting ranking differs from recomputed ranking: {path}")


def load_prediction_arrays(
    source_dir: Path,
    validation: pd.DataFrame,
    test_frame: pd.DataFrame,
    required_candidate_indices: set[int],
) -> tuple[dict[int, dict[int, np.ndarray]], dict[int, dict[int, np.ndarray]], dict[str, Any]]:
    csv_hash = core.EXPECTED_CSV_SHA256
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    val_probs: dict[int, dict[int, np.ndarray]] = {seed: {} for seed in core.SEEDS}
    test_probs: dict[int, dict[int, np.ndarray]] = {seed: {} for seed in core.SEEDS}
    inference_count = cache_hit_count = 0
    for seed in core.SEEDS:
        for index in sorted(required_candidate_indices):
            record = load_record_with_cache_provenance(index, seed, source_dir)
            val_cache = source_dir / "candidate_predictions" / "validation" / f"{record['key']}_seed{seed}.npz"
            val_manifest = val_cache.with_suffix(".manifest.json")
            test_cache = source_dir / "candidate_predictions" / "test" / f"{record['key']}_seed{seed}.npz"
            test_manifest = test_cache.with_suffix(".manifest.json")
            val_cached = val_cache.is_file() and val_manifest.is_file()
            test_cached = test_cache.is_file() and test_manifest.is_file()
            val = core.candidate_prediction(
                record, "validation", validation, source_dir, csv_hash, device, eval_bs=4,
            )
            test = core.candidate_prediction(
                record, "test", test_frame, source_dir, csv_hash, device, eval_bs=4,
            )
            val_probs[seed][index] = val["probs"]
            test_probs[seed][index] = test["probs"]
            inference_count += int(not val_cached) + int(not test_cached)
            cache_hit_count += int(val_cached) + int(test_cached)
    cache_manifest = {
        "candidate_indices": sorted(required_candidate_indices),
        "candidate_keys": [core.CANDIDATES[index]["key"] for index in sorted(required_candidate_indices)],
        "seeds": list(core.SEEDS),
        "prediction_cache_hits_expected": cache_hit_count,
        "new_candidate_model_inferences": inference_count,
        "device_for_cache_miss_inference": str(device),
    }
    return val_probs, test_probs, cache_manifest


def evaluate_selected(
    selected: list[dict[str, Any]],
    groups: dict[str, pd.DataFrame],
    val_probs: dict[int, dict[int, np.ndarray]],
    test_probs: dict[int, dict[int, np.ndarray]],
    validation: pd.DataFrame,
    test_frame: pd.DataFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    y_val = validation["kl_grade"].to_numpy(dtype=np.int64)
    y_test = test_frame["kl_grade"].to_numpy(dtype=np.int64)
    per_seed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for item in selected:
        group_name = item["group"]
        config = item["config"]
        cid = str(config["config_id"])
        raw_indices = config["member_indices"]
        if isinstance(raw_indices, str):
            raw_indices = ast.literal_eval(raw_indices)
        members = tuple(int(index) for index in raw_indices)
        method = str(config["method"])
        member_keys = parse_members(config["members"])
        acc_rank = item.get("val_accuracy_rank")
        qwk_rank = item.get("val_qwk_rank")
        seed_results = []
        for seed in core.SEEDS:
            p_val = np.stack([val_probs[seed][index] for index in members], axis=1).astype(np.float64)
            p_test = np.stack([test_probs[seed][index] for index in members], axis=1).astype(np.float64)
            recipe_meta: dict[str, Any] = {
                "fit_required": method not in {"single_model", *core.FIXED_METHODS},
            }
            recipe: Any = None
            if recipe_meta["fit_required"]:
                recipe, fit_meta = core.fit_full_recipe(method, p_val, y_val, seed)
                recipe_meta.update(fit_meta)
            else:
                recipe_meta["fit_split"] = "fixed recipe"
            bundle = core.metric_bundle(y_test, core.apply_full_recipe(method, recipe, p_test))
            metrics = {
                metric: float(bundle[metric]) if bundle.get(metric) is not None else None
                for metric in core.METRIC_FIELDS
            }
            row = {
                "experiment": item["experiment"],
                "ranking_group": group_name,
                "config_id": cid,
                "val_accuracy_rank": acc_rank,
                "val_qwk_rank": qwk_rank,
                "method": method,
                "members": member_keys,
                "candidate_seed": seed,
                **metrics,
                "validation_cv_accuracy_mean": float(config["val_accuracy_mean"]),
                "validation_cv_kappa_mean": float(config["val_kappa_mean"]),
                "meta_fit_required": recipe_meta["fit_required"],
                "fitted_recipe_metadata": json.dumps(recipe_meta, ensure_ascii=False, sort_keys=True),
            }
            seed_results.append(row)
            per_seed_rows.append(row)

        summary: dict[str, Any] = {
            "experiment": item["experiment"],
            "ranking_group": group_name,
            "config_id": cid,
            "val_accuracy_rank": acc_rank,
            "val_qwk_rank": qwk_rank,
            "method": method,
            "members": member_keys,
            "validation_cv_accuracy_mean": float(config["val_accuracy_mean"]),
            "validation_cv_kappa_mean": float(config["val_kappa_mean"]),
            "meta_fit_required": method not in {"single_model", *core.FIXED_METHODS},
        }
        for metric in core.METRIC_FIELDS:
            values = np.asarray([result[metric] for result in seed_results], dtype=np.float64)
            summary[f"test_{metric}_mean"] = float(np.nanmean(values))
            summary[f"test_{metric}_sd_across_seeds"] = float(np.nanstd(values, ddof=1))
        summary_rows.append(summary)

    return per_seed_rows, summary_rows


def fmt(mean: float, sd: float) -> str:
    return f"{mean:.4f} ± {sd:.4f}"


def group_markdown(
    title: str,
    group_name: str,
    group_frame: pd.DataFrame,
    top_accuracy: pd.DataFrame,
    top_qwk: pd.DataFrame,
    summary_rows: list[dict[str, Any]],
) -> list[str]:
    by_id = {row["config_id"]: row for row in summary_rows}
    lines = [
        f"## {title}",
        "",
        f"Eligible validation configurations: **{len(group_frame):,}**. Each Top 10 is ranked on validation CV; the test table reports the deduplicated union.",
        "",
        "| Val Acc rank | Val QWK rank | Config ID | Method | Candidate combination | Val Acc | Val QWK | Test Acc | Test QWK | Test macro AUC | Test macro F1 | Test MAE | Test RMSE | Test within-one Acc |",
        "|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    acc_ranks = {row["config_id"]: int(row["rank"]) for _, row in top_accuracy.iterrows()}
    qwk_ranks = {row["config_id"]: int(row["rank"]) for _, row in top_qwk.iterrows()}
    union_ids = list(dict.fromkeys([*top_accuracy["config_id"].tolist(), *top_qwk["config_id"].tolist()]))
    config_rows = {str(row["config_id"]): row for row in group_frame.to_dict(orient="records")}
    lower_is_better = {"mae", "rmse"}
    best_test = {}
    for metric in core.METRIC_FIELDS:
        values = [float(row[f"test_{metric}_mean"]) for row in summary_rows]
        best_test[metric] = min(values) if metric in lower_is_better else max(values)
    for cid in union_ids:
        config = config_rows[cid]
        test = by_id[cid]
        members = parse_members(config["members"])
        combo = " + ".join(MODEL_LABELS.get(key, key) for key in members)
        method = METHOD_LABELS.get(config["method"], config["method"])
        cell_values = [
            str(acc_ranks.get(cid, "—")), str(qwk_ranks.get(cid, "—")), cid, method, combo,
            fmt(float(config["val_accuracy_mean"]), float(config["val_accuracy_sd_across_seeds"])),
            fmt(float(config["val_kappa_mean"]), float(config["val_kappa_sd_across_seeds"])),
        ]
        for metric in core.METRIC_FIELDS:
            metric_value = float(test[f"test_{metric}_mean"])
            formatted = fmt(metric_value, float(test[f"test_{metric}_sd_across_seeds"]))
            if math.isclose(metric_value, best_test[metric], rel_tol=0.0, abs_tol=1e-12):
                formatted = f"**{formatted}**"
            cell_values.append(formatted)
        lines.append("| " + " | ".join(cell_values) + " |")
    lines.extend([
        "",
        "Values are mean ± sample SD across seeds 42–46. Validation CV selected the configurations; test metrics were not used for ranking.",
        "",
    ])
    return lines


def write_experiment(
    output_dir: Path,
    source_dir: Path,
    source_csv: Path,
    groups: dict[str, pd.DataFrame],
    metadata: dict[str, Any],
    val_probs: dict[int, dict[int, np.ndarray]],
    test_probs: dict[int, dict[int, np.ndarray]],
    validation: pd.DataFrame,
    test_frame: pd.DataFrame,
    cache_info: dict[str, Any],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    selected: list[dict[str, Any]] = []
    group_rank_tables: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for group_name, frame in groups.items():
        acc = frame.attrs["top_accuracy"]
        qwk = frame.attrs["top_qwk"]
        group_rank_tables[group_name] = (acc, qwk)
        if metadata["experiment"] != "nonfitting":
            acc.to_csv(output_dir / f"{group_name}_top10_accuracy.csv", index=False)
            qwk.to_csv(output_dir / f"{group_name}_top10_qwk.csv", index=False)
        by_id: dict[str, dict[str, Any]] = {}
        for _, row in frame.iterrows():
            by_id[str(row["config_id"])] = row.to_dict()
        acc_rank = {str(row["config_id"]): int(row["rank"]) for _, row in acc.iterrows()}
        qwk_rank = {str(row["config_id"]): int(row["rank"]) for _, row in qwk.iterrows()}
        selected_ids = list(dict.fromkeys([*acc["config_id"].astype(str).tolist(), *qwk["config_id"].astype(str).tolist()]))
        union_rows = []
        for cid in selected_ids:
            config = by_id[cid]
            union_rows.append({
                key: (value if not isinstance(value, np.generic) else value.item())
                for key, value in config.items()
                if key != "member_keys"
            })
            selected.append({
                "experiment": metadata["experiment"],
                "group": group_name,
                "config": config,
                "val_accuracy_rank": acc_rank.get(cid),
                "val_qwk_rank": qwk_rank.get(cid),
            })
        json_write(output_dir / f"{group_name}_top20_union.json", {
            "ranking_group": group_name,
            "accuracy_top10_ids": acc["config_id"].astype(str).tolist(),
            "qwk_top10_ids": qwk["config_id"].astype(str).tolist(),
            "deduplicated_config_ids": selected_ids,
            "n_unique_configs": len(selected_ids),
            "configs": union_rows,
        })

    per_seed, summaries = evaluate_selected(
        selected, groups, val_probs, test_probs, validation, test_frame,
    )
    summary_by_group = {
        group_name: [row for row in summaries if row["ranking_group"] == group_name]
        for group_name in groups
    }
    recipe_note = (
        "These hard/soft voting and single-model rows require no fitted ensemble recipe. Candidate checkpoints are not retrained."
        if metadata["experiment"] == "nonfitting"
        else "For meta-learning methods, the ensemble recipe is fit on the full validation predictions separately for each candidate seed, matching the main ensemble protocol. Candidate checkpoints are not retrained."
    )
    markdown = [
        f"# {metadata['display_name']}: validation ranking and test results",
        "",
        "Test results are reported for the deduplicated union of the validation Top 10 by Accuracy and Top 10 by QWK within each group.",
        "",
        f"Included methods: {', '.join(METHOD_LABELS.get(method, method) for method in metadata['included_methods'])}.",
        "",
        "The groups split on the candidate family `{3dino_densebus_concat, 3dino_densebus_concat_davpt}`: the first group contains at least one; the second contains neither.",
        "",
        recipe_note,
        "",
    ]
    group_titles = {
        "with_densebus_concat": "With either DenseBus Concat candidate",
        "without_densebus_concat": "Without both DenseBus Concat candidates",
    }
    for group_name, frame in groups.items():
        acc, qwk = group_rank_tables[group_name]
        markdown.extend(group_markdown(
            group_titles[group_name], group_name, frame, acc, qwk,
            summary_by_group[group_name],
        ))
        (output_dir / group_name).mkdir(parents=True, exist_ok=True)
        group_per_seed = [row for row in per_seed if row["ranking_group"] == group_name]
        pd.DataFrame(group_per_seed).to_csv(output_dir / group_name / "test_metrics_by_config_seed.csv", index=False)
        pd.DataFrame(summary_by_group[group_name]).to_csv(
            output_dir / group_name / "test_mean_sd_by_selected_config.csv", index=False,
        )

    md_name = "NONTRAINED_ENSEMBLE_RANKING.md" if metadata["experiment"] == "nonfitting" else "ENSEMBLE_RESULTS.md"
    (output_dir / md_name).write_text("\n".join(markdown) + "\n", encoding="utf-8")
    all_per_seed_path = output_dir / "test_metrics_by_config_seed.csv"
    all_summary_path = output_dir / "test_mean_sd_by_selected_config.csv"
    pd.DataFrame(per_seed).to_csv(all_per_seed_path, index=False)
    pd.DataFrame(summaries).to_csv(all_summary_path, index=False)
    manifest = {
        **metadata,
        "source_validation_table": str(source_csv),
        "source_validation_table_sha256": file_sha256(source_csv),
        "source_run_dir": str(source_dir),
        "seeds": list(core.SEEDS),
        "cv_folds": 4,
        "cv_repeats": 5,
        "ranking_tie_breaks": {
            "accuracy": ["val_accuracy_mean desc", "val_kappa_mean desc", "val_auc_macro_mean desc", "val_f1_macro_mean desc", "config_id asc"],
            "qwk": ["val_kappa_mean desc", "val_accuracy_mean desc", "val_auc_macro_mean desc", "val_f1_macro_mean desc", "config_id asc"],
        },
        "test_candidate_inference": "reuse validated candidate x seed probability caches; infer only any missing cache",
        "candidate_probability_cache_audit": cache_info,
        "test_evaluation_run": True,
        "test_evaluated_seeds": list(core.SEEDS),
        "test_metrics_used_for_selection": False,
        "new_candidate_checkpoint_training": False,
        "test_per_seed_csv": str(all_per_seed_path),
        "test_mean_sd_csv": str(all_summary_path),
        "group_test_summary_paths": {
            group_name: {
                "per_seed": str(output_dir / group_name / "test_metrics_by_config_seed.csv"),
                "mean_sd": str(output_dir / group_name / "test_mean_sd_by_selected_config.csv"),
                "top20_union": str(output_dir / f"{group_name}_top20_union.json"),
            }
            for group_name in groups
        },
        "status": "complete",
    }
    json_write(output_dir / "experiment_manifest.json", manifest)
    if metadata["experiment"] == "nonfitting":
        ranking_manifest_path = output_dir / "ranking_manifest.json"
        ranking_manifest = json.loads(ranking_manifest_path.read_text(encoding="utf-8"))
        ranking_manifest.update({
            "test_evaluation_run": True,
            "test_evaluated_seeds": list(core.SEEDS),
            "test_candidate_model_inferences": cache_info["new_candidate_model_inferences"],
            "test_metrics_by_config_seed": str(all_per_seed_path),
            "test_mean_sd_by_selected_config": str(all_summary_path),
            "test_metrics_used_for_ranking": False,
        })
        json_write(ranking_manifest_path, ranking_manifest)
    return manifest


def render_existing_markdown(source_dir: Path, experiment: str, output_dir: Path) -> None:
    source_csv = source_dir / "validation_cv_all_configurations.csv"
    groups, metadata = ranked_groups(source_csv, experiment)
    md_name = "NONTRAINED_ENSEMBLE_RANKING.md" if experiment == "nonfitting" else "ENSEMBLE_RESULTS.md"
    recipe_note = (
        "These hard/soft voting and single-model rows require no fitted ensemble recipe. Candidate checkpoints are not retrained."
        if experiment == "nonfitting"
        else "For meta-learning methods, the ensemble recipe is fit on the full validation predictions separately for each candidate seed, matching the main ensemble protocol. Candidate checkpoints are not retrained."
    )
    markdown = [
        f"# {metadata['display_name']}: validation ranking and test results",
        "",
        "Test results are reported for the deduplicated union of the validation Top 10 by Accuracy and Top 10 by QWK within each group.",
        "",
        f"Included methods: {', '.join(METHOD_LABELS.get(method, method) for method in metadata['included_methods'])}.",
        "",
        "The groups split on the candidate family `{3dino_densebus_concat, 3dino_densebus_concat_davpt}`: the first group contains at least one; the second contains neither.",
        "",
        recipe_note,
        "",
        "Bold marks the best test mean within each group: higher is better except for MAE and RMSE, where lower is better.",
        "",
    ]
    titles = {
        "with_densebus_concat": "With either DenseBus Concat candidate",
        "without_densebus_concat": "Without both DenseBus Concat candidates",
    }
    for group_name, frame in groups.items():
        summary_path = output_dir / group_name / "test_mean_sd_by_selected_config.csv"
        summary_rows = pd.read_csv(summary_path).to_dict(orient="records")
        markdown.extend(group_markdown(
            titles[group_name], group_name, frame,
            frame.attrs["top_accuracy"], frame.attrs["top_qwk"], summary_rows,
        ))
    (output_dir / md_name).write_text("\n".join(markdown) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--new-output-dir", type=Path, default=None)
    parser.add_argument("--render-existing-only", action="store_true")
    args = parser.parse_args()

    source_dir = args.run_dir.resolve()
    source_csv = source_dir / "validation_cv_all_configurations.csv"
    if not source_csv.is_file():
        raise FileNotFoundError(source_csv)
    if args.render_existing_only:
        render_existing_markdown(source_dir, "nonfitting", source_dir / "nonfitting_method_ranking")
        render_existing_markdown(
            source_dir, "exclude_weighted_soft_per_class",
            args.new_output_dir.resolve() if args.new_output_dir else source_dir / "exclude_weighted_soft_per_class_ranking",
        )
        print("Refreshed both grouped result Markdown tables")
        return
    existing_run = json.loads((source_dir / "run_manifest.json").read_text(encoding="utf-8"))
    if existing_run.get("status") != "complete":
        raise RuntimeError(f"Main ensemble run is not complete: {existing_run.get('status')}")

    nonfit_dir = source_dir / "nonfitting_method_ranking"
    new_dir = args.new_output_dir.resolve() if args.new_output_dir else source_dir / "exclude_weighted_soft_per_class_ranking"
    if new_dir.exists() and any(new_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite the new experiment directory: {new_dir}")
    if not nonfit_dir.is_dir():
        raise FileNotFoundError(f"Existing non-fitting rankings are missing: {nonfit_dir}")

    nonfit_groups, nonfit_meta = ranked_groups(source_csv, "nonfitting")
    validate_existing_nonfitting_rankings(nonfit_groups, nonfit_dir)
    broad_groups, broad_meta = ranked_groups(source_csv, "exclude_weighted_soft_per_class")

    selected_indices: set[int] = set()
    for groups in (nonfit_groups, broad_groups):
        for frame in groups.values():
            for table_name in ("top_accuracy", "top_qwk"):
                for members in frame.attrs[table_name]["member_keys"]:
                    selected_indices.update(core.CANDIDATES.index(
                        next(candidate for candidate in core.CANDIDATES if candidate["key"] == key)
                    ) for key in members)

    validation, test_frame, csv_hash = core.load_splits(core.CSV_PATH)
    if csv_hash != core.EXPECTED_CSV_SHA256:
        raise RuntimeError("Pinned dataset CSV hash mismatch")
    val_probs, test_probs, cache_info = load_prediction_arrays(
        source_dir, validation, test_frame, selected_indices,
    )

    nonfit_manifest = write_experiment(
        nonfit_dir, source_dir, source_csv, nonfit_groups, nonfit_meta,
        val_probs, test_probs, validation, test_frame, cache_info,
    )
    broad_manifest = write_experiment(
        new_dir, source_dir, source_csv, broad_groups, broad_meta,
        val_probs, test_probs, validation, test_frame, cache_info,
    )
    shared = {
        "candidate_probability_cache_audit": cache_info,
        "nonfitting_experiment": str(nonfit_dir / "experiment_manifest.json"),
        "exclude_weighted_soft_per_class_experiment": str(new_dir / "experiment_manifest.json"),
        "status": "complete",
    }
    json_write(source_dir / "additional_grouped_test_evaluation_manifest.json", shared)
    print(
        f"Completed both grouped ranking/test experiments. "
        f"Nonfitting configs={nonfit_manifest['total_eligible_config_count']}; "
        f"excluding weighted_soft_per_class configs={broad_manifest['total_eligible_config_count']}; "
        f"candidate_indices={sorted(selected_indices)}",
        flush=True,
    )


if __name__ == "__main__":
    main()

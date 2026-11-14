"""Select validation Top-360 ensembles per pool, evaluate on test, rank Top 10.

All candidate model probabilities come from the validated prediction cache.
No checkpoint is loaded and no model inference is performed. Meta-ensemble
recipes are fit on the full validation predictions separately for each seed,
as in the existing ensemble evaluation protocol.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import sys
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from generate_confusion_matrix_gallery import (  # noqa: E402
    apply_recipe,
    load_npz,
    make_figure,
    make_recipe,
)

REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "code" / "baselines"))
from common.metrics import compute_comprehensive_metrics  # noqa: E402

SEEDS = (42, 43, 44, 45, 46)
TOP_N = 360
EXCLUDED_CANDIDATES = {"3dino_densebus_weighted_sum", "3dino_densebus_concat"}
CONCAT_DAVPT_CANDIDATE = "3dino_densebus_concat_davpt"
POOL_GROUPS = {
    "concat_davpt_allowed_optional": "Concat+DA-VPT allowed (optional)",
    "without_concat_davpt": "Without Concat+DA-VPT",
}
OUTPUT_DIR_NAME = "top360_refined_no_ours_test_evaluation_20261113"
NONFITTING_METHODS = {"single_model", "hard_vote", "soft_mean", "soft_median"}
METRIC_FIELDS = (
    "accuracy", "kappa", "auc_macro", "f1_macro", "mae", "rmse", "off_by_one_accuracy",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_list(value: Any) -> list[Any]:
    return list(ast.literal_eval(value)) if isinstance(value, str) else list(value)


def json_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def csv_write(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def ranked(frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    if metric == "accuracy":
        columns = ["val_accuracy_mean", "val_kappa_mean", "val_auc_macro_mean", "val_f1_macro_mean", "config_id"]
    elif metric == "kappa":
        columns = ["val_kappa_mean", "val_accuracy_mean", "val_auc_macro_mean", "val_f1_macro_mean", "config_id"]
    else:
        raise ValueError(metric)
    ascending = [False] * (len(columns) - 1) + [True]
    return frame.sort_values(columns, ascending=ascending, kind="mergesort").reset_index(drop=True)


def build_pools(frame: pd.DataFrame, ours_candidate_keys: set[str]) -> tuple[dict[str, dict[str, Any]], dict[str, pd.DataFrame]]:
    member_sets = frame["members"].map(lambda value: set(parse_list(value)))
    uses_excluded_candidate = member_sets.map(lambda members: not EXCLUDED_CANDIDATES.isdisjoint(members))
    has_concat_davpt = member_sets.map(lambda members: CONCAT_DAVPT_CANDIDATE in members)
    has_ours_candidate = member_sets.map(lambda members: not ours_candidate_keys.isdisjoint(members))
    eligible_candidate_mask = ~uses_excluded_candidate
    groups = {
        # This pool allows the candidate but does not require it.
        "concat_davpt_allowed_optional": pd.Series(True, index=frame.index),
        "without_concat_davpt": ~has_concat_davpt,
    }
    specs: list[tuple[str, str, pd.Series, str]] = []
    experiment_filters = [
        ("all_methods", "All ensemble methods", pd.Series(True, index=frame.index)),
        ("nonfitting_methods", "Methods without ensemble fitting", frame["method"].isin(NONFITTING_METHODS)),
        ("exclude_weighted_soft_per_class", "All methods except weighted soft per class", frame["method"] != "weighted_soft_per_class"),
    ]
    for experiment_id, label, mask in experiment_filters:
        for group_name, group_mask in groups.items():
            specs.append((f"{experiment_id}_{group_name}", f"{label} - {POOL_GROUPS[group_name]}", mask & eligible_candidate_mask & group_mask, experiment_id))

    stage_specs = [
        ("fullft_only", "Full-FT-only", "Full-FT-only", False),
        ("peft_ours_only", "PEFT/Ours-only", "PEFT/Ours-only", False),
        ("hybrid_only", "Hybrid-only", "Hybrid", False),
        ("peft_without_ours", "PEFT-only (without Ours)", "PEFT/Ours-only", True),
        ("hybrid_without_ours", "Hybrid-only (without Ours)", "Hybrid", True),
    ]
    for pool_id, label, stage, without_ours in stage_specs:
        stage_mask = frame["stage"] == stage
        if without_ours:
            stage_mask &= ~has_ours_candidate
        for group_name, group_mask in groups.items():
            specs.append((f"{pool_id}_{group_name}", f"{label} - {POOL_GROUPS[group_name]}", stage_mask & eligible_candidate_mask & group_mask, "family_composition"))

    restricted_stage_experiments = [
        ("nonfitting_methods", "Methods without ensemble fitting", frame["method"].isin(NONFITTING_METHODS)),
        ("exclude_weighted_soft_per_class", "All methods except weighted soft per class", frame["method"] != "weighted_soft_per_class"),
    ]
    for experiment_id, experiment_label, experiment_mask in restricted_stage_experiments:
        for stage_id, stage_label, stage, without_ours in stage_specs:
            stage_mask = frame["stage"] == stage
            if without_ours:
                stage_mask &= ~has_ours_candidate
            for group_name, group_mask in groups.items():
                pool_id = f"{experiment_id}_{stage_id}_{group_name}"
                label = f"{experiment_label} - {stage_label} - {POOL_GROUPS[group_name]}"
                mask = experiment_mask & stage_mask & eligible_candidate_mask & group_mask
                specs.append((pool_id, label, mask, experiment_id))

    pools: dict[str, dict[str, Any]] = {}
    selections: dict[str, pd.DataFrame] = {}
    for pool_id, label, mask, experiment_id in specs:
        eligible = frame.loc[mask].copy()
        acc_order = ranked(eligible, "accuracy")
        qwk_order = ranked(eligible, "kappa")
        acc_rank_by_id = {cid: rank for rank, cid in enumerate(acc_order["config_id"], 1)}
        qwk_rank_by_id = {cid: rank for rank, cid in enumerate(qwk_order["config_id"], 1)}
        chosen = acc_order.head(TOP_N).copy()
        chosen.insert(0, "val_accuracy_rank", [acc_rank_by_id[cid] for cid in chosen["config_id"]])
        chosen.insert(1, "val_kappa_rank", [qwk_rank_by_id[cid] for cid in chosen["config_id"]])
        chosen["pool_id"] = pool_id
        chosen["pool_label"] = label
        selections[pool_id] = chosen
        pools[pool_id] = {
            "pool_id": pool_id,
            "label": label,
            "experiment_id": experiment_id,
            "eligible_count": int(len(eligible)),
            "selected_count": int(len(chosen)),
            "top360_config_ids": chosen["config_id"].astype(str).tolist(),
        }
    return pools, selections


def load_candidate_cache(root: Path, candidate_keys: list[str]) -> tuple[dict[int, dict[int, np.ndarray]], dict[int, dict[int, np.ndarray]], np.ndarray, np.ndarray]:
    val_probs: dict[int, dict[int, np.ndarray]] = {seed: {} for seed in SEEDS}
    test_probs: dict[int, dict[int, np.ndarray]] = {seed: {} for seed in SEEDS}
    y_val_ref: np.ndarray | None = None
    y_test_ref: np.ndarray | None = None
    val_ids_ref: np.ndarray | None = None
    test_ids_ref: np.ndarray | None = None
    for seed in SEEDS:
        for index, candidate in enumerate(candidate_keys):
            splits: dict[str, dict[str, np.ndarray]] = {}
            for split in ("validation", "test"):
                cache_path = root / "candidate_predictions" / split / f"{candidate}_seed{seed}.npz"
                manifest_path = cache_path.with_suffix(".manifest.json")
                if not cache_path.is_file() or not manifest_path.is_file():
                    raise FileNotFoundError(f"Missing validated candidate prediction cache: {cache_path}")
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest.get("candidate") != candidate or int(manifest.get("seed", -1)) != seed or manifest.get("split") != split:
                    raise RuntimeError(f"Prediction cache provenance mismatch: {manifest_path}")
                arr = load_npz(cache_path)
                if split == "validation":
                    if y_val_ref is None:
                        y_val_ref = arr["labels"].astype(np.int64)
                        val_ids_ref = arr["sample_ids"].copy()
                    elif not np.array_equal(arr["labels"], y_val_ref) or not np.array_equal(arr["sample_ids"], val_ids_ref):
                        raise RuntimeError(f"Validation cache sample order differs: {cache_path}")
                else:
                    if y_test_ref is None:
                        y_test_ref = arr["labels"].astype(np.int64)
                        test_ids_ref = arr["sample_ids"].copy()
                    elif not np.array_equal(arr["labels"], y_test_ref) or not np.array_equal(arr["sample_ids"], test_ids_ref):
                        raise RuntimeError(f"Test cache sample order differs: {cache_path}")
                splits[split] = arr
            val_probs[seed][index] = splits["validation"]["probs"].astype(np.float64)
            test_probs[seed][index] = splits["test"]["probs"].astype(np.float64)
    assert y_val_ref is not None and y_test_ref is not None
    return val_probs, test_probs, y_val_ref, y_test_ref


def existing_predictions(root: Path, config_id: str, seed: int) -> dict[str, np.ndarray] | None:
    candidates = (
        root / "selected_test" / config_id / f"seed{seed}" / "test_predictions.npz",
        root / "no_densebus_concat_candidates" / "selected_test" / config_id / f"seed{seed}" / "test_predictions.npz",
    )
    for path in candidates:
        if path.is_file():
            arrays = load_npz(path)
            if {"labels", "predictions", "probs"}.issubset(arrays):
                return arrays
    return None


def load_reusable_test_run(
    previous_out: Path,
    validation_sha256: str,
    current_configs: dict[str, dict[str, Any]],
) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[str, int], np.ndarray] | None:
    """Load exact per-seed results from a completed earlier Top-360 evaluation."""
    manifest_path = previous_out / "manifest.json"
    audit_path = previous_out / "result_audit.json"
    index_path = previous_out / "prediction_row_index.json"
    metrics_path = previous_out / "test_metrics_by_config_seed.csv"
    predictions_path = previous_out / "test_predictions_uint8.npy"
    required = (manifest_path, audit_path, index_path, metrics_path, predictions_path)
    if not all(path.is_file() for path in required):
        return None

    previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    previous_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if previous_manifest.get("status") != "complete" or previous_audit.get("status") != "passed":
        return None
    if previous_manifest.get("validation_csv_sha256") != validation_sha256:
        raise RuntimeError("Previous Top-360 evaluation uses a different validation ranking file")

    previous_index = json.loads(index_path.read_text(encoding="utf-8"))
    previous_ids = [str(cid) for cid in previous_index["config_ids"]]
    previous_row_index = {cid: i for i, cid in enumerate(previous_ids)}
    previous_predictions = np.load(predictions_path, mmap_mode="r")
    if previous_predictions.ndim != 2 or previous_predictions.shape[0] != len(previous_ids) * len(SEEDS):
        raise RuntimeError("Previous test-prediction checkpoint has an invalid shape")
    if np.any(previous_predictions == 255):
        raise RuntimeError("Previous test-prediction checkpoint contains unfinished rows")

    metrics_frame = pd.read_csv(metrics_path)
    metric_rows: dict[tuple[str, int], dict[str, Any]] = {}
    for row in metrics_frame.to_dict(orient="records"):
        cid = str(row["config_id"])
        seed = int(row["candidate_seed"])
        if cid not in current_configs:
            continue
        current = current_configs[cid]
        if str(row["method"]) != str(current["method"]):
            raise RuntimeError(f"Method mismatch while reusing previous test result for {cid}")
        if parse_list(row["members"]) != parse_list(current["members"]):
            raise RuntimeError(f"Candidate mismatch while reusing previous test result for {cid}")
        metric_rows[(cid, seed)] = row
    return metric_rows, previous_row_index, previous_predictions


def evaluate_one(
    root: Path,
    config: dict[str, Any],
    seed: int,
    val_probs_by_seed: dict[int, dict[int, np.ndarray]],
    test_probs_by_seed: dict[int, dict[int, np.ndarray]],
    y_val: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    config_id = str(config["config_id"])
    cached = existing_predictions(root, config_id, seed)
    if cached is not None:
        labels = cached["labels"].astype(np.int64)
        pred = cached["predictions"].astype(np.int64)
        probs = cached["probs"].astype(np.float64)
        source = "previous_saved_ensemble_prediction"
    else:
        members = [int(index) for index in parse_list(config["member_indices"])]
        p_val = np.stack([val_probs_by_seed[seed][index] for index in members], axis=1)
        p_test = np.stack([test_probs_by_seed[seed][index] for index in members], axis=1)
        method = str(config["method"])
        recipe = make_recipe(method, p_val, y_val)
        probs = apply_recipe(method, recipe, p_test)
        probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, None)
        probs /= probs.sum(axis=1, keepdims=True)
        pred = probs.argmax(axis=1).astype(np.int64)
        labels = y_test
        source = "candidate_prediction_cache"
    if not np.array_equal(labels, y_test):
        raise RuntimeError(f"Test labels/order do not match cache for {config_id} seed {seed}")
    computed = compute_comprehensive_metrics(pred, labels, probs, test_loss=0.0)
    return {
        "config_id": config_id,
        "candidate_seed": seed,
        "method": str(config["method"]),
        "prediction_source": source,
        "predictions": pred.astype(np.uint8),
        **{field: (float(computed[field]) if computed.get(field) is not None else None) for field in METRIC_FIELDS},
    }


def fmt_pair(mean: Any, sd: Any) -> str:
    if mean is None or sd is None or not np.isfinite(mean) or not np.isfinite(sd):
        return "—"
    return f"{mean:.4f} ± {sd:.4f}"


def fmt_ranked_pair(mean: Any, sd: Any, best: float) -> str:
    text = fmt_pair(mean, sd)
    if mean is not None and np.isfinite(mean) and np.isclose(float(mean), float(best), rtol=0.0, atol=1e-12):
        return f"**{text}**"
    return text


def aggregate_metrics(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for config_id, group in per_seed.groupby("config_id", sort=False):
        row: dict[str, Any] = {"config_id": config_id}
        for metric in METRIC_FIELDS:
            values = group[metric].dropna().astype(float).to_numpy()
            row[f"test_{metric}_mean"] = float(values.mean()) if len(values) else None
            row[f"test_{metric}_sd_across_seeds"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def result_tables(out: Path, pools: dict[str, dict[str, Any]], selections: dict[str, pd.DataFrame], cv_frame: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    per_seed = pd.read_csv(out / "test_metrics_by_config_seed.csv")
    means = aggregate_metrics(per_seed)
    results: dict[str, pd.DataFrame] = {}
    rankings: dict[str, pd.DataFrame] = {}
    for pool_id, chosen in selections.items():
        base = chosen.merge(means, on="config_id", how="left", validate="one_to_one")
        if base[["test_accuracy_mean", "test_kappa_mean"]].isna().any().any():
            raise RuntimeError(f"Missing completed test metrics for selected pool {pool_id}")
        base = base.sort_values("config_id", kind="mergesort").reset_index(drop=True)
        # Retain CV details and both validation ranks in every Top-360 row.
        acc = base.sort_values(
            ["test_accuracy_mean", "test_kappa_mean", "val_accuracy_mean", "config_id"],
            ascending=[False, False, False, True], kind="mergesort",
        ).head(10).copy()
        qwk = base.sort_values(
            ["test_kappa_mean", "test_accuracy_mean", "val_kappa_mean", "config_id"],
            ascending=[False, False, False, True], kind="mergesort",
        ).head(10).copy()
        acc.insert(0, "test_accuracy_rank", np.arange(1, len(acc) + 1))
        qwk.insert(0, "test_kappa_rank", np.arange(1, len(qwk) + 1))
        results[pool_id] = base
        rankings[pool_id] = pd.concat([acc, qwk], ignore_index=True).drop_duplicates("config_id", keep="first")
        acc.to_csv(out / "rankings" / f"{pool_id}_top10_test_accuracy.csv", index=False, encoding="utf-8-sig")
        qwk.to_csv(out / "rankings" / f"{pool_id}_top10_test_qwk.csv", index=False, encoding="utf-8-sig")
        results[pool_id].to_csv(out / "rankings" / f"{pool_id}_top360_test_metrics.csv", index=False, encoding="utf-8-sig")
    means.to_csv(out / "test_mean_sd_by_config.csv", index=False, encoding="utf-8-sig")
    return results, rankings


def render_table(pool_id: str, selection_meta: dict[str, Any], rankings_dir: Path, image_link_prefix: str) -> list[str]:
    acc = pd.read_csv(rankings_dir / f"{pool_id}_top10_test_accuracy.csv")
    qwk = pd.read_csv(rankings_dir / f"{pool_id}_top10_test_qwk.csv")
    union = pd.concat([acc.assign(_rank_kind="Acc"), qwk.assign(_rank_kind="QWK")], ignore_index=True).drop_duplicates("config_id")
    acc_ranks = {str(row.config_id): int(row.test_accuracy_rank) for row in acc.itertuples(index=False)}
    qwk_ranks = {str(row.config_id): int(row.test_kappa_rank) for row in qwk.itertuples(index=False)}
    best_values: dict[str, float] = {
        "val_accuracy_mean": float(union["val_accuracy_mean"].max()),
        "val_kappa_mean": float(union["val_kappa_mean"].max()),
    }
    for metric in METRIC_FIELDS:
        values = union[f"test_{metric}_mean"].dropna().astype(float)
        if len(values):
            best_values[f"test_{metric}_mean"] = float(values.min() if metric in {"mae", "rmse"} else values.max())
    lines = [
        f"**Pool size:** {selection_meta['eligible_count']:,} eligible; **Top-360 selected:** {selection_meta['selected_count']:,}. Rank is by mean repeated grouped-CV Validation Accuracy within this pool. Top-10 test rankings use the five-seed mean, independently by Accuracy and QWK.\n\n",
        "| Test Acc rank | Test QWK rank | Val Acc rank | Val QWK rank | Config ID | Method | Candidate combination | Val Acc | Val QWK | Test Acc | Test QWK | Test macro AUC | Test macro F1 | Test MAE | Test RMSE | Test within-one Acc |\n",
        "|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for row in union.itertuples(index=False):
        cid = str(row.config_id)
        link = f"[{cid}]({image_link_prefix}/by_config/{cid}.png)"
        method = str(row.method)
        members = " + ".join(parse_list(row.members)) if isinstance(row.members, str) else " + ".join(row.members)
        val_acc = fmt_ranked_pair(float(row.val_accuracy_mean), float(row.val_accuracy_sd_across_seeds), best_values["val_accuracy_mean"])
        val_qwk = fmt_ranked_pair(float(row.val_kappa_mean), float(row.val_kappa_sd_across_seeds), best_values["val_kappa_mean"])
        test_cells = [
            fmt_ranked_pair(
                getattr(row, f"test_{metric}_mean"),
                getattr(row, f"test_{metric}_sd_across_seeds"),
                best_values.get(f"test_{metric}_mean", float("nan")),
            )
            for metric in METRIC_FIELDS
        ]
        lines.append(
            f"| {acc_ranks.get(cid, '—')} | {qwk_ranks.get(cid, '—')} | {int(row.val_accuracy_rank)} | {int(row.val_kappa_rank)} | {link} | {method} | {members} | {val_acc} | {val_qwk} | "
            + " | ".join(test_cells)
            + " |\n"
        )
    lines.append("\nEach row belongs to the union of the test Top 10 by Accuracy and test Top 10 by QWK. The Config ID links to its five-seed confusion-matrix figure. Bold marks the best mean in the displayed table (lower is better for MAE/RMSE).\n")
    return lines


def write_reports(
    out: Path,
    root: Path,
    pools: dict[str, dict[str, Any]],
    results: dict[str, pd.DataFrame],
    ours_candidate_keys: set[str],
) -> None:
    # Construct a canonical metadata dictionary from the per-pool Top-360 CSVs.
    selections = {pool_id: pd.read_csv(out / "pool_top360" / f"{pool_id}.csv") for pool_id in pools}
    gallery_dir = out / "confusion_matrix_gallery"
    gallery_dir.mkdir(parents=True, exist_ok=True)
    top_configs: dict[str, dict[str, Any]] = {}
    for pool_id, chosen in selections.items():
        acc = pd.read_csv(out / "rankings" / f"{pool_id}_top10_test_accuracy.csv")
        qwk = pd.read_csv(out / "rankings" / f"{pool_id}_top10_test_qwk.csv")
        pool_top = pd.concat([acc, qwk]).drop_duplicates("config_id")
        for row in pool_top.to_dict(orient="records"):
            cid = str(row["config_id"])
            top_configs[cid] = row
    pred_mem = np.load(out / "test_predictions_uint8.npy", mmap_mode="r")
    y = np.load(out / "test_labels.npy", mmap_mode="r")
    config_order = json.loads((out / "prediction_row_index.json").read_text(encoding="utf-8"))["config_ids"]
    row_index = {cid: i for i, cid in enumerate(config_order)}
    cv = pd.read_csv(root / "validation_cv_all_configurations.csv").set_index("config_id", drop=False)
    for cid in sorted(top_configs):
        row = cv.loc[cid].to_dict()
        members = parse_list(row["members"])
        config = {"config_id": cid, "method": row["method"], "members": " + ".join(members)}
        cm_by_seed = {}
        for offset, seed in enumerate(SEEDS):
            r = row_index[cid] * len(SEEDS) + offset
            pred = np.asarray(pred_mem[r], dtype=np.int64)
            cm = np.zeros((5, 5), dtype=np.int64)
            np.add.at(cm, (y, pred), 1)
            cm_by_seed[seed] = cm
        image_path = gallery_dir / "by_config" / f"{cid}.png"
        if not image_path.is_file():
            make_figure(config, cm_by_seed, image_path)

    (gallery_dir / "INDEX.md").write_text(
        "# Confusion matrices for test Top-10 selections\n\n"
        "Only configurations appearing in a pool's test Top 10 by Accuracy or QWK are included. "
        "Each figure shows raw test counts for seeds 42–46 and the mean row-normalized matrix.\n\n"
        + "\n".join(f"- [{cid} · {top_configs[cid]['method']}](by_config/{cid}.png)" for cid in sorted(top_configs))
        + "\n",
        encoding="utf-8",
    )
    html_figures = []
    for family, title in (
        ("all_methods", "All methods"),
        ("nonfitting_methods", "Methods without ensemble fitting"),
        ("exclude_weighted_soft_per_class", "Without weighted soft per class"),
        ("family_composition", "Full-FT / PEFT-Ours / Hybrid subsets"),
    ):
        html_figures.append(f"<h2>{title}</h2>")
        for pool_id, meta in pools.items():
            if meta["experiment_id"] != family:
                continue
            html_figures.append(f"<h3>{meta['label']} — n={meta['selected_count']} selected from {meta['eligible_count']}</h3><div class='grid'>")
            acc = pd.read_csv(out / "rankings" / f"{pool_id}_top10_test_accuracy.csv")
            qwk = pd.read_csv(out / "rankings" / f"{pool_id}_top10_test_qwk.csv")
            top = pd.concat([acc.assign(rank_kind="Test Acc"), qwk.assign(rank_kind="Test QWK")]).drop_duplicates("config_id")
            for row in top.to_dict(orient="records"):
                cid = str(row["config_id"])
                html_figures.append(
                    f"<figure><a href='by_config/{cid}.png'><img loading='lazy' src='by_config/{cid}.png'></a>"
                    f"<figcaption>{cid} · {row['method']} · {row['rank_kind']}<br><small>{row['members']}</small></figcaption></figure>"
                )
            html_figures.append("</div>")
    html = "<!doctype html><html><head><meta charset='utf-8'><title>Top-360 ensemble test confusion matrices</title>" \
        "<style>body{font:15px system-ui;margin:24px;background:#f7f8fa;color:#182230}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(440px,1fr));gap:16px;margin-bottom:28px}figure{margin:0;padding:10px;background:white;border:1px solid #d8dee8;border-radius:8px}img{width:100%;height:auto}figcaption{line-height:1.4;overflow-wrap:anywhere}small{color:#596579}</style>" \
        "</head><body><h1>Confusion matrices: test Top 10 after validation Top 360</h1>" \
        "<p>Test Top-10 lists are ranked by mean test Accuracy and QWK separately. Each matrix figure shows five seed-specific count matrices.</p>" \
        + "\n".join(html_figures) + "</body></html>"
    (gallery_dir / "gallery.html").write_text(html, encoding="utf-8")

    summary_path = out / "test_mean_sd_by_config.csv"
    summary = pd.read_csv(summary_path)
    doc_lines = [
        "# Ensemble results: validation Top-360, then test Top-10\n\n",
        "For each named candidate pool, configurations are ranked by the five-seed repeated grouped four-fold validation Accuracy. The first 360 eligible configurations (or every eligible configuration when fewer than 360 exist) are then evaluated on test. Final Top-10 lists are ranked by five-seed mean test Accuracy and mean test quadratic weighted kappa (QWK), independently. Confusion matrices are shown only for configurations in those test Top-10 lists.\n\n",
        "The exact candidates `3dino_densebus_weighted_sum` and `3dino_densebus_concat` are excluded from every pool. `Concat+DA-VPT allowed (optional)` permits `3dino_densebus_concat_davpt` but does not require it; `Without Concat+DA-VPT` excludes it. Each pool gets its own validation ranking and Top-360 selection.\n\n",
        "Test-ranked selection uses test metrics and is therefore an exploratory analysis; it is not a validation-selected final estimate. Candidate models were not retrained. All candidate predictions came from validated caches; fitted ensemble recipes were trained on full validation predictions per candidate seed.\n\n",
        f"Unique configurations evaluated across the pools: **{len(summary):,}**. Candidate checkpoint inference: **0**.\n\n",
        f"The table links to the matching confusion-matrix figure from each Config ID. Matrix gallery: [`confusion_matrix_gallery/gallery.html`]({out.name}/confusion_matrix_gallery/gallery.html).\n\n",
    ]
    main_pool_ids = ["all_methods_concat_davpt_allowed_optional", "all_methods_without_concat_davpt"]
    for pool_id in main_pool_ids:
        meta = pools[pool_id]
        doc_lines.append(f"## {meta['label']}\n\n")
        doc_lines.extend(render_table(pool_id, meta, out / "rankings", f"{out.name}/confusion_matrix_gallery"))
        doc_lines.append("\n")
    ours_display = ", ".join(f"`{key}`" for key in sorted(ours_candidate_keys))
    doc_lines.append("## Candidate composition: Full-FT, PEFT/Ours, Hybrid, and no-Ours subsets\n\n")
    doc_lines.append(
        f"The source manifest marks these candidates as `ours`: {ours_display}. "
        "`PEFT-only (without Ours)` keeps the PEFT/Ours-only stage while excluding every Ours candidate; "
        "`Hybrid-only (without Ours)` keeps the Hybrid stage while excluding every Ours candidate.\n\n"
    )
    family_sections = [
        ("fullft_only", "Full-FT-only"),
        ("peft_ours_only", "PEFT/Ours-only"),
        ("hybrid_only", "Hybrid-only"),
        ("peft_without_ours", "PEFT-only (without Ours)"),
        ("hybrid_without_ours", "Hybrid-only (without Ours)"),
    ]
    for stage_id, stage_label in family_sections:
        for group_suffix in POOL_GROUPS:
            pool_id = f"{stage_id}_{group_suffix}"
            meta = pools[pool_id]
            doc_lines.append(f"### {stage_label} - {POOL_GROUPS[group_suffix]}\n\n")
            if meta["selected_count"] == 0:
                doc_lines.append(f"No eligible configurations (eligible n={meta['eligible_count']}).\n\n")
            else:
                doc_lines.extend(render_table(pool_id, meta, out / "rankings", f"{out.name}/confusion_matrix_gallery"))
                doc_lines.append("\n")
    (root / "ENSEMBLE_TEST_RESULTS.md").write_text("".join(doc_lines), encoding="utf-8")

    for experiment_id, output_rel, title in (
        ("nonfitting_methods", "nonfitting_method_ranking/NONTRAINED_ENSEMBLE_RANKING.md", "Methods without ensemble fitting"),
        ("exclude_weighted_soft_per_class", "exclude_weighted_soft_per_class_ranking/ENSEMBLE_RESULTS.md", "All methods except weighted soft per class"),
    ):
        ours_display = ", ".join(f"`{key}`" for key in sorted(ours_candidate_keys))
        lines = [
            f"# {title}: validation Top-360, then test Top-10\n\n",
            "The exact candidates `3dino_densebus_weighted_sum` and `3dino_densebus_concat` are excluded from every pool. `Concat+DA-VPT allowed (optional)` permits `3dino_densebus_concat_davpt` but does not require it; `Without Concat+DA-VPT` excludes it. Rank each pool independently by validation Accuracy and evaluate its Top 360 (or all eligible configurations if fewer). Report separate Top 10 lists by five-seed mean test Accuracy and QWK. Validation scores and ranks appear beside test mean and sample SD. Test-based ranking is exploratory and must not be presented as validation-selected final performance.\n\n",
            "Candidate checkpoints were not retrained and no candidate model inference was run; the validated prediction cache was reused. Fitted ensemble recipes use the full validation predictions separately for each candidate seed. Confusion matrices are linked only for configurations in these test Top-10 lists.\n\n",
            f"For the additional no-Ours subsets, the source manifest classifies {ours_display} as `ours`; all are excluded. Thus the Concat+DA-VPT-allowed and without-Concat+DA-VPT pools coincide within these no-Ours subsets.\n\n",
            f"Matrix gallery: [open gallery](../{OUTPUT_DIR_NAME}/confusion_matrix_gallery/gallery.html).\n\n",
        ]
        for group_id in (f"{experiment_id}_concat_davpt_allowed_optional", f"{experiment_id}_without_concat_davpt"):
            meta = pools[group_id]
            lines.append(f"## {meta['label']}\n\n")
            lines.extend(render_table(group_id, meta, out / "rankings", f"../{out.name}/confusion_matrix_gallery"))
            lines.append("\n")
        lines.append("## Candidate composition\n\n")
        for stage_id, stage_label in (
            ("fullft_only", "Full-FT-only"),
            ("peft_ours_only", "PEFT/Ours-only"),
            ("hybrid_only", "Hybrid-only"),
            ("peft_without_ours", "PEFT-only (without Ours)"),
            ("hybrid_without_ours", "Hybrid-only (without Ours)"),
        ):
            for group_suffix in POOL_GROUPS:
                pool_id = f"{experiment_id}_{stage_id}_{group_suffix}"
                meta = pools[pool_id]
                lines.append(f"### {stage_label} - {POOL_GROUPS[group_suffix]}\n\n")
                if meta["selected_count"] == 0:
                    lines.append(f"No eligible configurations (eligible n={meta['eligible_count']}).\n\n")
                else:
                    lines.extend(render_table(pool_id, meta, out / "rankings", f"../{out.name}/confusion_matrix_gallery"))
                    lines.append("\n")
        (root / output_rel).write_text("".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("output/local_ensemble_full_12_candidate_reduced_cpu_20261111"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--reuse-from",
        type=Path,
        default=Path("output/local_ensemble_full_12_candidate_reduced_cpu_20261111/top360_refined_family_test_evaluation_20261113"),
        help="Reuse saved test metrics/predictions for matching config IDs from this completed evaluation",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = args.root.resolve()
    out = (args.out or (root / OUTPUT_DIR_NAME)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "pool_top360").mkdir(parents=True, exist_ok=True)
    (out / "rankings").mkdir(parents=True, exist_ok=True)

    cv_path = root / "validation_cv_all_configurations.csv"
    cv_frame = pd.read_csv(cv_path)
    if len(cv_frame) != 36_759 or cv_frame["config_id"].nunique() != 36_759:
        raise RuntimeError("Expected the complete 36,759-config validation table")
    run_manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    candidate_keys = list(run_manifest["candidate_models"])
    candidate_families = run_manifest.get("candidate_families", {})
    ours_candidate_keys = {key for key, family in candidate_families.items() if family == "ours"}
    if not ours_candidate_keys:
        raise RuntimeError("run_manifest.json does not declare any candidates with family='ours'")
    pools, selections = build_pools(cv_frame, ours_candidate_keys)

    for pool_id, chosen in selections.items():
        chosen.to_csv(out / "pool_top360" / f"{pool_id}.csv", index=False, encoding="utf-8-sig")
    unique_configs: dict[str, dict[str, Any]] = {}
    for chosen in selections.values():
        for row in chosen.to_dict(orient="records"):
            unique_configs[str(row["config_id"])] = row
    config_ids = sorted(unique_configs)
    row_index = {cid: i for i, cid in enumerate(config_ids)}
    json_write(out / "prediction_row_index.json", {"config_ids": config_ids, "seeds": list(SEEDS), "shape": [len(config_ids) * len(SEEDS), 1636]})
    manifest_path = out / "manifest.json"
    manifest_payload = {
        "status": "running",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "validation_csv": str(cv_path),
        "validation_csv_sha256": sha256(cv_path),
        "pool_count": len(pools),
        "pools": pools,
        "unique_selected_configurations": len(config_ids),
        "seeds": list(SEEDS),
        "top_n_per_pool": TOP_N,
        "globally_excluded_candidate_keys": sorted(EXCLUDED_CANDIDATES),
        "ours_candidate_keys_from_run_manifest": sorted(ours_candidate_keys),
        "no_ours_family_rule": "PEFT-only and Hybrid-only no-Ours subsets exclude every candidate whose run_manifest candidate_families value is 'ours'.",
        "concat_davpt_candidate_key": CONCAT_DAVPT_CANDIDATE,
        "pool_group_semantics": {
            "concat_davpt_allowed_optional": "Candidate may occur but is not required",
            "without_concat_davpt": "Candidate is excluded",
        },
        "top360_selection_metric": "val_accuracy_mean desc; val_kappa_mean desc; val_auc_macro_mean desc; val_f1_macro_mean desc; config_id asc",
        "test_ranking_metrics": ["mean test accuracy", "mean test quadratic weighted kappa"],
        "test_candidate_checkpoint_inferences": 0,
        "compute": "NumPy/SciPy/scikit-learn CPU; candidate probabilities loaded from validated caches",
        "workers": args.workers,
        "selection_interpretation": "Each Top-360 is selected independently within its experiment/family pool after globally excluding the exact 3dino_densebus_weighted_sum and 3dino_densebus_concat candidate keys. The optional pool permits 3dino_densebus_concat_davpt but does not require it; the without pool excludes it. No-Ours subsets exclude every candidate whose run_manifest candidate_families value is ours.",
        "family_definition": "Uses source stage labels: Full-FT-only, PEFT/Ours-only, Hybrid; additional PEFT-only and Hybrid-only no-Ours subsets exclude all candidates marked family='ours' in run_manifest.json.",
    }
    if args.resume and manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("validation_csv_sha256") != manifest_payload["validation_csv_sha256"] or previous.get("unique_selected_configurations") != len(config_ids):
            raise RuntimeError("Existing resume checkpoint does not match the current validation ranking")
    else:
        json_write(manifest_path, manifest_payload)

    val_probs, test_probs, y_val, y_test = load_candidate_cache(root, candidate_keys)
    manifest_payload["validation_samples"] = int(len(y_val))
    manifest_payload["test_samples_per_seed"] = int(len(y_test))
    json_write(manifest_path, manifest_payload)
    label_path = out / "test_labels.npy"
    if not label_path.is_file():
        np.save(label_path, y_test.astype(np.uint8))

    pred_path = out / "test_predictions_uint8.npy"
    pred_shape = (len(config_ids) * len(SEEDS), len(y_test))
    pred_bytes = int(np.prod(pred_shape))
    if not pred_path.is_file():
        pred_mem = np.lib.format.open_memmap(pred_path, mode="w+", dtype=np.uint8, shape=pred_shape)
        pred_mem[:] = 255
        pred_mem.flush()
        del pred_mem
    else:
        pred_mem = np.load(pred_path, mmap_mode="r+")
        if pred_mem.shape != pred_shape or pred_mem.dtype != np.uint8:
            raise RuntimeError("Prediction checkpoint shape/dtype does not match this selection")
    pred_mem = np.load(pred_path, mmap_mode="r+")

    journal = out / "test_config_seed_results.jsonl"
    completed: dict[tuple[str, int], dict[str, Any]] = {}
    if journal.is_file() and journal.stat().st_size and not args.resume:
        raise RuntimeError("A test journal already exists in this output directory; use --resume or choose another --out")
    if args.resume and journal.is_file():
        with journal.open("r", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    completed[(str(row["config_id"]), int(row["candidate_seed"]))] = row

    reused_count = sum(
        row.get("prediction_source") == "previous_top360_evaluation_reused"
        for row in completed.values()
    )
    reusable = load_reusable_test_run(args.reuse_from.resolve(), manifest_payload["validation_csv_sha256"], unique_configs)
    if reusable is not None:
        reusable_metrics, previous_row_index, previous_predictions = reusable
        previous_labels_path = args.reuse_from.resolve() / "test_labels.npy"
        if not previous_labels_path.is_file() or not np.array_equal(np.load(previous_labels_path), y_test):
            raise RuntimeError("Previous test results use different test labels or sample order")
        reusable_journal_rows = []
        for cid in config_ids:
            if cid not in previous_row_index:
                continue
            for seed_offset, seed in enumerate(SEEDS):
                key = (cid, seed)
                if key in completed or key not in reusable_metrics:
                    continue
                pred_row = row_index[cid] * len(SEEDS) + seed_offset
                previous_pred_row = previous_row_index[cid] * len(SEEDS) + seed_offset
                pred_mem[pred_row] = previous_predictions[previous_pred_row]
                previous_metric_row = reusable_metrics[key]
                result = {
                    "config_id": cid,
                    "candidate_seed": seed,
                    "method": str(unique_configs[cid]["method"]),
                    "prediction_source": "previous_top360_evaluation_reused",
                    **{
                        field: (None if pd.isna(previous_metric_row[field]) else float(previous_metric_row[field]))
                        for field in METRIC_FIELDS
                    },
                }
                completed[key] = result
                reusable_journal_rows.append(result)
                reused_count += 1
        if reusable_journal_rows:
            pred_mem.flush()
            with journal.open("a", encoding="utf-8") as stream:
                for row in reusable_journal_rows:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            (out / "reuse_summary.json").write_text(
                json.dumps({"source": str(args.reuse_from.resolve()), "reused_config_seed_results": reused_count}, indent=2) + "\n",
                encoding="utf-8",
            )

    tasks = []
    for cid in config_ids:
        for seed_offset, seed in enumerate(SEEDS):
            pred_row = row_index[cid] * len(SEEDS) + seed_offset
            existing = completed.get((cid, seed))
            if existing is not None and np.all(pred_mem[pred_row] != 255):
                continue
            tasks.append((cid, seed, pred_row))
    manifest_payload["tasks_total"] = len(config_ids) * len(SEEDS)
    manifest_payload["tasks_already_complete"] = len(config_ids) * len(SEEDS) - len(tasks)
    manifest_payload["tasks_remaining_at_start"] = len(tasks)
    manifest_payload["previous_test_evaluation_reuse_source"] = str(args.reuse_from.resolve())
    manifest_payload["previous_test_evaluation_config_seed_results_reused"] = reused_count
    json_write(manifest_path, manifest_payload)

    lock = threading.Lock()
    progress_path = out / "progress.log"
    errors_path = out / "errors.log"
    config_by_id = {cid: unique_configs[cid] for cid in config_ids}

    def worker(task: tuple[str, int, int]) -> dict[str, Any]:
        cid, seed, pred_row = task
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = evaluate_one(root, config_by_id[cid], seed, val_probs, test_probs, y_val, y_test)
        result["pred_row"] = pred_row
        return result

    done = manifest_payload["tasks_total"] - len(tasks)
    with journal.open("a", encoding="utf-8") as journal_stream, progress_path.open("a", encoding="utf-8") as progress_stream, errors_path.open("a", encoding="utf-8") as errors_stream, threadpool_limits(limits=1):
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(worker, task): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    result = future.result()
                    pred_row = int(result.pop("pred_row"))
                    predictions = np.asarray(result.pop("predictions"), dtype=np.uint8)
                    pred_mem[pred_row] = predictions
                    pred_mem.flush()
                    journal_stream.write(json.dumps(result, allow_nan=False) + "\n")
                    journal_stream.flush()
                    completed[(str(result["config_id"]), int(result["candidate_seed"]))] = result
                    done += 1
                    progress_stream.write(
                        f"{datetime.now(timezone.utc).isoformat()} complete={done}/{manifest_payload['tasks_total']} "
                        f"config={result['config_id']} seed={result['candidate_seed']} "
                        f"acc={result['accuracy']:.6f} qwk={result['kappa']:.6f} source={result['prediction_source']}\n"
                    )
                    progress_stream.flush()
                except Exception as exc:
                    cid, seed, _ = task
                    errors_stream.write(f"{datetime.now(timezone.utc).isoformat()} config={cid} seed={seed} {type(exc).__name__}: {exc}\n")
                    errors_stream.flush()
                    raise
    del pred_mem

    all_rows = list(completed.values())
    result_by_key = {(str(row["config_id"]), int(row["candidate_seed"])): row for row in all_rows}
    expected_keys = {(cid, seed) for cid in config_ids for seed in SEEDS}
    if set(result_by_key) != expected_keys:
        raise RuntimeError(f"Incomplete test results: expected {len(expected_keys)}, got {len(result_by_key)}")
    per_seed_rows = []
    for cid in config_ids:
        config = unique_configs[cid]
        for seed in SEEDS:
            per_seed_rows.append({
                **{key: config.get(key) for key in ("config_id", "method", "members", "n_members", "stage", "val_accuracy_mean", "val_accuracy_sd_across_seeds", "val_kappa_mean", "val_kappa_sd_across_seeds")},
                "candidate_seed": seed,
                **{field: result_by_key[(cid, seed)].get(field) for field in METRIC_FIELDS},
                "prediction_source": result_by_key[(cid, seed)].get("prediction_source"),
            })
    csv_write(out / "test_metrics_by_config_seed.csv", per_seed_rows)

    results, rankings = result_tables(out, pools, selections, cv_frame)
    write_reports(out, root, pools, results, ours_candidate_keys)
    expected_confusion_ids: set[str] = set()
    for pool_id in pools:
        for metric_name in ("accuracy", "qwk"):
            rank_csv = pd.read_csv(out / "rankings" / f"{pool_id}_top10_test_{metric_name}.csv")
            expected_confusion_ids.update(rank_csv["config_id"].astype(str))
    image_dir = out / "confusion_matrix_gallery" / "by_config"
    actual_confusion_ids = {path.stem for path in image_dir.glob("*.png")}
    if expected_confusion_ids != actual_confusion_ids:
        raise RuntimeError("Confusion-matrix files must match exactly the union of all test Top-10 lists")
    audit_payload = {
        "status": "passed",
        "test_config_seed_evaluations": len(expected_keys),
        "unique_test_evaluated_configs": len(config_ids),
        "pools": len(pools),
        "test_top10_confusion_matrix_configs": len(actual_confusion_ids),
        "confusion_matrix_files_match_test_top10_union": True,
        "test_candidate_checkpoint_inferences": 0,
        "errors_log_bytes": errors_path.stat().st_size,
    }
    json_write(out / "result_audit.json", audit_payload)
    manifest_payload.update({
        "status": "complete",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "tasks_completed": len(expected_keys),
        "saved_ensemble_prediction_pairs_reused": sum(row["prediction_source"] != "candidate_prediction_cache" for row in result_by_key.values()),
        "previous_top360_evaluation_config_seed_results_reused": sum(
            row["prediction_source"] == "previous_top360_evaluation_reused" for row in result_by_key.values()
        ),
        "new_candidate_prediction_config_seed_evaluations": sum(
            row["prediction_source"] == "candidate_prediction_cache" for row in result_by_key.values()
        ),
        "ensemble_recipes_fitted_on_validation": sum(row["prediction_source"] == "candidate_prediction_cache" and row["method"] not in NONFITTING_METHODS for row in result_by_key.values()),
        "result_csv": str(out / "test_metrics_by_config_seed.csv"),
        "markdown_main": str(root / "ENSEMBLE_TEST_RESULTS.md"),
        "confusion_matrix_gallery": str(out / "confusion_matrix_gallery" / "gallery.html"),
        "confusion_matrix_configs_from_test_top10_union": len(actual_confusion_ids),
        "result_audit": str(out / "result_audit.json"),
        "prediction_checkpoint_bytes": pred_bytes,
    })
    json_write(manifest_path, manifest_payload)
    print(json.dumps({"status": "complete", "unique_configs": len(config_ids), "config_seed_evaluations": len(expected_keys), "pools": len(pools), "output": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

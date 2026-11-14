"""Select validation Top-8/Top-40 inside five overlapping ensemble pools.

Each report displays only the five highest mean test-Accuracy configs from
each pool's validation-selected list. Test ranking is exploratory and does
not affect the validation-selected pool membership.
"""

from __future__ import annotations

import argparse
import ast
import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
EVALUATOR_PATH = SCRIPT_DIR / "evaluate_top360_then_rank_test.py"
SPEC = importlib.util.spec_from_file_location("top360_evaluator", EVALUATOR_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Cannot load existing ensemble evaluator: {EVALUATOR_PATH}")
evaluator = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = evaluator
SPEC.loader.exec_module(evaluator)

SEEDS = evaluator.SEEDS
METRICS = evaluator.METRIC_FIELDS
EXCLUDED_METHODS = {"single_model", "weighted_soft_per_class"}
EXCLUDED_CANDIDATES = {
    "3dino_densebus_concat",
    "3dino_densebus_weighted_sum",
    "3dino_densebus_concat_davpt",
}
GROUPS = (
    ("fft_only", "FFT-only"),
    ("peft_without_ours", "PEFT-only w/o Ours"),
    ("peft_with_ours", "PEFT-only w/ Ours"),
    ("hybrid_without_ours", "Hybrid w/o Ours"),
    ("hybrid_with_ours", "Hybrid w/ Ours"),
)
OUT_DIR_NAME = "group_top8_top40_test_top5_20261113"
REPORTS = {
    8: "ENSEMBLE_FIXED_TOP8_PER_GROUP_RESULTS.md",
    40: "ENSEMBLE_FIXED_TOP40_PER_GROUP_RESULTS.md",
}


def members_list(value: Any) -> list[str]:
    return list(ast.literal_eval(value)) if isinstance(value, str) else list(value)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def group_pools(root: Path, run_manifest: dict[str, Any]) -> tuple[dict[str, pd.DataFrame], set[str], int]:
    frame = pd.read_csv(root / "validation_cv_all_configurations.csv")
    if len(frame) != 36_759 or frame["config_id"].nunique() != 36_759:
        raise RuntimeError("Expected the complete 36,759-config validation table")
    family_map = run_manifest.get("candidate_families", {})
    ours_keys = {key for key, family in family_map.items() if family == "ours"}
    if not ours_keys:
        raise RuntimeError("run_manifest.json does not declare candidate families")

    member_sets = frame["members"].map(lambda value: set(members_list(value)))
    eligible_mask = (
        ~frame["method"].isin(EXCLUDED_METHODS)
        & ~member_sets.map(lambda candidate_set: not EXCLUDED_CANDIDATES.isdisjoint(candidate_set))
    )
    eligible = frame.loc[eligible_mask].copy()
    member_sets = member_sets.loc[eligible_mask]
    if len(eligible) != 4_016:
        raise RuntimeError(f"Expected 4,016 eligible configs after the declared exclusions; got {len(eligible)}")

    global_acc_order = evaluator.ranked(eligible, "accuracy")
    global_qwk_order = evaluator.ranked(eligible, "kappa")
    global_acc_rank = {str(cid): rank for rank, cid in enumerate(global_acc_order["config_id"].astype(str), 1)}
    global_qwk_rank = {str(cid): rank for rank, cid in enumerate(global_qwk_order["config_id"].astype(str), 1)}
    eligible.insert(0, "global_val_accuracy_rank", [global_acc_rank[str(cid)] for cid in eligible["config_id"]])
    eligible.insert(1, "global_val_kappa_rank", [global_qwk_rank[str(cid)] for cid in eligible["config_id"]])

    is_ours = member_sets.map(lambda candidate_set: not ours_keys.isdisjoint(candidate_set))
    base = {
        "fft_only": eligible["stage"].eq("Full-FT-only"),
        "peft_without_ours": eligible["stage"].eq("PEFT/Ours-only") & ~is_ours,
        "peft_with_ours_actual": eligible["stage"].eq("PEFT/Ours-only") & is_ours,
        "hybrid_without_ours_actual": eligible["stage"].eq("Hybrid") & ~is_ours,
        "hybrid_with_ours_actual": eligible["stage"].eq("Hybrid") & is_ours,
    }
    # These inclusions implement the requested nested/overlapping ablations.
    group_masks = {
        "fft_only": base["fft_only"],
        "peft_without_ours": base["peft_without_ours"],
        "peft_with_ours": base["peft_without_ours"] | base["peft_with_ours_actual"],
        "hybrid_without_ours": base["fft_only"] | base["peft_without_ours"] | base["hybrid_without_ours_actual"],
        "hybrid_with_ours": base["hybrid_without_ours_actual"] | base["hybrid_with_ours_actual"],
    }

    pools: dict[str, pd.DataFrame] = {}
    for group_key, _ in GROUPS:
        eligible_group = eligible.loc[group_masks[group_key]].copy()
        ordered = evaluator.ranked(eligible_group, "accuracy")
        qwk_order = evaluator.ranked(eligible_group, "kappa")
        acc_rank = {str(cid): rank for rank, cid in enumerate(ordered["config_id"].astype(str), 1)}
        qwk_rank = {str(cid): rank for rank, cid in enumerate(qwk_order["config_id"].astype(str), 1)}
        ordered.insert(0, "group_val_accuracy_rank", [acc_rank[str(cid)] for cid in ordered["config_id"]])
        ordered.insert(1, "group_val_kappa_rank", [qwk_rank[str(cid)] for cid in ordered["config_id"]])
        ordered.insert(2, "group_key", group_key)
        pools[group_key] = ordered
    return pools, ours_keys, len(eligible)


def load_reused_predictions(
    root: Path,
    out: Path,
    selected_top40: pd.DataFrame,
    validation_hash: str,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    source_dir = root / "top360_refined_no_ours_test_evaluation_20261113"
    config_rows = {str(row["config_id"]): row for row in selected_top40.to_dict(orient="records")}
    reusable = evaluator.load_reusable_test_run(source_dir, validation_hash, config_rows)
    if reusable is None:
        raise RuntimeError(f"A complete reusable test evaluation was not found under {source_dir}")
    metric_map, source_row_index, source_predictions = reusable
    labels = np.load(source_dir / "test_labels.npy").astype(np.uint8)
    config_ids = selected_top40["config_id"].astype(str).drop_duplicates().tolist()
    expected = {(cid, seed) for cid in config_ids for seed in SEEDS}
    if set(metric_map) != expected:
        missing = sorted(expected - set(metric_map))[:8]
        raise RuntimeError(f"Saved test results do not cover every group Top-40 config and seed: {missing}")

    pred_path = out / "test_predictions_uint8.npy"
    pred_array = np.lib.format.open_memmap(
        pred_path, mode="w+", dtype=np.uint8, shape=(len(config_ids) * len(SEEDS), len(labels))
    )
    rows = []
    for config_index, cid in enumerate(config_ids):
        for seed_offset, seed in enumerate(SEEDS):
            pred_array[config_index * len(SEEDS) + seed_offset] = source_predictions[
                source_row_index[cid] * len(SEEDS) + seed_offset
            ]
            cached = metric_map[(cid, seed)]
            rows.append({
                "config_id": cid,
                "candidate_seed": seed,
                "prediction_source": "previous_test_evaluation_reused",
                **{metric: (None if pd.isna(cached[metric]) else float(cached[metric])) for metric in METRICS},
            })
    pred_array.flush()
    del pred_array
    np.save(out / "test_labels.npy", labels)
    return pd.DataFrame(rows), labels, np.load(pred_path, mmap_mode="r")


def add_test_summary(pools: dict[str, pd.DataFrame], metrics: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    summary_rows = []
    for config_id, group in metrics.groupby("config_id", sort=False):
        row: dict[str, Any] = {"config_id": str(config_id)}
        for metric in METRICS:
            values = group[metric].dropna().astype(float).to_numpy()
            row[f"test_{metric}_mean"] = float(values.mean()) if len(values) else None
            row[f"test_{metric}_sd_across_seeds"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    enriched = {
        group: frame.merge(summary, on="config_id", how="left", validate="many_to_one")
        for group, frame in pools.items()
    }
    return enriched, summary


def test_topn(enriched: dict[str, pd.DataFrame], top_n: int) -> dict[str, pd.DataFrame]:
    results: dict[str, pd.DataFrame] = {}
    for group_key, _ in GROUPS:
        selected = enriched[group_key].head(top_n).copy()
        ranked = selected.sort_values(
            ["test_accuracy_mean", "test_kappa_mean", "val_accuracy_mean", "config_id"],
            ascending=[False, False, False, True], kind="mergesort",
        ).head(5).copy()
        ranked.insert(0, "test_accuracy_rank_in_selected_topn", np.arange(1, len(ranked) + 1))
        results[group_key] = ranked
    return results


def fmt(value: Any, sd: Any = None, best: float | None = None) -> str:
    if value is None or pd.isna(value):
        return "—"
    if sd is None:
        return f"{float(value):.4f}"
    result = f"{float(value):.4f} ± {float(sd):.4f}"
    if best is not None and np.isclose(float(value), best, rtol=0.0, atol=1e-12):
        return f"**{result}**"
    return result


def report_text(
    top_n: int,
    pools: dict[str, pd.DataFrame],
    results: dict[str, pd.DataFrame],
    eligible_count: int,
    ours_keys: set[str],
    out: Path,
) -> str:
    shown_n = min(5, top_n)
    lines = [
        f"# Ensemble results: validation Top-{top_n} per overlapping group, test Top-5 Accuracy\n\n",
        f"The base eligible pool contains {eligible_count:,} configurations after excluding methods `single_model` and `weighted_soft_per_class`, plus combinations containing `3dino_densebus_concat`, `3dino_densebus_weighted_sum`, or `3dino_densebus_concat_davpt`. Each group is ranked independently by repeated grouped-CV validation Accuracy; its first {top_n} entries are frozen, then only the {shown_n} highest mean test-Accuracy entries from that fixed list are displayed. The Val Acc rank and Val QWK rank columns show each configuration's rank across the full eligible pool, not its rank within the group. The test ranking is exploratory and does not change group membership.\n\n",
        "The five groups intentionally overlap: PEFT w/ Ours includes PEFT w/o Ours; Hybrid w/o Ours includes FFT-only and PEFT w/o Ours; Hybrid w/ Ours includes Hybrid w/o Ours. `Hybrid w/ Ours` uses Hybrid-stage configs with and without Ours, plus the nested Hybrid w/o Ours pool; it does not add the standalone PEFT w/ Ours pool.\n\n",
        f"The source manifest marks these candidates as Ours: {', '.join(f'`{key}`' for key in sorted(ours_keys))}. After the requested global exclusions, `3dino_densebus_weighted_sum_davpt` is the only Ours candidate eligible. The tables retain validation and test metrics; there is no Top-QWK selection. Test values are five-seed mean ± sample SD.\n\n",
        f"Confusion matrices for every displayed row: [{out.name} gallery]({out.name}/confusion_matrix_gallery/gallery.html).\n\n",
    ]
    headers = [
        "Test Acc rank", "Global Val Acc rank", "Global Val QWK rank", "Config ID", "Method", "Candidate combination",
        "Val Acc", "Val QWK", "Test Acc", "Test QWK", "Test macro AUC", "Test macro F1", "Test MAE", "Test RMSE", "Test within-one Acc",
    ]
    for group_key, label in GROUPS:
        chosen_pool = pools[group_key].head(top_n)
        table = results[group_key]
        lines.append(f"## {label}: test Top-{shown_n} from validation Top-{top_n} (pool n={len(pools[group_key])})\n\n")
        lines.append("| " + " | ".join(headers) + " |\n")
        lines.append("|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        best_values: dict[str, float] = {}
        for metric in METRICS:
            values = table[f"test_{metric}_mean"].dropna().astype(float)
            if len(values):
                best_values[metric] = float(values.min() if metric in {"mae", "rmse"} else values.max())
        for row in table.itertuples(index=False):
            cid = str(row.config_id)
            cells = [
                str(int(row.test_accuracy_rank_in_selected_topn)),
                str(int(row.global_val_accuracy_rank)),
                str(int(row.global_val_kappa_rank)),
                f"[{cid}]({out.name}/confusion_matrix_gallery/by_config/{cid}.png)",
                str(row.method),
                " + ".join(members_list(row.members)),
                fmt(row.val_accuracy_mean, row.val_accuracy_sd_across_seeds),
                fmt(row.val_kappa_mean, row.val_kappa_sd_across_seeds),
            ]
            for metric in METRICS:
                cells.append(fmt(
                    getattr(row, f"test_{metric}_mean"),
                    getattr(row, f"test_{metric}_sd_across_seeds"),
                    best_values.get(metric),
                ))
            lines.append("| " + " | ".join(cells) + " |\n")
        lines.append(
            f"\nValidation-selected pool size: {len(pools[group_key]):,}; evaluated Top-{len(chosen_pool)} by validation Accuracy; displayed Top-{len(table)} by test Accuracy. Overlap with other groups is intentional.\n\n"
        )
    return "".join(lines)


def write_gallery(out: Path, displayed: dict[int, dict[str, pd.DataFrame]], top40_union: pd.DataFrame, labels: np.ndarray, predictions: np.ndarray) -> set[str]:
    displayed_ids = {
        str(row.config_id)
        for by_group in displayed.values()
        for frame in by_group.values()
        for row in frame.itertuples(index=False)
    }
    top40_order = top40_union["config_id"].astype(str).tolist()
    row_index = {cid: index for index, cid in enumerate(top40_order)}
    gallery_dir = out / "confusion_matrix_gallery" / "by_config"
    for cid in sorted(displayed_ids):
        config = top40_union.loc[top40_union["config_id"].astype(str).eq(cid)].iloc[0]
        cm_by_seed = {}
        for seed_offset, seed in enumerate(SEEDS):
            pred_row = row_index[cid] * len(SEEDS) + seed_offset
            pred = np.asarray(predictions[pred_row], dtype=np.int64)
            matrix = np.zeros((5, 5), dtype=np.int64)
            np.add.at(matrix, (labels, pred), 1)
            cm_by_seed[seed] = matrix
        evaluator.make_figure(
            {"config_id": cid, "method": config["method"], "members": " + ".join(members_list(config["members"]))},
            cm_by_seed,
            gallery_dir / f"{cid}.png",
        )
    index_lines = [
        "# Confusion matrices for the displayed test Top-5 rows\n\n",
        "Only configs displayed in either the Top-8-per-group or Top-40-per-group report are included. Each figure shows test matrices for seeds 42–46.\n\n",
    ]
    for cid in sorted(displayed_ids):
        config = top40_union.loc[top40_union["config_id"].astype(str).eq(cid)].iloc[0]
        index_lines.append(f"- [{cid} · {config['method']}](by_config/{cid}.png)\n")
    gallery_root = out / "confusion_matrix_gallery"
    gallery_root.mkdir(parents=True, exist_ok=True)
    (gallery_root / "INDEX.md").write_text("".join(index_lines), encoding="utf-8")
    figures = []
    for cid in sorted(displayed_ids):
        config = top40_union.loc[top40_union["config_id"].astype(str).eq(cid)].iloc[0]
        figures.append(
            f"<figure><a href='by_config/{cid}.png'><img loading='lazy' src='by_config/{cid}.png'></a>"
            f"<figcaption>{cid} · {config['method']}<br><small>{' + '.join(members_list(config['members']))}</small></figcaption></figure>"
        )
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><title>Group Top-5 test confusion matrices</title>"
        "<style>body{font:15px system-ui;margin:24px;background:#f7f8fa;color:#182230}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(440px,1fr));gap:16px}"
        "figure{margin:0;padding:10px;background:white;border:1px solid #d8dee8;border-radius:8px}"
        "img{width:100%;height:auto}figcaption{line-height:1.4;overflow-wrap:anywhere}small{color:#596579}</style>"
        "</head><body><h1>Confusion matrices for displayed test Top-5 rows</h1><div class='grid'>"
        + "\n".join(figures) + "</div></body></html>"
    )
    (gallery_root / "gallery.html").write_text(html, encoding="utf-8")
    return displayed_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("output/local_ensemble_full_12_candidate_reduced_cpu_20261111"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--reports-only", action="store_true", help="Regenerate Markdown from saved validation selections and test metrics")
    args = parser.parse_args()
    root = args.root.resolve()
    out = (args.out or root / OUT_DIR_NAME).resolve()
    out.mkdir(parents=True, exist_ok=True)
    run_manifest = read_json(root / "run_manifest.json")
    pools, ours_keys, eligible_count = group_pools(root, run_manifest)

    if args.reports_only:
        top8_by_group = {}
        top40_by_group = {}
        for group_key, _ in GROUPS:
            top8_by_group[group_key] = pools[group_key].head(8).copy()
            top40_by_group[group_key] = pools[group_key].head(40).copy()
            top8_by_group[group_key].to_csv(out / f"{group_key}_validation_top8.csv", index=False, encoding="utf-8-sig")
            top40_by_group[group_key].to_csv(out / f"{group_key}_validation_top40.csv", index=False, encoding="utf-8-sig")
        top40_union = pd.concat(top40_by_group.values(), ignore_index=True).drop_duplicates("config_id", keep="first")
        top40_union.to_csv(out / "union_validation_top40_per_group.csv", index=False, encoding="utf-8-sig")
        metrics = pd.read_csv(out / "test_metrics_by_config_seed.csv")
        enriched, _ = add_test_summary(pools, metrics)
        report_paths = {}
        for n in (8, 40):
            results = test_topn(enriched, n)
            report_path = root / REPORTS[n]
            report_path.write_text(report_text(n, pools, results, eligible_count, ours_keys, out), encoding="utf-8")
            report_paths[str(n)] = str(report_path)
        manifest_path = out / "manifest.json"
        if manifest_path.is_file():
            manifest = read_json(manifest_path)
            manifest["reports"] = report_paths
            manifest["validation_rank_columns"] = "Global ranks over all eligible configs after exclusions; group-local validation ranks are used only to select each group Top-8/Top-40."
            write_json(manifest_path, manifest)
        print(json.dumps({"status": "reports_refreshed", "reports": report_paths}, ensure_ascii=False))
        return

    top40_parts = []
    top8_by_group: dict[str, pd.DataFrame] = {}
    top40_by_group: dict[str, pd.DataFrame] = {}
    pool_counts = {}
    for group_key, _ in GROUPS:
        ranked = pools[group_key]
        pool_counts[group_key] = len(ranked)
        top8_by_group[group_key] = ranked.head(8).copy()
        top40_by_group[group_key] = ranked.head(40).copy()
        top40_parts.append(top40_by_group[group_key])
    top40_union = pd.concat(top40_parts, ignore_index=True).drop_duplicates("config_id", keep="first")
    # Keep the union ordered by the first appearance in the five groups for stable prediction indexing.
    selected_config_ids = top40_union["config_id"].astype(str).tolist()
    top40_union = top40_union.set_index(top40_union["config_id"].astype(str)).loc[selected_config_ids].reset_index(drop=True)
    top40_union.to_csv(out / "union_validation_top40_per_group.csv", index=False, encoding="utf-8-sig")
    for group_key, frame in top8_by_group.items():
        frame.to_csv(out / f"{group_key}_validation_top8.csv", index=False, encoding="utf-8-sig")
    for group_key, frame in top40_by_group.items():
        frame.to_csv(out / f"{group_key}_validation_top40.csv", index=False, encoding="utf-8-sig")

    validation_path = root / "validation_cv_all_configurations.csv"
    metrics, labels, predictions = load_reused_predictions(root, out, top40_union, evaluator.sha256(validation_path))
    metrics.to_csv(out / "test_metrics_by_config_seed.csv", index=False, encoding="utf-8-sig")
    enriched, test_summary = add_test_summary(pools, metrics)
    test_summary.to_csv(out / "test_mean_sd_by_config.csv", index=False, encoding="utf-8-sig")
    results_by_n: dict[int, dict[str, pd.DataFrame]] = {
        n: test_topn(enriched, n) for n in (8, 40)
    }
    displayed = {n: groups for n, groups in results_by_n.items()}
    cm_ids = write_gallery(out, displayed, top40_union, labels, predictions)

    report_paths = {}
    for n in (8, 40):
        report_path = root / REPORTS[n]
        report_path.write_text(report_text(n, pools, results_by_n[n], eligible_count, ours_keys, out), encoding="utf-8")
        report_paths[str(n)] = str(report_path)

    manifest = {
        "status": "complete",
        "validation_csv_sha256": evaluator.sha256(validation_path),
        "eligible_configurations": eligible_count,
        "excluded_methods": sorted(EXCLUDED_METHODS),
        "excluded_candidate_keys": sorted(EXCLUDED_CANDIDATES),
        "ours_candidate_keys_from_manifest": sorted(ours_keys),
        "group_eligible_counts": pool_counts,
        "group_semantics": {
            "fft_only": "Full-FT-only stage",
            "peft_without_ours": "PEFT/Ours-only stage with no candidate marked ours",
            "peft_with_ours": "All PEFT/Ours-only-stage configs; includes PEFT-only w/o Ours",
            "hybrid_without_ours": "FFT-only union PEFT-only w/o Ours union Hybrid-stage w/o Ours",
            "hybrid_with_ours": "Hybrid-stage configs with and without Ours; includes Hybrid w/o Ours",
        },
        "selection": "Each group independently selects validation-Accuracy Top-8 and Top-40; Top-8 is a prefix of Top-40 within each group. Each table displays only the test-Accuracy Top-5 from its fixed validation-selected list.",
        "validation_rank_columns": "Global ranks over all eligible configs after exclusions; group-local validation ranks are used only to select each group Top-8/Top-40.",
        "unique_configs_evaluated": len(top40_union),
        "test_config_seed_rows_reused": len(metrics),
        "candidate_checkpoint_inferences": 0,
        "displayed_confusion_matrices": len(cm_ids),
        "reports": report_paths,
    }
    write_json(out / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()

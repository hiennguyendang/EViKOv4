"""Create the single ensemble report from validation Top-80 per overlapping group.

Group membership is selected by validation Accuracy. For each group, the
report displays only the five configurations with the highest mean test
Accuracy among its frozen Top-80. All test predictions are reused from the
completed local evaluation cache; no candidate checkpoint inference runs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
GROUP_SCRIPT = SCRIPT_DIR / "evaluate_group_topn_show_test_top5.py"
SPEC = importlib.util.spec_from_file_location("group_topn_script", GROUP_SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Cannot load group definitions from {GROUP_SCRIPT}")
group_script = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = group_script
SPEC.loader.exec_module(group_script)

EVALUATOR = group_script.evaluator
SEEDS = group_script.SEEDS
METRICS = group_script.METRICS
GROUPS = group_script.GROUPS
REPORT_NAME = "ENSEMBLE_TOP80_PER_GROUP_RESULTS.md"
OUT_DIR_NAME = "group_top80_single_report_20261113"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def load_cached_test(root: Path, out: Path, selected: pd.DataFrame, validation_hash: str):
    source = root / "top360_refined_no_ours_test_evaluation_20261113"
    current = {str(row["config_id"]): row for row in selected.to_dict(orient="records")}
    reusable = EVALUATOR.load_reusable_test_run(source, validation_hash, current)
    if reusable is None:
        raise RuntimeError(f"Completed test predictions are unavailable in {source}")
    metric_map, old_row_index, old_predictions = reusable
    labels_path = source / "test_labels.npy"
    if not labels_path.is_file():
        raise FileNotFoundError(labels_path)
    labels = np.load(labels_path).astype(np.uint8)
    config_ids = selected["config_id"].astype(str).drop_duplicates().tolist()
    expected = {(cid, seed) for cid in config_ids for seed in SEEDS}
    if set(metric_map) != expected:
        raise RuntimeError(f"Saved test result does not cover all {len(config_ids)} configs across five seeds")

    prediction_path = out / "test_predictions_uint8.npy"
    predictions = np.lib.format.open_memmap(
        prediction_path, mode="w+", dtype=np.uint8, shape=(len(config_ids) * len(SEEDS), len(labels))
    )
    metric_rows = []
    for config_index, cid in enumerate(config_ids):
        for seed_offset, seed in enumerate(SEEDS):
            target_index = config_index * len(SEEDS) + seed_offset
            source_index = old_row_index[cid] * len(SEEDS) + seed_offset
            predictions[target_index] = old_predictions[source_index]
            cached = metric_map[(cid, seed)]
            metric_rows.append({
                "config_id": cid,
                "candidate_seed": seed,
                "prediction_source": "previous_test_evaluation_reused",
                **{metric: None if pd.isna(cached[metric]) else float(cached[metric]) for metric in METRICS},
            })
    predictions.flush()
    del predictions
    np.save(out / "test_labels.npy", labels)
    return pd.DataFrame(metric_rows), labels, np.load(prediction_path, mmap_mode="r"), config_ids


def test_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cid, frame in metrics.groupby("config_id", sort=False):
        row: dict[str, Any] = {"config_id": str(cid)}
        for metric in METRICS:
            values = frame[metric].dropna().astype(float).to_numpy()
            row[f"test_{metric}_mean"] = float(values.mean()) if len(values) else None
            row[f"test_{metric}_sd_across_seeds"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def make_results(pools: dict[str, pd.DataFrame], summary: pd.DataFrame, output_dir: Path) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    table_frames: dict[str, pd.DataFrame] = {}
    selected_unique: dict[str, dict[str, Any]] = {}
    for key, _ in GROUPS:
        top80 = pools[key].head(80).merge(summary, on="config_id", how="left", validate="one_to_one")
        if top80[["test_accuracy_mean", "test_kappa_mean"]].isna().any().any():
            raise RuntimeError(f"Missing test metrics in the validation Top-80 for group {key}")
        top80.insert(0, "group_label_key", key)
        top80.to_csv(output_dir / f"{key}_validation_top80_test_metrics.csv", index=False, encoding="utf-8-sig")
        ranked = top80.sort_values(
            ["test_accuracy_mean", "test_kappa_mean", "global_val_accuracy_rank", "config_id"],
            ascending=[False, False, True, True], kind="mergesort",
        ).head(5).copy()
        ranked.insert(0, "test_accuracy_rank_in_group_top80", np.arange(1, len(ranked) + 1))
        table_frames[key] = ranked
        for row in top80.to_dict(orient="records"):
            selected_unique[str(row["config_id"])] = row
    pd.DataFrame(selected_unique.values()).sort_values("config_id").to_csv(
        output_dir / "unique_validation_top80_test_metrics.csv", index=False, encoding="utf-8-sig"
    )
    return pd.DataFrame(selected_unique.values()), table_frames


def fmt(value: Any, sd: Any = None, best: float | None = None) -> str:
    if value is None or pd.isna(value):
        return "—"
    if sd is None:
        return f"{float(value):.4f}"
    result = f"{float(value):.4f} ± {float(sd):.4f}"
    if best is not None and np.isclose(float(value), best, rtol=0.0, atol=1e-12):
        return f"**{result}**"
    return result


def make_report(
    root: Path,
    out: Path,
    pools: dict[str, pd.DataFrame],
    table_frames: dict[str, pd.DataFrame],
    eligible_count: int,
    ours_keys: set[str],
) -> str:
    lines = [
        "# Ensemble results: validation Top-80 per group, test Top-5 Accuracy\n\n",
        f"The eligible pool contains {eligible_count:,} configurations after excluding `single_model`, `weighted_soft_per_class`, and combinations containing `3dino_densebus_concat`, `3dino_densebus_weighted_sum`, or `3dino_densebus_concat_davpt`. Each of the five overlapping groups independently selects its validation-Accuracy Top-80. This is the only result table; for each group it shows the five highest mean test-Accuracy configs from that fixed Top-80. Test ranking is exploratory and does not change which configs entered a group's Top-80.\n\n",
        "The Val Acc and Val QWK rank columns are global ranks over the full eligible pool. Group-local validation ranks determine each group's Top-80 membership. Groups overlap by design: PEFT w/ Ours includes PEFT w/o Ours; Hybrid w/o Ours includes FFT-only and PEFT w/o Ours; Hybrid w/ Ours includes Hybrid w/o Ours. Hybrid w/ Ours includes Hybrid-stage configs with and without Ours plus the nested Hybrid w/o Ours pool; it does not include standalone PEFT w/ Ours configs.\n\n",
        f"Ours candidates are {', '.join(f'`{key}`' for key in sorted(ours_keys))}; after the global exclusions, only `3dino_densebus_weighted_sum_davpt` is eligible. Test metrics are five-seed mean ± sample SD. No candidate checkpoint inference was run; existing test predictions were reused.\n\n",
        f"Confusion matrices for displayed configs: [{out.name} gallery]({out.name}/confusion_matrix_gallery/gallery.html).\n\n",
    ]
    headers = [
        "Group", "Test Acc rank", "Global Val Acc rank", "Global Val QWK rank", "Config ID", "Method", "Candidate combination",
        "Val Acc", "Val QWK", "Test Acc", "Test QWK", "Test macro AUC", "Test macro F1", "Test MAE", "Test RMSE", "Test within-one Acc",
    ]
    lines.append("| " + " | ".join(headers) + " |\n")
    lines.append("|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    shown_count = 0
    unique_display_ids: set[str] = set()
    for group_key, group_label in GROUPS:
        rows = table_frames[group_key]
        best_values = {}
        for metric in METRICS:
            values = rows[f"test_{metric}_mean"].dropna().astype(float)
            if len(values):
                best_values[metric] = float(values.min() if metric in {"mae", "rmse"} else values.max())
        for row in rows.itertuples(index=False):
            cid = str(row.config_id)
            unique_display_ids.add(cid)
            cells = [
                f"{group_label} (pool n={len(pools[group_key])})",
                str(int(row.test_accuracy_rank_in_group_top80)),
                str(int(row.global_val_accuracy_rank)),
                str(int(row.global_val_kappa_rank)),
                f"[{cid}]({out.name}/confusion_matrix_gallery/by_config/{cid}.png)",
                str(row.method),
                " + ".join(group_script.members_list(row.members)),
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
            shown_count += 1
    if shown_count != 25:
        raise RuntimeError(f"Expected 25 displayed rows across five groups; found {shown_count}")
    lines.append(
        f"\nThere are 25 group rows and {len(unique_display_ids)} unique displayed configurations because the group pools overlap. Bold marks the best mean within each group (lower is better for MAE/RMSE).\n"
    )
    return "".join(lines)


def make_gallery(out: Path, displayed: pd.DataFrame, labels: np.ndarray, predictions: np.ndarray, config_ids: list[str]) -> int:
    row_index = {cid: index for index, cid in enumerate(config_ids)}
    gallery = out / "confusion_matrix_gallery"
    cm_dir = gallery / "by_config"
    for row in displayed.drop_duplicates("config_id").itertuples(index=False):
        cid = str(row.config_id)
        cm_by_seed = {}
        for seed_offset, seed in enumerate(SEEDS):
            pred = np.asarray(predictions[row_index[cid] * len(SEEDS) + seed_offset], dtype=np.int64)
            matrix = np.zeros((5, 5), dtype=np.int64)
            np.add.at(matrix, (labels, pred), 1)
            cm_by_seed[seed] = matrix
        EVALUATOR.make_figure(
            {"config_id": cid, "method": str(row.method), "members": " + ".join(group_script.members_list(row.members))},
            cm_by_seed,
            cm_dir / f"{cid}.png",
        )
    index = [
        "# Confusion matrices for the single Top-80-per-group report\n\n",
        "Only unique configs displayed in the report are included. Each image shows the five seed-specific test confusion matrices.\n\n",
    ]
    for row in displayed.drop_duplicates("config_id").sort_values("config_id").itertuples(index=False):
        index.append(f"- [{row.config_id} · {row.method}](by_config/{row.config_id}.png)\n")
    gallery.mkdir(parents=True, exist_ok=True)
    (gallery / "INDEX.md").write_text("".join(index), encoding="utf-8")
    figures = []
    for row in displayed.drop_duplicates("config_id").sort_values("config_id").itertuples(index=False):
        cid = str(row.config_id)
        figures.append(
            f"<figure><a href='by_config/{cid}.png'><img loading='lazy' src='by_config/{cid}.png'></a>"
            f"<figcaption>{cid} · {row.method}<br><small>{' + '.join(group_script.members_list(row.members))}</small></figcaption></figure>"
        )
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><title>Top-80-per-group test confusion matrices</title>"
        "<style>body{font:15px system-ui;margin:24px;background:#f7f8fa;color:#182230}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(440px,1fr));gap:16px}"
        "figure{margin:0;padding:10px;background:white;border:1px solid #d8dee8;border-radius:8px}"
        "img{width:100%;height:auto}figcaption{line-height:1.4;overflow-wrap:anywhere}small{color:#596579}</style>"
        "</head><body><h1>Confusion matrices for displayed test Top-5 configs</h1><div class='grid'>"
        + "\n".join(figures) + "</div></body></html>"
    )
    (gallery / "gallery.html").write_text(html, encoding="utf-8")
    return len(displayed["config_id"].astype(str).unique())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-only", action="store_true", help="Regenerate the one Markdown table from saved selections and metrics")
    args = parser.parse_args()
    root = Path("output/local_ensemble_full_12_candidate_reduced_cpu_20261111").resolve()
    output_dir = (root / OUT_DIR_NAME).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_manifest = group_script.read_json(root / "run_manifest.json")
    pools, ours_keys, eligible_count = group_script.group_pools(root, run_manifest)

    if args.reports_only:
        metrics_by_seed = pd.read_csv(output_dir / "test_metrics_by_config_seed.csv")
        summary = test_summary(metrics_by_seed)
        _, table_frames = make_results(pools, summary, output_dir)
        report_path = root / REPORT_NAME
        report_path.write_text(
            make_report(root, output_dir, pools, table_frames, eligible_count, ours_keys), encoding="utf-8"
        )
        manifest_path = output_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = group_script.read_json(manifest_path)
            manifest["single_markdown_report"] = str(report_path)
            manifest["reports_in_this_run"] = [str(report_path)]
            group_script.write_json(manifest_path, manifest)
        print(json.dumps({"status": "report_refreshed", "report": str(report_path)}, ensure_ascii=False))
        return

    top80_by_group = {key: frame.head(80).copy() for key, frame in pools.items()}
    top80_union = pd.concat(top80_by_group.values(), ignore_index=True).drop_duplicates("config_id", keep="first")
    selected_ids = top80_union["config_id"].astype(str).tolist()
    top80_union.to_csv(output_dir / "unique_validation_top80_configs.csv", index=False, encoding="utf-8-sig")
    for key, frame in top80_by_group.items():
        frame.to_csv(output_dir / f"{key}_validation_top80.csv", index=False, encoding="utf-8-sig")

    validation_path = root / "validation_cv_all_configurations.csv"
    metrics_by_seed, labels, predictions, config_ids = load_cached_test(
        root, output_dir, top80_union, EVALUATOR.sha256(validation_path)
    )
    metrics_by_seed.to_csv(output_dir / "test_metrics_by_config_seed.csv", index=False, encoding="utf-8-sig")
    summary = test_summary(metrics_by_seed)
    summary.to_csv(output_dir / "test_mean_sd_by_config.csv", index=False, encoding="utf-8-sig")
    _, table_frames = make_results(pools, summary, output_dir)
    displayed = pd.concat(table_frames.values(), ignore_index=True)
    displayed.to_csv(output_dir / "displayed_test_top5_by_group.csv", index=False, encoding="utf-8-sig")
    cm_count = make_gallery(output_dir, displayed, labels, predictions, config_ids)

    report_path = root / REPORT_NAME
    report_path.write_text(
        make_report(root, output_dir, pools, table_frames, eligible_count, ours_keys), encoding="utf-8"
    )
    manifest = {
        "status": "complete",
        "validation_csv_sha256": EVALUATOR.sha256(validation_path),
        "eligible_configurations": eligible_count,
        "excluded_methods": sorted(group_script.EXCLUDED_METHODS),
        "excluded_candidate_keys": sorted(group_script.EXCLUDED_CANDIDATES),
        "group_eligible_counts": {key: len(frame) for key, frame in pools.items()},
        "top_n_per_group": 80,
        "test_top_n_displayed_per_group": 5,
        "selection": "Independent validation Accuracy Top-80 per group, with the existing overlapping group definitions; show only test Accuracy Top-5 from each fixed Top-80.",
        "validation_rank_columns": "Global over all eligible configurations; group-local rank is used only to select each group's Top-80.",
        "unique_configs_evaluated": len(top80_union),
        "test_config_seed_results_reused": len(metrics_by_seed),
        "candidate_checkpoint_inferences": 0,
        "displayed_rows": len(displayed),
        "unique_confusion_matrices": cm_count,
        "single_markdown_report": str(report_path),
        "reports_in_this_run": [str(report_path)],
    }
    write_json(output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()

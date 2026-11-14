"""Write fixed validation-Top-40 and Top-200 ensemble reports.

The candidate pool is filtered once, ranked once by repeated grouped-CV
validation Accuracy, and split into five disjoint family slices only after the
global Top-40/Top-200 lists are frozen. Test ranks are descriptive within the
fixed lists and do not select configurations.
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
from threadpoolctl import threadpool_limits

SCRIPT_DIR = Path(__file__).resolve().parent
EVALUATOR_PATH = SCRIPT_DIR / "evaluate_top360_then_rank_test.py"
SPEC = importlib.util.spec_from_file_location("top360_evaluator", EVALUATOR_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Cannot load existing ensemble evaluator: {EVALUATOR_PATH}")
evaluator = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = evaluator
SPEC.loader.exec_module(evaluator)

SEEDS = evaluator.SEEDS
METRIC_FIELDS = evaluator.METRIC_FIELDS
EXCLUDED_CANDIDATES = {
    "3dino_densebus_concat",
    "3dino_densebus_weighted_sum",
    "3dino_densebus_concat_davpt",
}
METHODS_TO_EXCLUDE = {"single_model", "weighted_soft_per_class"}
OUTPUT_DIR_NAME = "fixed_validation_top40_top200_20261113"
FAMILY_TABLES = (
    ("fft_only", "FFT-only"),
    ("peft_without_ours", "PEFT-only w/o Ours"),
    ("peft_with_ours", "PEFT-only w/ Ours"),
    ("hybrid_without_ours", "Hybrid w/o Ours"),
    ("hybrid_with_ours", "Hybrid w/ Ours"),
)


def parse_members(value: Any) -> list[str]:
    return list(ast.literal_eval(value)) if isinstance(value, str) else list(value)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def classify_family(stage: str, members: list[str], ours_keys: set[str]) -> str:
    has_ours = bool(set(members) & ours_keys)
    if stage == "Full-FT-only":
        if has_ours:
            raise RuntimeError("Full-FT-only config unexpectedly contains an Ours candidate")
        return "fft_only"
    if stage == "PEFT/Ours-only":
        return "peft_with_ours" if has_ours else "peft_without_ours"
    if stage == "Hybrid":
        return "hybrid_with_ours" if has_ours else "hybrid_without_ours"
    raise RuntimeError(f"Unknown ensemble stage: {stage}")


def select_fixed_pools(root: Path, run_manifest: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, set[str]]:
    frame = pd.read_csv(root / "validation_cv_all_configurations.csv")
    if len(frame) != 36_759 or frame["config_id"].nunique() != 36_759:
        raise RuntimeError("Expected the complete 36,759-config validation table")
    families = run_manifest.get("candidate_families", {})
    ours_keys = {key for key, family in families.items() if family == "ours"}
    if not ours_keys:
        raise RuntimeError("run_manifest.json does not declare candidate families")

    member_sets = frame["members"].map(lambda value: set(parse_members(value)))
    eligible_mask = (
        ~frame["method"].isin(METHODS_TO_EXCLUDE)
        & ~member_sets.map(lambda members: not EXCLUDED_CANDIDATES.isdisjoint(members))
    )
    eligible = frame.loc[eligible_mask].copy()
    ordered = evaluator.ranked(eligible, "accuracy")
    qwk_order = evaluator.ranked(eligible, "kappa")
    acc_rank = {str(cid): rank for rank, cid in enumerate(ordered["config_id"].astype(str), 1)}
    qwk_rank = {str(cid): rank for rank, cid in enumerate(qwk_order["config_id"].astype(str), 1)}
    ordered.insert(0, "val_accuracy_rank", [acc_rank[str(cid)] for cid in ordered["config_id"]])
    ordered.insert(1, "val_kappa_rank", [qwk_rank[str(cid)] for cid in ordered["config_id"]])
    ordered["family_table"] = [
        classify_family(str(row.stage), parse_members(row.members), ours_keys)
        for row in ordered.itertuples(index=False)
    ]
    if len(ordered) != 4_016:
        raise RuntimeError(f"Expected 4,016 eligible non-single, non-weighted-per-class configs; found {len(ordered)}")
    return ordered.head(40).copy(), ordered.head(200).copy(), ours_keys


def load_and_reuse_test(
    root: Path,
    out: Path,
    top200: pd.DataFrame,
    validation_sha: str,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    reuse_dir = root / "top360_refined_no_ours_test_evaluation_20261113"
    current_configs = {str(row["config_id"]): row for row in top200.to_dict(orient="records")}
    reusable = evaluator.load_reusable_test_run(reuse_dir, validation_sha, current_configs)
    if reusable is None:
        raise RuntimeError(f"No completed test result set available for reuse at {reuse_dir}")
    reusable_metrics, previous_row_index, previous_predictions = reusable
    previous_labels_path = reuse_dir / "test_labels.npy"
    if not previous_labels_path.is_file():
        raise FileNotFoundError(previous_labels_path)
    y_test = np.load(previous_labels_path).astype(np.uint8)

    expected = {(str(cid), seed) for cid in top200["config_id"].astype(str) for seed in SEEDS}
    if set(reusable_metrics) != expected:
        missing = sorted(expected - set(reusable_metrics))[:5]
        extra = sorted(set(reusable_metrics) - expected)[:5]
        raise RuntimeError(f"Reusable test cache does not cover the fixed Top-200; missing={missing}, extra={extra}")

    config_ids = top200["config_id"].astype(str).tolist()
    pred_path = out / "test_predictions_uint8.npy"
    pred_shape = (len(config_ids) * len(SEEDS), len(y_test))
    pred_mem = np.lib.format.open_memmap(pred_path, mode="w+", dtype=np.uint8, shape=pred_shape)
    metric_rows: list[dict[str, Any]] = []
    for config_index, cid in enumerate(config_ids):
        for seed_offset, seed in enumerate(SEEDS):
            source_row = previous_row_index[cid] * len(SEEDS) + seed_offset
            target_row = config_index * len(SEEDS) + seed_offset
            pred_mem[target_row] = previous_predictions[source_row]
            metric = reusable_metrics[(cid, seed)]
            metric_rows.append({
                "config_id": cid,
                "candidate_seed": seed,
                "prediction_source": "previous_test_evaluation_reused",
                **{
                    field: (None if pd.isna(metric[field]) else float(metric[field]))
                    for field in METRIC_FIELDS
                },
            })
    pred_mem.flush()
    del pred_mem
    np.save(out / "test_labels.npy", y_test)
    metrics = pd.DataFrame(metric_rows)
    return metrics, y_test, np.load(pred_path, mmap_mode="r")


def metric_summary(metrics: pd.DataFrame, top200: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cid, group in metrics.groupby("config_id", sort=False):
        row: dict[str, Any] = {"config_id": str(cid)}
        for metric in METRIC_FIELDS:
            values = group[metric].dropna().astype(float).to_numpy()
            row[f"test_{metric}_mean"] = float(values.mean()) if len(values) else None
            row[f"test_{metric}_sd_across_seeds"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        rows.append(row)
    summary = pd.DataFrame(rows).merge(top200, on="config_id", validate="one_to_one")
    acc_order = summary.sort_values(
        ["test_accuracy_mean", "test_kappa_mean", "val_accuracy_rank", "config_id"],
        ascending=[False, False, True, True], kind="mergesort",
    )
    qwk_order = summary.sort_values(
        ["test_kappa_mean", "test_accuracy_mean", "val_accuracy_rank", "config_id"],
        ascending=[False, False, True, True], kind="mergesort",
    )
    acc_ranks = {str(cid): rank for rank, cid in enumerate(acc_order["config_id"], 1)}
    qwk_ranks = {str(cid): rank for rank, cid in enumerate(qwk_order["config_id"], 1)}
    summary["test_accuracy_rank_descriptive"] = summary["config_id"].astype(str).map(acc_ranks)
    summary["test_kappa_rank_descriptive"] = summary["config_id"].astype(str).map(qwk_ranks)
    return summary


def fmt_pair(mean: Any, sd: Any, best: float | None, lower_is_better: bool = False) -> str:
    if mean is None or sd is None or pd.isna(mean) or pd.isna(sd):
        return "—"
    value = float(mean)
    result = f"{value:.4f} ± {float(sd):.4f}"
    if best is not None and np.isclose(value, best, rtol=0.0, atol=1e-12):
        return f"**{result}**"
    return result


def render_markdown(
    title: str,
    cohort_size: int,
    selected: pd.DataFrame,
    summary: pd.DataFrame,
    output_root: Path,
    out_dir: Path,
    ours_keys: set[str],
) -> str:
    merged = selected.merge(summary, on=["config_id", "method", "members", "stage", "val_accuracy_mean", "val_accuracy_sd_across_seeds", "val_kappa_mean", "val_kappa_sd_across_seeds", "val_accuracy_rank", "val_kappa_rank", "family_table"], how="left", validate="one_to_one")
    if len(merged) != cohort_size:
        raise RuntimeError(f"Expected {cohort_size} selected configs in {title}; got {len(merged)}")

    columns = [
        "Test Acc rank", "Test QWK rank", "Val Acc rank", "Val QWK rank", "Config ID", "Method", "Candidate combination",
        "Val Acc", "Val QWK", "Test Acc", "Test QWK", "Test macro AUC", "Test macro F1", "Test MAE", "Test RMSE", "Test within-one Acc",
    ]
    lines = [
        f"# Fixed validation Top-{cohort_size} ensemble results\n\n",
        f"The eligible pool has 4,016 configurations after excluding `single_model`, `weighted_soft_per_class`, and any combination containing {', '.join(f'`{x}`' for x in sorted(EXCLUDED_CANDIDATES))}. The global validation-Accuracy ranking was computed once; this file contains its first {cohort_size} entries. The five tables below are disjoint family slices of that fixed list. No ablation table reselects or reranks its own Top-N.\n\n",
        "Test Accuracy and QWK ranks are descriptive within the fixed cohort only; neither controls inclusion. No Top-QWK selection is performed. Test metrics are five-seed mean ± sample SD; candidate inference was not rerun.\n\n",
        f"Ours candidates are identified from the source manifest: {', '.join(f'`{x}`' for x in sorted(ours_keys))}. Of these, only candidates not excluded by the global filter can appear in this report.\n\n",
        f"Candidate prediction cache and confusion-matrix gallery: [{out_dir.name}]({out_dir.name}/confusion_matrix_gallery/gallery.html).\n\n",
    ]
    for family_key, family_label in FAMILY_TABLES:
        subset = merged.loc[merged["family_table"] == family_key].sort_values("val_accuracy_rank", kind="mergesort")
        lines.append(f"## {family_label} — {len(subset)} of fixed Top-{cohort_size}\n\n")
        if subset.empty:
            lines.append("No configurations from the globally fixed Top-N fall in this category.\n\n")
            continue
        best: dict[str, float] = {}
        for metric in METRIC_FIELDS:
            values = subset[f"test_{metric}_mean"].dropna().astype(float)
            if len(values):
                best[metric] = float(values.min() if metric in {"mae", "rmse"} else values.max())
        lines.append("| " + " | ".join(columns) + " |\n")
        lines.append("|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in subset.itertuples(index=False):
            cid = str(row.config_id)
            config_link = f"[{cid}]({out_dir.name}/confusion_matrix_gallery/by_config/{cid}.png)"
            members = " + ".join(parse_members(row.members))
            cells = [
                str(int(row.test_accuracy_rank_descriptive)),
                str(int(row.test_kappa_rank_descriptive)),
                str(int(row.val_accuracy_rank)),
                str(int(row.val_kappa_rank)),
                config_link,
                str(row.method),
                members,
                fmt_pair(row.val_accuracy_mean, row.val_accuracy_sd_across_seeds, None),
                fmt_pair(row.val_kappa_mean, row.val_kappa_sd_across_seeds, None),
            ]
            for metric in METRIC_FIELDS:
                cells.append(fmt_pair(
                    getattr(row, f"test_{metric}_mean"),
                    getattr(row, f"test_{metric}_sd_across_seeds"),
                    best.get(metric),
                    lower_is_better=metric in {"mae", "rmse"},
                ))
            lines.append("| " + " | ".join(cells) + " |\n")
        lines.append("\nRows remain in their global validation-Accuracy order. Bold marks the best displayed mean in this family slice (lower is better for MAE/RMSE); test ranks are descriptive only.\n\n")
    return "".join(lines)


def write_confusion_gallery(out: Path, top200: pd.DataFrame, y_test: np.ndarray, predictions: np.ndarray) -> None:
    gallery = out / "confusion_matrix_gallery"
    for config_index, row in enumerate(top200.itertuples(index=False)):
        cm_by_seed: dict[int, np.ndarray] = {}
        for seed_offset, seed in enumerate(SEEDS):
            pred = np.asarray(predictions[config_index * len(SEEDS) + seed_offset], dtype=np.int64)
            matrix = np.zeros((5, 5), dtype=np.int64)
            np.add.at(matrix, (y_test, pred), 1)
            cm_by_seed[seed] = matrix
        config = {
            "config_id": str(row.config_id),
            "method": str(row.method),
            "members": " + ".join(parse_members(row.members)),
        }
        evaluator.make_figure(config, cm_by_seed, gallery / "by_config" / f"{row.config_id}.png")
    links = [
        f"- [{row.config_id} · {row.method}](by_config/{row.config_id}.png)"
        for row in top200.itertuples(index=False)
    ]
    (gallery / "INDEX.md").write_text(
        "# Confusion matrices for fixed validation Top-200\n\n"
        "Every selected configuration is included. The Top-40 list is a prefix of this Top-200 list. "
        "Each figure shows seed-specific test count matrices for seeds 42–46.\n\n"
        + "\n".join(links) + "\n",
        encoding="utf-8",
    )
    html_rows = []
    for row in top200.itertuples(index=False):
        cid = str(row.config_id)
        html_rows.append(
            f"<figure><a href='by_config/{cid}.png'><img loading='lazy' src='by_config/{cid}.png'></a>"
            f"<figcaption>{cid} · {row.method}<br><small>{' + '.join(parse_members(row.members))}</small></figcaption></figure>"
        )
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><title>Fixed validation Top-200 confusion matrices</title>"
        "<style>body{font:15px system-ui;margin:24px;background:#f7f8fa;color:#182230}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(440px,1fr));gap:16px}"
        "figure{margin:0;padding:10px;background:white;border:1px solid #d8dee8;border-radius:8px}"
        "img{width:100%;height:auto}figcaption{line-height:1.4;overflow-wrap:anywhere}small{color:#596579}</style>"
        "</head><body><h1>Fixed validation Top-200 confusion matrices</h1><div class='grid'>"
        + "\n".join(html_rows) + "</div></body></html>"
    )
    (gallery / "gallery.html").write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("output/local_ensemble_full_12_candidate_reduced_cpu_20261111"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--reports-only", action="store_true", help="Regenerate the two Markdown reports from saved CSVs without rerunning evaluation or figures")
    args = parser.parse_args()
    root = args.root.resolve()
    out = (args.out or root / OUTPUT_DIR_NAME).resolve()
    out.mkdir(parents=True, exist_ok=True)

    run_manifest = read_json(root / "run_manifest.json")
    validation_path = root / "validation_cv_all_configurations.csv"
    if args.reports_only:
        top40 = pd.read_csv(out / "fixed_validation_top40.csv")
        top200 = pd.read_csv(out / "fixed_validation_top200.csv")
        metrics = pd.read_csv(out / "test_metrics_by_config_seed.csv")
        ours_keys = {key for key, family in run_manifest.get("candidate_families", {}).items() if family == "ours"}
        summary200 = metric_summary(metrics, top200)
        top40_ids = set(top40["config_id"].astype(str))
        metrics40 = metrics.loc[metrics["config_id"].astype(str).isin(top40_ids)]
        summary40 = metric_summary(metrics40, top40)
        (root / "ENSEMBLE_FIXED_TOP40_RESULTS.md").write_text(
            render_markdown("Top-40", 40, top40, summary40, root, out, ours_keys), encoding="utf-8"
        )
        (root / "ENSEMBLE_FIXED_TOP200_RESULTS.md").write_text(
            render_markdown("Top-200", 200, top200, summary200, root, out, ours_keys), encoding="utf-8"
        )
        print(json.dumps({"status": "reports_refreshed", "top40": 40, "top200": 200}, ensure_ascii=False))
        return

    top40, top200, ours_keys = select_fixed_pools(root, run_manifest)
    top40.to_csv(out / "fixed_validation_top40.csv", index=False, encoding="utf-8-sig")
    top200.to_csv(out / "fixed_validation_top200.csv", index=False, encoding="utf-8-sig")

    metrics, y_test, predictions = load_and_reuse_test(root, out, top200, evaluator.sha256(validation_path))
    summary = metric_summary(metrics, top200)
    top40_ids = set(top40["config_id"].astype(str))
    metrics40 = metrics.loc[metrics["config_id"].astype(str).isin(top40_ids)]
    summary40 = metric_summary(metrics40, top40)
    metrics.to_csv(out / "test_metrics_by_config_seed.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out / "test_mean_sd_by_config.csv", index=False, encoding="utf-8-sig")
    write_confusion_gallery(out, top200, y_test, predictions)

    files = {
        40: root / "ENSEMBLE_FIXED_TOP40_RESULTS.md",
        200: root / "ENSEMBLE_FIXED_TOP200_RESULTS.md",
    }
    files[40].write_text(render_markdown("Top-40", 40, top40, summary40, root, out, ours_keys), encoding="utf-8")
    files[200].write_text(render_markdown("Top-200", 200, top200, summary, root, out, ours_keys), encoding="utf-8")

    eligible_count = 4_016
    report = {
        "status": "complete",
        "validation_csv_sha256": evaluator.sha256(validation_path),
        "eligible_configurations": eligible_count,
        "filters": {
            "excluded_methods": sorted(METHODS_TO_EXCLUDE),
            "excluded_candidate_keys": sorted(EXCLUDED_CANDIDATES),
        },
        "selection": "One global validation Accuracy ranking; Top-40 is the prefix of Top-200. Family tables are disjoint slices and do not reselect.",
        "validation_tie_break": "val_accuracy_mean desc; val_kappa_mean desc; val_auc_macro_mean desc; val_f1_macro_mean desc; config_id asc",
        "test_config_seed_results_reused": len(metrics),
        "candidate_checkpoint_inferences": 0,
        "families": {label: int((top200["family_table"] == key).sum()) for key, label in FAMILY_TABLES},
        "reports": {str(k): str(v) for k, v in files.items()},
        "confusion_matrices": len(list((out / "confusion_matrix_gallery" / "by_config").glob("*.png"))),
    }
    write_json(out / "manifest.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

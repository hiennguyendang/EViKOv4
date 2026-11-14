"""Add learned candidate weights to the current Top-80 report and make a
weighted-soft-only validation-Top-80-per-group report.

Weights are refit on the validation probability caches separately for seeds
42–46, then summarized as mean ± sample SD. Test predictions/metrics are reused
from the completed ensemble cache; no candidate checkpoint inference runs.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
GROUP_TOP80_SCRIPT = SCRIPT_DIR / "evaluate_group_top80_single_report.py"
SPEC = importlib.util.spec_from_file_location("group_top80", GROUP_TOP80_SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Cannot import group selection code from {GROUP_TOP80_SCRIPT}")
group = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = group
SPEC.loader.exec_module(group)

gallery = group.EVALUATOR
SEEDS = tuple(gallery.SEEDS)
METRICS = tuple(gallery.METRIC_FIELDS)
GROUPS = tuple(group.GROUPS)
WEIGHTED_REPORT = "ENSEMBLE_WEIGHTED_SOFT_TOP80_PER_GROUP_RESULTS.md"
OUTPUT_DIR_NAME = "weighted_soft_top80_per_group_20261113"


def parse_list(value: Any) -> list[Any]:
    return list(ast.literal_eval(value)) if isinstance(value, str) else list(value)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def select_weighted_pools(pools: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return {
        key: frame.loc[frame["method"].eq("weighted_soft")].copy().reset_index(drop=True)
        for key, frame in pools.items()
    }


def candidate_weight_summary(
    root: Path,
    run_manifest: dict[str, Any],
    configs: dict[str, dict[str, Any]],
) -> dict[str, dict[str, tuple[float, float]]]:
    candidate_keys = list(run_manifest["candidate_models"])
    candidate_index = {key: index for index, key in enumerate(candidate_keys)}
    cache_module_path = SCRIPT_DIR / "generate_confusion_matrix_gallery.py"
    cache_spec = importlib.util.spec_from_file_location("ensemble_gallery_cache", cache_module_path)
    if cache_spec is None or cache_spec.loader is None:
        raise RuntimeError(f"Cannot import prediction cache loader from {cache_module_path}")
    cache_module = importlib.util.module_from_spec(cache_spec)
    sys.modules[cache_spec.name] = cache_module
    cache_spec.loader.exec_module(cache_module)
    cache = cache_module.Cache(root, candidate_keys)

    weights_by_config: dict[str, dict[str, tuple[float, float]]] = {}
    for config_id, config in configs.items():
        names = parse_list(config["members"])
        indices = [candidate_index[name] for name in names]
        seed_weights = []
        for seed in SEEDS:
            first = cache.get("validation", seed, indices[0])
            labels = first["labels"].astype(np.int64, copy=False)
            probs = np.stack(
                [cache.get("validation", seed, index)["probs"].astype(np.float64, copy=False) for index in indices],
                axis=1,
            )
            seed_weights.append(cache_module.fit_weighted_soft(labels, probs))
        matrix = np.stack(seed_weights, axis=0)
        weights_by_config[config_id] = {
            name: (
                float(matrix[:, index].mean()),
                float(matrix[:, index].std(ddof=1)) if len(SEEDS) > 1 else 0.0,
            )
            for index, name in enumerate(names)
        }
    return weights_by_config


def weighted_members_text(members: list[str], weights: dict[str, tuple[float, float]]) -> str:
    return " + ".join(
        f"{name} (w={weights[name][0]:.3f}±{weights[name][1]:.3f})"
        for name in members
    )


def update_current_report(report: Path, weights: dict[str, dict[str, tuple[float, float]]]) -> int:
    report_text = report.read_text(encoding="utf-8")
    report_text = report_text.replace(
        "Test metrics are five-seed mean ± sample SD. No candidate checkpoint inference was run; existing test predictions were reused.",
        "Test metrics are five-seed mean ± sample SD. For `weighted_soft` rows, each candidate weight is fit on validation separately per seed and displayed as mean ± sample SD across seeds. No candidate checkpoint inference was run; existing test predictions were reused.",
    )
    lines = report_text.splitlines(keepends=True)
    count = 0
    for index, line in enumerate(lines):
        if not line.startswith("|") or "| weighted_soft |" not in line:
            continue
        match = re.search(r"\[([0-9a-f]{16})\]\(", line)
        if not match:
            raise RuntimeError(f"Cannot find config ID on weighted_soft row {index + 1}")
        config_id = match.group(1)
        parts = line.rstrip("\r\n").split(" | ")
        # Markdown row split starts with the leading pipe attached to the group cell.
        # Cells: group, test-rank, global-acc-rank, global-qwk-rank, config, method, members, ...
        if len(parts) < 10 or parts[5] != "weighted_soft":
            raise RuntimeError(f"Unexpected report columns on weighted_soft row {index + 1}: {parts}")
        if config_id not in weights:
            raise KeyError(f"Missing learned candidate weights for displayed config {config_id}")
        members = [candidate for candidate in weights[config_id]]
        parts[6] = weighted_members_text(members, weights[config_id])
        lines[index] = " | ".join(parts) + ("\n" if line.endswith("\n") else "")
        count += 1
    report.write_text("".join(lines), encoding="utf-8")
    return count


def summarize_test_metrics(root: Path, config_ids: set[str]) -> pd.DataFrame:
    source = root / "top360_refined_no_ours_test_evaluation_20261113" / "test_metrics_by_config_seed.csv"
    frame = pd.read_csv(source)
    frame = frame.loc[frame["config_id"].astype(str).isin(config_ids)].copy()
    counts = frame.groupby("config_id")["candidate_seed"].nunique()
    missing = sorted(config_ids - set(frame["config_id"].astype(str)))
    if missing or (counts != len(SEEDS)).any():
        raise RuntimeError(f"Test metrics missing configs/seeds; missing={missing[:8]}, bad_counts={counts[counts != len(SEEDS)].to_dict()}")
    rows = []
    for config_id, group_frame in frame.groupby("config_id", sort=False):
        row: dict[str, Any] = {"config_id": str(config_id)}
        for metric in METRICS:
            values = group_frame[metric].dropna().astype(float).to_numpy()
            row[f"test_{metric}_mean"] = float(values.mean()) if len(values) else None
            row[f"test_{metric}_sd_across_seeds"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def fmt_pair(mean: Any, sd: Any, best: float | None = None, lower_is_better: bool = False) -> str:
    if mean is None or pd.isna(mean):
        return "—"
    result = f"{float(mean):.4f} ± {float(sd):.4f}"
    if best is not None and np.isclose(float(mean), best, rtol=0.0, atol=1e-12):
        return f"**{result}**"
    return result


def make_weighted_report(
    pools: dict[str, pd.DataFrame],
    weight_map: dict[str, dict[str, tuple[float, float]]],
    test_metrics: pd.DataFrame,
    root: Path,
    output_dir: Path,
) -> tuple[str, pd.DataFrame]:
    table_frames: dict[str, pd.DataFrame] = {}
    selected_configs: dict[str, dict[str, Any]] = {}
    for group_key, _ in GROUPS:
        candidates = pools[group_key].head(80).copy()
        candidates = candidates.merge(test_metrics, on="config_id", how="left", validate="one_to_one")
        if candidates[["test_accuracy_mean", "test_kappa_mean"]].isna().any().any():
            raise RuntimeError(f"Missing cached test metrics for weighted-soft group {group_key}")
        candidates["candidate_combination_with_weights"] = [
            weighted_members_text(parse_list(row.members), weight_map[str(row.config_id)])
            for row in candidates.itertuples(index=False)
        ]
        candidates.to_csv(output_dir / f"{group_key}_weighted_soft_validation_top80_test_metrics.csv", index=False, encoding="utf-8-sig")
        chosen = candidates.sort_values(
            ["test_accuracy_mean", "test_kappa_mean", "global_val_accuracy_rank", "config_id"],
            ascending=[False, False, True, True], kind="mergesort",
        ).head(5).copy()
        chosen.insert(0, "test_accuracy_rank_in_weighted_top80", np.arange(1, len(chosen) + 1))
        table_frames[group_key] = chosen
        for row in candidates.to_dict(orient="records"):
            selected_configs[str(row["config_id"])] = row

    lines = [
        "# Weighted-soft ensemble results: validation Top-80 per group, test Top-5 Accuracy\n\n",
        "This report considers only the `weighted_soft` method across the full eligible validation pool. It keeps the same exclusions and overlapping group definitions as the main report: `single_model`, `weighted_soft_per_class`, and combinations containing `3dino_densebus_concat`, `3dino_densebus_weighted_sum`, or `3dino_densebus_concat_davpt` are excluded. Within each group, weighted-soft configurations are ranked by validation Accuracy; up to 80 are selected, then the five highest mean test-Accuracy configs are shown.\n\n",
        "Val Acc and Val QWK ranks are global over the full 4,016-config eligible pool. The candidate weight shown beside each member is learned on validation separately for seeds 42–46 and displayed as mean ± sample SD. Test metrics also show five-seed mean ± sample SD. No checkpoint inference was run; saved candidate prediction caches were used.\n\n",
        f"Confusion matrices for displayed configs: [{output_dir.name} gallery]({output_dir.name}/confusion_matrix_gallery/gallery.html).\n\n",
    ]
    headers = [
        "Group", "Test Acc rank", "Global Val Acc rank", "Global Val QWK rank", "Config ID", "Candidate combination (validation weights)",
        "Val Acc", "Val QWK", "Test Acc", "Test QWK", "Test macro AUC", "Test macro F1", "Test MAE", "Test RMSE", "Test within-one Acc",
    ]
    lines.append("| " + " | ".join(headers) + " |\n")
    lines.append("|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    displayed_rows = []
    for group_key, label in GROUPS:
        chosen = table_frames[group_key]
        best = {}
        for metric in METRICS:
            values = chosen[f"test_{metric}_mean"].dropna().astype(float)
            if len(values):
                best[metric] = float(values.min() if metric in {"mae", "rmse"} else values.max())
        for row in chosen.itertuples(index=False):
            cid = str(row.config_id)
            displayed_rows.append(row._asdict())
            cells = [
                f"{label} (weighted-soft pool n={len(pools[group_key])})",
                str(int(row.test_accuracy_rank_in_weighted_top80)),
                str(int(row.global_val_accuracy_rank)),
                str(int(row.global_val_kappa_rank)),
                f"[{cid}]({output_dir.name}/confusion_matrix_gallery/by_config/{cid}.png)",
                str(row.candidate_combination_with_weights),
                fmt_pair(row.val_accuracy_mean, row.val_accuracy_sd_across_seeds),
                fmt_pair(row.val_kappa_mean, row.val_kappa_sd_across_seeds),
            ]
            for metric in METRICS:
                cells.append(fmt_pair(
                    getattr(row, f"test_{metric}_mean"),
                    getattr(row, f"test_{metric}_sd_across_seeds"),
                    best.get(metric),
                ))
            lines.append("| " + " | ".join(cells) + " |\n")
    lines.append("\nThere are five test-ranked rows per group. Group pools intentionally overlap. Bold marks the best test mean in that group (lower is better for MAE/RMSE).\n")
    return "".join(lines), pd.DataFrame(displayed_rows)


def make_gallery(output_dir: Path, display: pd.DataFrame, root: Path) -> int:
    source = root / "top360_refined_no_ours_test_evaluation_20261113"
    row_index = {str(cid): index for index, cid in enumerate(read_json(source / "prediction_row_index.json")["config_ids"])}
    prediction = np.load(source / "test_predictions_uint8.npy", mmap_mode="r")
    labels = np.load(source / "test_labels.npy").astype(np.int64)
    gallery_root = output_dir / "confusion_matrix_gallery"
    image_dir = gallery_root / "by_config"
    unique = display.drop_duplicates("config_id")
    for row in unique.itertuples(index=False):
        cid = str(row.config_id)
        if cid not in row_index:
            raise KeyError(f"No saved test prediction rows for displayed config {cid}")
        matrices = {}
        for offset, seed in enumerate(SEEDS):
            pred = np.asarray(prediction[row_index[cid] * len(SEEDS) + offset], dtype=np.int64)
            matrix = np.zeros((5, 5), dtype=np.int64)
            np.add.at(matrix, (labels, pred), 1)
            matrices[seed] = matrix
        gallery.make_figure(
            {"config_id": cid, "method": "weighted_soft", "members": str(row.candidate_combination_with_weights)},
            matrices,
            image_dir / f"{cid}.png",
        )
    gallery_root.mkdir(parents=True, exist_ok=True)
    (gallery_root / "INDEX.md").write_text(
        "# Weighted-soft test Top-5 confusion matrices\n\n"
        "Unique configs shown in the weighted-soft-only Top-80-per-group report.\n\n"
        + "\n".join(f"- [{row.config_id}](by_config/{row.config_id}.png)" for row in unique.sort_values("config_id").itertuples(index=False))
        + "\n",
        encoding="utf-8",
    )
    figures = []
    for row in unique.sort_values("config_id").itertuples(index=False):
        cid = str(row.config_id)
        figures.append(
            f"<figure><a href='by_config/{cid}.png'><img loading='lazy' src='by_config/{cid}.png'></a>"
            f"<figcaption>{cid}<br><small>{row.candidate_combination_with_weights}</small></figcaption></figure>"
        )
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><title>Weighted-soft confusion matrices</title>"
        "<style>body{font:15px system-ui;margin:24px;background:#f7f8fa;color:#182230}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(440px,1fr));gap:16px}"
        "figure{margin:0;padding:10px;background:white;border:1px solid #d8dee8;border-radius:8px}"
        "img{width:100%;height:auto}figcaption{line-height:1.4;overflow-wrap:anywhere}small{color:#596579}</style>"
        "</head><body><h1>Weighted-soft test Top-5 confusion matrices</h1><div class='grid'>"
        + "\n".join(figures) + "</div></body></html>"
    )
    (gallery_root / "gallery.html").write_text(html, encoding="utf-8")
    return int(unique["config_id"].astype(str).nunique())


def main() -> None:
    root = Path("output/local_ensemble_full_12_candidate_reduced_cpu_20261111").resolve()
    main_report = root / group.REPORT_NAME
    weighted_report = root / WEIGHTED_REPORT
    output_dir = root / OUTPUT_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    run_manifest = read_json(root / "run_manifest.json")
    all_pools, ours_keys, eligible_count = group.group_script.group_pools(root, run_manifest)
    weighted_pools = select_weighted_pools(all_pools)
    group_counts = {key: len(frame) for key, frame in weighted_pools.items()}
    weighted_top80 = {key: frame.head(80).copy() for key, frame in weighted_pools.items()}
    union = pd.concat(weighted_top80.values(), ignore_index=True).drop_duplicates("config_id", keep="first")
    union_ids = set(union["config_id"].astype(str))

    current_display = pd.read_csv(root / group.OUT_DIR_NAME / "displayed_test_top5_by_group.csv")
    current_weighted_ids = set(current_display.loc[current_display["method"].eq("weighted_soft"), "config_id"].astype(str))
    weights_configs = current_display.loc[current_display["method"].eq("weighted_soft")].drop_duplicates("config_id")
    weighted_top_rows = pd.concat(weighted_top80.values(), ignore_index=True).drop_duplicates("config_id")
    configs_to_weight = pd.concat([weights_configs, weighted_top_rows], ignore_index=True).drop_duplicates("config_id")
    configs = {str(row["config_id"]): row for row in configs_to_weight.to_dict(orient="records")}
    weights = candidate_weight_summary(root, run_manifest, configs)

    current_weighted_rows = update_current_report(main_report, weights)
    weighted_metrics = summarize_test_metrics(root, union_ids)
    weighted_markdown, weighted_display = make_weighted_report(
        weighted_pools, weights, weighted_metrics, root, output_dir
    )
    weighted_report.write_text(weighted_markdown, encoding="utf-8")

    weight_rows = []
    for config_id, members in weights.items():
        for candidate, (mean, sd) in members.items():
            weight_rows.append({"config_id": config_id, "candidate": candidate, "weight_mean_across_seeds": mean, "weight_sd_across_seeds": sd})
    pd.DataFrame(weight_rows).to_csv(output_dir / "weighted_soft_candidate_weights.csv", index=False, encoding="utf-8-sig")
    weight_report_rows = weighted_display.to_dict(orient="records")
    pd.DataFrame(weight_report_rows).to_csv(output_dir / "weighted_soft_displayed_test_top5.csv", index=False, encoding="utf-8-sig")
    cm_count = make_gallery(output_dir, weighted_display, root)

    eligible = pd.read_csv(root / "validation_cv_all_configurations.csv")
    member_sets = eligible["members"].map(lambda value: set(parse_list(value)))
    excluded = set(group.group_script.EXCLUDED_CANDIDATES)
    mask = (
        ~eligible["method"].isin(group.group_script.EXCLUDED_METHODS)
        & ~member_sets.map(lambda members: not excluded.isdisjoint(members))
    )
    global_order = gallery.ranked(eligible.loc[mask], "accuracy")
    top5_val = global_order.head(5)[["config_id", "val_accuracy_mean", "val_kappa_mean", "method", "members"]]
    top5_val.to_csv(output_dir / "global_validation_top5.csv", index=False, encoding="utf-8-sig")

    weight_manifest = {
        "status": "complete",
        "eligible_global_validation_configs": int(mask.sum()),
        "global_validation_top5_config_ids": top5_val["config_id"].astype(str).tolist(),
        "weighted_soft_eligible_counts_by_group": group_counts,
        "weighted_soft_top80_union_configs": len(union_ids),
        "weighted_soft_test_predictions_reused": len(union_ids) * len(SEEDS),
        "current_report_weighted_soft_rows_updated": current_weighted_rows,
        "weight_fit": "Cross-entropy constrained simplex weights fit independently on full validation probability cache for each candidate seed; displayed mean ± sample SD across seeds 42–46.",
        "new_weighted_soft_report": str(weighted_report),
        "weighted_soft_report_rows": int(len(weighted_display)),
        "weighted_soft_confusion_matrices": cm_count,
        "candidate_checkpoint_inferences": 0,
    }
    write_json(output_dir / "manifest.json", weight_manifest)
    print(json.dumps({
        **weight_manifest,
        "global_validation_top5": top5_val.to_dict(orient="records"),
        "weighted_soft_test_top5_by_group": {
            key: frame[["config_id", "test_accuracy_mean", "test_kappa_mean"]].to_dict(orient="records")
            for key, frame in weighted_display.groupby("group_key", sort=False)
        },
    }, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()

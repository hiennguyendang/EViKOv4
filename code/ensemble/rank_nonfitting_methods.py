"""Rank only ensemble methods that do not fit weights or a meta-learner."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

import pandas as pd

from render_test_result_tables import METHOD_LABELS, MODEL_LABELS


NO_FIT_METHODS = {"single_model", "hard_vote", "soft_mean", "soft_median"}
CONCAT_CANDIDATES = {"3dino_densebus_concat", "3dino_densebus_concat_davpt"}
TOP_N = 10


def parse_members(value: Any) -> list[str]:
    parsed = ast.literal_eval(value) if isinstance(value, str) else value
    if not isinstance(parsed, (list, tuple)) or not all(isinstance(x, str) for x in parsed):
        raise ValueError(f"Malformed members field: {value!r}")
    return list(parsed)


def score_table(frame: pd.DataFrame, metric: str, group_name: str) -> pd.DataFrame:
    tie_metric = "val_kappa_mean" if metric == "val_accuracy_mean" else "val_accuracy_mean"
    return frame.sort_values(
        [metric, tie_metric, "val_auc_macro_mean", "val_f1_macro_mean", "config_id"],
        ascending=[False, False, False, False, True],
        kind="mergesort",
    ).head(TOP_N).assign(
        rank=range(1, min(TOP_N, len(frame)) + 1),
        ranking_group=group_name,
    )


def write_group_csv(frame: pd.DataFrame, path: Path) -> None:
    columns = [
        "rank", "config_id", "method", "members", "n_members", "stage",
        "val_accuracy_mean", "val_accuracy_sd_across_seeds",
        "val_kappa_mean", "val_kappa_sd_across_seeds",
        "val_auc_macro_mean", "val_f1_macro_mean",
    ]
    frame[columns].to_csv(path, index=False)


def fmt_mean_sd(row: pd.Series, metric: str) -> str:
    return f"{float(row[f'{metric}_mean']):.4f} ± {float(row[f'{metric}_sd_across_seeds']):.4f}"


def render_rank_table(frame: pd.DataFrame, metric: str) -> list[str]:
    lines = [
        "| Rank | Config ID | Method | Candidate combination | Val Accuracy (mean ± SD) | Val QWK (mean ± SD) |",
        "|---:|---|---|---|---:|---:|",
    ]
    for _, row in frame.iterrows():
        members = parse_members(row["members"])
        labels = " + ".join(MODEL_LABELS.get(key, key) for key in members)
        method = METHOD_LABELS.get(str(row["method"]), str(row["method"]))
        lines.append(
            f"| {int(row['rank'])} | {row['config_id']} | {method} | {labels} | "
            f"{fmt_mean_sd(row, 'val_accuracy')} | {fmt_mean_sd(row, 'val_kappa')} |"
        )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    source = run_dir / "validation_cv_all_configurations.csv"
    if not source.is_file():
        raise FileNotFoundError(f"Missing completed validation ranking source: {source}")
    output_dir = args.output_dir.resolve() if args.output_dir else run_dir / "nonfitting_method_ranking"
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_outputs = [
        output_dir / "with_densebus_concat_top10_accuracy.csv",
        output_dir / "with_densebus_concat_top10_qwk.csv",
        output_dir / "without_densebus_concat_top10_accuracy.csv",
        output_dir / "without_densebus_concat_top10_qwk.csv",
        output_dir / "NONTRAINED_ENSEMBLE_RANKING.md",
        output_dir / "ranking_manifest.json",
    ]
    existing = [str(path) for path in expected_outputs if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing ranking outputs: {existing}")

    all_results = pd.read_csv(source)
    if len(all_results) != 36_759 or all_results["config_id"].nunique() != 36_759:
        raise RuntimeError("The exhaustive source must contain 36,759 unique configuration IDs")
    nonfitting = all_results.loc[all_results["method"].isin(NO_FIT_METHODS)].copy()
    nonfitting["member_keys"] = nonfitting["members"].map(parse_members)
    has_concat = nonfitting["member_keys"].map(lambda keys: not CONCAT_CANDIDATES.isdisjoint(keys))
    groups = {
        "with_densebus_concat": nonfitting.loc[has_concat].copy(),
        "without_densebus_concat": nonfitting.loc[~has_concat].copy(),
    }
    total_counts = {name: int(len(frame)) for name, frame in groups.items()}
    if sum(total_counts.values()) != len(nonfitting):
        raise RuntimeError("Concat-present and concat-absent groups do not partition the non-fitting rows")
    if any(
        ((not CONCAT_CANDIDATES.isdisjoint(keys)) != (name == "with_densebus_concat"))
        for name, frame in groups.items()
        for keys in frame["member_keys"]
    ):
        raise RuntimeError("A configuration is assigned to the wrong DenseBus Concat group")

    markdown = [
        "# Non-fitting ensemble methods: validation ranking",
        "",
        "This is a ranking-only analysis of the completed validation CV results. It does not fit ensemble weights or a meta-learner and does not run test evaluation.",
        "",
        "Included methods: single-model inference, hard vote, soft mean, and soft median. Weighted soft methods are excluded because they fit weights on training folds; logistic regression, MLP, decision tree, and random forest are excluded because they fit a meta-learner.",
        "",
        "DenseBus Concat is treated as the candidate family containing either `3dino_densebus_concat` or `3dino_densebus_concat_davpt`. The two groups are disjoint.",
        "",
        "The tables rank mean patient-grouped repeated four-fold CV Accuracy or QWK across seeds 42–46. Ties are resolved by the other primary metric, macro AUC, macro F1, then config ID.",
        "",
        "For two-member ensembles, elementwise soft median equals soft mean; both method rows are retained as separately labeled protocol entries.",
        "",
    ]
    manifest: dict[str, Any] = {
        "analysis": "rank existing CV rows for methods without fitted ensemble parameters",
        "source_validation_table": str(source),
        "source_validation_table_sha256": __import__("hashlib").sha256(source.read_bytes()).hexdigest(),
        "included_methods": sorted(NO_FIT_METHODS),
        "excluded_methods": sorted(set(all_results["method"].unique()) - NO_FIT_METHODS),
        "densebus_concat_family": sorted(CONCAT_CANDIDATES),
        "group_counts": total_counts,
        "all_nonfitting_configuration_count": int(len(nonfitting)),
        "cv_seeds": [42, 43, 44, 45, 46],
        "cv_folds": 4,
        "cv_repeats": 5,
        "test_evaluation_run": False,
        "new_training_or_meta_fit": False,
        "top_n_per_metric_per_group": TOP_N,
        "test_metrics_used_for_ranking": False,
    }

    for group_name, frame in groups.items():
        acc = score_table(frame, "val_accuracy_mean", group_name)
        qwk = score_table(frame, "val_kappa_mean", group_name)
        write_group_csv(acc, output_dir / f"{group_name}_top10_accuracy.csv")
        write_group_csv(qwk, output_dir / f"{group_name}_top10_qwk.csv")
        title = "With either DenseBus Concat candidate" if group_name == "with_densebus_concat" else "Without both DenseBus Concat candidates"
        markdown.extend([
            f"## {title}",
            "",
            f"Eligible configurations: **{len(frame):,}**.",
            "",
            "### Top 10 by validation Accuracy",
            "",
            *render_rank_table(acc, "val_accuracy_mean"),
            "",
            "### Top 10 by validation QWK",
            "",
            *render_rank_table(qwk, "val_kappa_mean"),
            "",
        ])
        manifest[f"{group_name}_top10_accuracy_ids"] = acc["config_id"].tolist()
        manifest[f"{group_name}_top10_qwk_ids"] = qwk["config_id"].tolist()

    (output_dir / "NONTRAINED_ENSEMBLE_RANKING.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8",
    )
    (output_dir / "ranking_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print(
        f"Ranking complete: included={len(nonfitting)} configs, groups={total_counts}; "
        f"output={output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()

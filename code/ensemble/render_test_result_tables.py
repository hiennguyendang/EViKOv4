"""Render separate Markdown result tables for the two completed ensemble runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


MODEL_LABELS = {
    "densenet_moco_full": "DenseNet121 MoCo full FT",
    "resnet18_moco_full": "ResNet18 MoCo full FT",
    "3dino_native_full_ft": "3DINO native full FT",
    "vitl_imagenet21k_full_ft": "ViT-L ImageNet-21k full FT",
    "3dino_adaptformer": "3DINO AdaptFormer",
    "3dino_convpass": "3DINO ConvPass",
    "3dino_dvpt": "3DINO DVPT",
    "3dino_davpt_b2_c050": "3DINO DA-VPT B2 c050",
    "3dino_densebus_concat": "3DINO DenseBus Concat",
    "3dino_densebus_weighted_sum": "3DINO DenseBus Weighted Sum",
    "3dino_densebus_concat_davpt": "3DINO DenseBus Concat + DA-VPT",
    "3dino_densebus_weighted_sum_davpt": "3DINO DenseBus Weighted Sum + DA-VPT",
}

METHOD_LABELS = {
    "single_model": "Single model",
    "hard_vote": "Hard vote",
    "soft_mean": "Soft mean",
    "soft_median": "Soft median",
    "weighted_soft": "Weighted soft",
    "weighted_soft_per_class": "Weighted soft per class",
    "logistic_c01": "Logistic (C=0.1)",
    "mlp_tiny_h4_a1": "Tiny MLP (4 units)",
    "decision_tree_d2": "Decision tree (depth 2)",
    "random_forest_64_d3": "Random forest (64 trees, depth 3)",
}

METRICS = (
    ("test_accuracy", "Test Acc"),
    ("test_kappa", "Test QWK"),
    ("test_auc_macro", "Test macro AUC"),
    ("test_f1_macro", "Test macro F1"),
    ("test_mae", "Test MAE"),
    ("test_rmse", "Test RMSE"),
    ("test_off_by_one_accuracy", "Test within-one Acc"),
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def fmt_mean_sd(row: dict[str, str], metric: str, best_value: float) -> str:
    mean = float(row[f"{metric}_mean"])
    sd = float(row[f"{metric}_sd_across_seeds"])
    if not math.isfinite(mean) or not math.isfinite(sd):
        return "—"
    formatted = f"{mean:.4f} ± {sd:.4f}"
    return f"**{formatted}**" if math.isclose(mean, best_value, rel_tol=0.0, abs_tol=1e-12) else formatted


def build_section(
    title: str,
    experiment_dir: Path,
    excluded_candidates: set[str] | None,
    relative_prefix: str,
) -> tuple[list[str], int]:
    manifest_name = "run_manifest.json" if excluded_candidates is None else "filtered_experiment_manifest.json"
    manifest = read_json(experiment_dir / manifest_name)
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Experiment is not complete: {experiment_dir} ({manifest.get('status')})")
    union = read_json(experiment_dir / "top20_union.json")
    top_accuracy = read_json(experiment_dir / "top10_by_accuracy.json")
    top_kappa = read_json(experiment_dir / "top10_by_kappa.json")
    summary_rows = read_csv_rows(experiment_dir / "test_mean_sd_by_selected_config.csv")
    per_seed_rows = read_csv_rows(experiment_dir / "test_metrics_by_config_seed.csv")

    selected_ids = union["deduplicated_config_ids"]
    if len(selected_ids) != 20 or len(set(selected_ids)) != 20:
        raise RuntimeError(f"Expected 20 unique selected configs in {experiment_dir}")
    summary_by_id = {row["config_id"]: row for row in summary_rows}
    if set(summary_by_id) != set(selected_ids):
        raise RuntimeError(f"Test summary IDs do not match the selected union in {experiment_dir}")
    if len(per_seed_rows) != 100:
        raise RuntimeError(f"Expected 100 per-seed test rows; found {len(per_seed_rows)} in {experiment_dir}")
    for config_id in selected_ids:
        seeds = {int(row["candidate_seed"]) for row in per_seed_rows if row["config_id"] == config_id}
        if seeds != {42, 43, 44, 45, 46}:
            raise RuntimeError(f"Missing test seed for {config_id}: {sorted(seeds)}")

    config_by_id = {row["config_id"]: row for row in union["configs"]}
    lower_is_better = {"test_mae", "test_rmse"}
    best_by_metric = {}
    for metric, _ in METRICS:
        means = [float(summary_by_id[cid][f"{metric}_mean"]) for cid in selected_ids]
        best_by_metric[metric] = min(means) if metric in lower_is_better else max(means)
    # JSON entries are objects, so map by ID while keeping one based ranks.
    acc_rank = {row["config_id"]: rank for rank, row in enumerate(top_accuracy["configs"], start=1)}
    qwk_rank = {row["config_id"]: rank for rank, row in enumerate(top_kappa["configs"], start=1)}

    lines = [
        f"## {title}",
        "",
        f"Selected {len(selected_ids)} unique configurations from the union of the validation Accuracy and QWK Top 10 lists.",
        "",
        "| Val Acc rank | Val QWK rank | Config ID | Method | Candidate combination | Test Acc | Test QWK | Test macro AUC | Test macro F1 | Test MAE | Test RMSE | Test within-one Acc |",
        "|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for config_id in selected_ids:
        config = config_by_id[config_id]
        test = summary_by_id[config_id]
        members = config["members"]
        if excluded_candidates and not excluded_candidates.isdisjoint(members):
            raise RuntimeError(f"Excluded candidate leaked into the filtered table: {config_id}")
        combination = " + ".join(MODEL_LABELS.get(key, key) for key in members)
        method = METHOD_LABELS.get(config["method"], config["method"])
        cells = [
            str(acc_rank.get(config_id, "—")),
            str(qwk_rank.get(config_id, "—")),
            config_id,
            method,
            combination,
            *(fmt_mean_sd(test, metric, best_by_metric[metric]) for metric, _ in METRICS),
        ]
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "Metric values are mean ± sample SD across candidate seeds 42–46. Validation ranking used the five-seed, repeated grouped four-fold CV scores. Test metrics were used only for reporting.",
        "",
        "Bold marks the best test mean in each metric column: higher is better except for MAE and RMSE, where lower is better.",
        "",
        f"Test detail: [`test_metrics_by_config_seed.csv`]({relative_prefix}test_metrics_by_config_seed.csv) · "
        f"Summary: [`test_mean_sd_by_selected_config.csv`]({relative_prefix}test_mean_sd_by_selected_config.csv)",
        "",
    ])
    return lines, len(selected_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    filtered_dir = run_dir / "no_densebus_concat_candidates"
    output = args.output.resolve() if args.output else run_dir / "ENSEMBLE_TEST_RESULTS.md"

    lines = [
        "# Ensemble test results",
        "",
        "Both experiments use the same five candidate seeds (42–46). Each table contains the deduplicated union of the validation Top 10 by Accuracy and Top 10 by QWK.",
        "",
        "The restricted experiment excludes any configuration containing either `3dino_densebus_concat` or `3dino_densebus_concat_davpt`.",
        "",
        "## Selection and reporting protocol",
        "",
        "- Validation scores are patient-grouped four-fold CV with five repeats, evaluated for seeds 42–46.",
        "- The test set was not used to rank or select configurations.",
        "- Test values are mean ± sample SD across the five seed-specific test evaluations.",
        "- Candidate checkpoints were selected using validation during their original training; the CV results are conditional on those checkpoints.",
        "",
    ]
    full_lines, _ = build_section("Experiment 1: full candidate pool", run_dir, None, "")
    restricted_lines, _ = build_section(
        "Experiment 2: exclude DenseBus Concat and DenseBus Concat + DA-VPT",
        filtered_dir,
        {"3dino_densebus_concat", "3dino_densebus_concat_davpt"},
        "no_densebus_concat_candidates/",
    )
    lines.extend(full_lines)
    lines.extend(restricted_lines)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()

"""Validate shared validation cohorts and summarize DA-VPT prompt analyses."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_seed_dirs(values: list[str], argument_name: str) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{argument_name} entries must use SEED=PATH, got {value!r}")
        seed_text, path_text = value.split("=", 1)
        seed = int(seed_text)
        if seed in result:
            raise ValueError(f"duplicate seed {seed} in {argument_name}")
        result[seed] = Path(path_text).resolve()
    return result


def check_shared_cohort(analysis_dirs: dict[int, Path], perturb_dirs: dict[int, Path]):
    if analysis_dirs.keys() != perturb_dirs.keys():
        raise ValueError("analysis and perturbation directories must cover the same seeds")
    expected_ids = None
    expected_sampling_seed = None
    for seed, directory in sorted(analysis_dirs.items()):
        metadata = pd.read_json(directory / "analysis_metadata.json", typ="series")
        if int(metadata["seed"]) != seed or metadata["split"] != "validation":
            raise ValueError(f"analysis metadata seed/split mismatch for seed {seed}")
        sampling_seed = int(metadata["validation_sampling_seed"])
        if expected_sampling_seed is None:
            expected_sampling_seed = sampling_seed
        elif sampling_seed != expected_sampling_seed:
            raise ValueError("validation sampling seeds differ across model seeds")
        with np.load(directory / "prompt_patch_attention.npz", allow_pickle=False) as data:
            sample_ids = data["case_ids"].astype(str)
        if expected_ids is None:
            expected_ids = sample_ids
        elif not np.array_equal(sample_ids, expected_ids):
            raise ValueError(f"validation patient IDs/order differ for seed {seed}")

        perturb_dir = perturb_dirs[seed]
        perturb_meta = pd.read_json(
            perturb_dir / "patch_perturbation_metadata.json", typ="series"
        )
        if (
            int(perturb_meta["seed"]) != seed
            or int(perturb_meta["validation_sampling_seed"]) != expected_sampling_seed
            or perturb_meta["split"] != "validation"
        ):
            raise ValueError(f"perturbation metadata mismatch for seed {seed}")
        perturb_cases = pd.read_csv(perturb_dir / "patch_perturbation_cases.csv")
        if set(perturb_cases["sample_id"].astype(str).unique()) != set(expected_ids):
            raise ValueError(f"perturbation patient IDs differ for seed {seed}")
    return expected_ids, expected_sampling_seed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-analysis", nargs="+", required=True, metavar="SEED=DIR")
    parser.add_argument("--seed-perturbation", nargs="+", required=True, metavar="SEED=DIR")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    analysis_dirs = parse_seed_dirs(args.seed_analysis, "--seed-analysis")
    perturb_dirs = parse_seed_dirs(args.seed_perturbation, "--seed-perturbation")
    if len(analysis_dirs) < 2:
        raise ValueError("provide at least two model seeds for a multi-seed summary")
    for path in [*analysis_dirs.values(), *perturb_dirs.values()]:
        if not path.is_dir():
            raise FileNotFoundError(path)
    sample_ids, sampling_seed = check_shared_cohort(analysis_dirs, perturb_dirs)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    output_names = [
        "davpt_b2_fixed100_multiseed_ablation_summary.csv",
        "davpt_b2_fixed100_multiseed_prompt_class_effects.csv",
        "davpt_b2_fixed100_multiseed_embedding_summary.csv",
        "davpt_b2_fixed100_multiseed_attention_perturbation_summary.csv",
        "davpt_b2_fixed100_multiseed_selected_pair_by_seed.csv",
    ]
    existing = [name for name in output_names if (out_dir / name).exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            f"summary files already exist in {out_dir}: {existing}; pass --overwrite to replace them"
        )

    seeds = sorted(analysis_dirs)
    analysis_summaries = {
        seed: pd.read_csv(analysis_dirs[seed] / "paired_prompt_ablation_summary.csv").set_index("condition")
        for seed in seeds
    }
    fixed_conditions = ["baseline"] + [f"remove_prompt_{i}" for i in range(5)] + ["remove_all_prompts"]
    rows = []
    for condition in fixed_conditions:
        table = pd.DataFrame({seed: analysis_summaries[seed].loc[condition] for seed in seeds}).T
        row = {"condition": condition, "n_seeds": len(seeds)}
        for column in [
            "accuracy", "delta_accuracy_vs_baseline", "qwk", "macro_f1", "macro_auc",
            "delta_margin_vs_baseline", "prediction_flip_fraction_vs_baseline",
        ]:
            values = table[column].astype(float).to_numpy()
            row[f"{column}_mean_across_seeds"] = float(values.mean())
            row[f"{column}_sd_across_seeds"] = float(values.std(ddof=1))
            row[f"{column}_min_seed"] = float(values.min())
            row[f"{column}_max_seed"] = float(values.max())
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / output_names[0], index=False)

    class_effect_rows = []
    for prompt_id in range(5):
        assigned_acc, other_acc, assigned_margin, other_margin = [], [], [], []
        for seed in seeds:
            cases = pd.read_csv(analysis_dirs[seed] / "paired_prompt_ablation_cases.csv")
            baseline = cases[cases.condition == "baseline"].set_index("sample_id")
            removed = cases[cases.condition == f"remove_prompt_{prompt_id}"].set_index("sample_id")
            removed = removed.loc[baseline.index]
            assigned = baseline.true_kl == prompt_id
            assigned_acc.append(float(removed.loc[assigned, "correct"].mean() - baseline.loc[assigned, "correct"].mean()))
            other_acc.append(float(removed.loc[~assigned, "correct"].mean() - baseline.loc[~assigned, "correct"].mean()))
            assigned_margin.append(float((removed.loc[assigned, "true_class_margin"] - baseline.loc[assigned, "true_class_margin"]).mean()))
            other_margin.append(float((removed.loc[~assigned, "true_class_margin"] - baseline.loc[~assigned, "true_class_margin"]).mean()))
        row = {"prompt_id": prompt_id, "assigned_kl": prompt_id, "n_patients_per_seed": int(len(sample_ids) / 5)}
        for name, values in [
            ("assigned_class_accuracy_delta", assigned_acc),
            ("other_classes_accuracy_delta", other_acc),
            ("assigned_class_margin_delta", assigned_margin),
            ("other_classes_margin_delta", other_margin),
        ]:
            array = np.asarray(values, dtype=float)
            row[f"{name}_mean_across_seeds"] = float(array.mean())
            row[f"{name}_min_seed"] = float(array.min())
            row[f"{name}_max_seed"] = float(array.max())
            row[f"{name}_negative_seed_count"] = int((array < 0).sum())
        class_effect_rows.append(row)
    pd.DataFrame(class_effect_rows).to_csv(out_dir / output_names[1], index=False)

    embedding_rows = []
    for prompt_id in range(5):
        hits, centroid_hits, gaps = [], [], []
        for seed in seeds:
            directory = analysis_dirs[seed]
            nearest = pd.read_csv(directory / "prompt_embedding_nearest_cases.csv")
            hits.append(int(((nearest.prompt_id == prompt_id) & (nearest.true_kl == prompt_id)).sum()))
            centroids = pd.read_csv(directory / "prompt_class_centroid_similarity.csv")
            values = centroids[f"prompt_{prompt_id}_cosine"].to_numpy()
            centroid_hits.append(int(np.argmax(values) == prompt_id))
            gaps.append(float(values[prompt_id] - np.delete(values, prompt_id).max()))
        embedding_rows.append({
            "prompt_id": prompt_id,
            "assigned_kl": prompt_id,
            "top10_hits_per_seed": str(hits),
            "top10_hits_mean": float(np.mean(hits)),
            "top10_hits_total": int(sum(hits)),
            "top10_available": 10 * len(seeds),
            "centroid_argmax_match_seeds": int(sum(centroid_hits)),
            "centroid_argmax_seeds": len(seeds),
            "assigned_vs_best_other_cosine_gap_mean": float(np.mean(gaps)),
            "cosine_gap_seed_min": float(min(gaps)),
            "cosine_gap_seed_max": float(max(gaps)),
        })
    pd.DataFrame(embedding_rows).to_csv(out_dir / output_names[2], index=False)

    perturb_summaries = {
        seed: pd.read_csv(perturb_dirs[seed] / "patch_perturbation_summary.csv")
        for seed in seeds
    }
    perturb_rows = []
    for kl in range(5):
        for condition in ["high_attention", "low_attention", "random_mean", "high_minus_random", "high_minus_low"]:
            values, lower, upper, accuracies = [], [], [], []
            for seed in seeds:
                table = perturb_summaries[seed]
                row = table[(table.true_kl == kl) & (table.condition == condition)].iloc[0]
                values.append(float(row.mean_margin_delta_vs_baseline))
                lower.append(float(row.margin_delta_ci95_low))
                upper.append(float(row.margin_delta_ci95_high))
                if condition in {"high_attention", "low_attention", "random_mean"}:
                    accuracies.append(float(row.mean_accuracy_under_perturbation))
            array = np.asarray(values, dtype=float)
            perturb_rows.append({
                "true_kl": kl,
                "prompt_id": kl,
                "condition": condition,
                "n_seeds": len(seeds),
                "n_patients_per_seed": int(len(sample_ids) / 5),
                "mean_margin_delta_across_seeds": float(array.mean()),
                "sd_seed_means": float(array.std(ddof=1)),
                "min_seed_mean": float(array.min()),
                "max_seed_mean": float(array.max()),
                "negative_seed_count": int((array < 0).sum()),
                "seed_bootstrap_ci_excludes_zero_count": int(sum(hi < 0 or lo > 0 for lo, hi in zip(lower, upper))),
                "mean_accuracy_under_perturbation": float(np.mean(accuracies)) if accuracies else np.nan,
            })
    pd.DataFrame(perturb_rows).to_csv(out_dir / output_names[3], index=False)

    pair_rows = []
    for seed in seeds:
        table = analysis_summaries[seed]
        pair_condition = next(name for name in table.index if name.startswith("remove_similar_pair_"))
        row = table.loc[pair_condition]
        pair_rows.append({
            "seed": seed,
            "condition": pair_condition,
            "removed_prompt_ids": row.removed_prompt_ids,
            "accuracy": row.accuracy,
            "delta_accuracy_vs_baseline": row.delta_accuracy_vs_baseline,
            "delta_margin_vs_baseline": row.delta_margin_vs_baseline,
        })
    pd.DataFrame(pair_rows).to_csv(out_dir / output_names[4], index=False)

    print(
        f"wrote {len(output_names)} summary CSVs for seeds {seeds}; "
        f"verified {len(sample_ids)} shared validation patients with sampling seed {sampling_seed}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

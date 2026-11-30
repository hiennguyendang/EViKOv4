"""Aggregate full-test DA-VPT prompt-to-class relation analyses across seeds.

This script is descriptive only: it requires identical complete test cohorts
and never selects checkpoints, thresholds, or model configurations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_seed_dir(value: str) -> tuple[int, Path]:
    seed_text, separator, path_text = value.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError("seed directory must be SEED=PATH")
    return int(seed_text), Path(path_text).resolve()


def mean_std_range(frame: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    rows = []
    for key, group in frame.groupby(keys, sort=True, dropna=False):
        key_values = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key_values))
        row["n_seeds"] = int(group["seed"].nunique())
        for metric in metrics:
            values = group[metric].astype(float).to_numpy()
            row[f"{metric}_mean_across_seeds"] = float(values.mean())
            row[f"{metric}_sd_across_seeds"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[f"{metric}_min_seed"] = float(values.min())
            row[f"{metric}_max_seed"] = float(values.max())
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_mean_ci(values: np.ndarray, seed: int, iterations: int = 4000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(values), size=(iterations, len(values)))
    means = values[samples].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def save_summary_figure(
    out_dir: Path,
    similarity_matrix: pd.DataFrame,
    ablation_matrix: pd.DataFrame,
    alignment: pd.DataFrame,
    confusion: pd.DataFrame,
    assigned_vs_other: pd.DataFrame,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(17, 10), constrained_layout=True)
    grid = fig.add_gridspec(2, 3)
    axes = {
        "similarity": fig.add_subplot(grid[0, 0]),
        "ablation": fig.add_subplot(grid[0, 1]),
        "auroc": fig.add_subplot(grid[0, 2]),
        "confusion": fig.add_subplot(grid[1, 0]),
        "specificity": fig.add_subplot(grid[1, 1:]),
    }

    for ax, matrix, title, colorbar_label in [
        (axes["similarity"], similarity_matrix, "Prompt-to-patient cosine by true KL", "Mean cosine"),
        (axes["ablation"], ablation_matrix, "True-class margin change after removing prompt", "Ablated − baseline"),
        (axes["confusion"], confusion, "Argmax prompt-similarity confusion", "Row-normalized fraction"),
    ]:
        values = matrix.to_numpy(dtype=float)
        vmax = float(np.nanmax(np.abs(values))) if "Ablated" in title else None
        image = ax.imshow(values, aspect="equal", cmap="coolwarm" if "Ablated" in title else "viridis",
                          vmin=-vmax if vmax else None, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("Prompt index")
        ax.set_ylabel("True KL")
        ax.set_xticks(range(5), [str(i) for i in range(5)])
        ax.set_yticks(range(5), [str(i) for i in range(5)])
        fig.colorbar(image, ax=ax, label=colorbar_label, fraction=0.046, pad=0.04)
        for row in range(5):
            for col in range(5):
                ax.text(col, row, f"{values[row, col]:.3f}" if "cosine" in title.lower()
                        else f"{values[row, col]:.2f}", ha="center", va="center",
                        color="white" if np.nanmin(values) + (np.nanmax(values)-np.nanmin(values))*0.55 < values[row, col] else "black",
                        fontsize=8)
        if "Ablated" in title:
            for idx in range(5):
                ax.add_patch(plt.Rectangle((idx - 0.48, idx - 0.48), 0.96, 0.96,
                                           fill=False, edgecolor="black", linewidth=1.4))

    ax = axes["auroc"]
    prompts = sorted(alignment["prompt_id"].unique())
    for prompt_idx in prompts:
        values = alignment.loc[alignment["prompt_id"] == prompt_idx, "one_vs_rest_auroc"].to_numpy()
        jitter = np.linspace(-0.08, 0.08, len(values)) if len(values) > 1 else np.zeros(len(values))
        ax.scatter(np.full(len(values), prompt_idx) + jitter, values, s=34, alpha=0.75)
        ax.plot([prompt_idx - 0.2, prompt_idx + 0.2], [values.mean(), values.mean()],
                color="black", linewidth=2)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_title("Prompt score one-vs-rest AUROC")
    ax.set_xlabel("Assigned KL / prompt index")
    ax.set_ylabel("AUROC")
    ax.set_xticks(range(5), [str(i) for i in range(5)])
    ax.set_ylim(0.35, 1.0)
    ax.grid(axis="y", alpha=0.25)

    ax = axes["specificity"]
    seeds = sorted(assigned_vs_other["seed"].unique())
    cmap = plt.get_cmap("tab10")
    for seed_pos, seed in enumerate(seeds):
        subset = assigned_vs_other.loc[assigned_vs_other["seed"] == seed].sort_values("true_kl")
        x = subset["true_kl"].to_numpy(dtype=float) + (seed_pos - (len(seeds) - 1) / 2) * 0.045
        y = subset["assigned_minus_other_prompts_margin_effect"].to_numpy(dtype=float)
        low = subset["margin_specificity_ci95_low"].to_numpy(dtype=float)
        high = subset["margin_specificity_ci95_high"].to_numpy(dtype=float)
        ax.errorbar(x, y, yerr=np.vstack([y - low, high - y]), fmt="o", capsize=2,
                    color=cmap(seed_pos % 10), alpha=0.82, label=f"Seed {seed}")
    means = assigned_vs_other.groupby("true_kl")["assigned_minus_other_prompts_margin_effect"].mean()
    for grade, value in means.items():
        ax.plot([grade - 0.23, grade + 0.23], [value, value], color="black", linewidth=2.2)
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_title("Matched prompt removal − mean nonmatched removal")
    ax.set_xlabel("True KL / assigned prompt")
    ax.set_ylabel("Difference in true-class margin change")
    ax.set_xticks(range(5), [str(i) for i in range(5)])
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)

    fig.suptitle("DA-VPT B2 prompt–class relation on the complete test split (five seeds)", fontsize=15)
    fig.savefig(out_dir / "davpt_b2_fulltest_prompt_class_relation.png", dpi=180)
    fig.savefig(out_dir / "davpt_b2_fulltest_prompt_class_relation.pdf")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-dir", action="append", required=True, type=parse_seed_dir,
                        help="repeat as SEED=ANALYSIS_DIR for each model seed")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    seed_dirs = dict(args.seed_dir)
    if len(seed_dirs) < 2:
        raise ValueError("at least two seeds are required for a cross-seed summary")
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite non-empty directory: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    relation_frames = []
    class_frames = []
    ablation_frames = []
    similarity_frames = []
    confusion_frames = []
    assigned_vs_other_rows = []
    reference_ids = None
    reference_labels = None
    metadata = []
    for seed, directory in sorted(seed_dirs.items()):
        meta_path = directory / "analysis_metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(meta_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("split") != "test" or int(meta.get("sample_count", -1)) != 1636:
            raise ValueError(f"seed {seed} is not a full 1,636-case test analysis: {directory}")
        relation = pd.read_csv(directory / "prompt_class_relation_cases.csv")
        ids = relation["sample_id"].astype(str).tolist()
        labels = relation["true_kl"].astype(int).tolist()
        if len(relation) != 1636:
            raise ValueError(f"seed {seed} has {len(relation)} test rows, expected 1636")
        if reference_ids is None:
            reference_ids, reference_labels = ids, labels
        elif ids != reference_ids or labels != reference_labels:
            raise ValueError(f"test patient order or labels differ for seed {seed}")

        prompt = pd.read_csv(directory / "prompt_class_relation_by_prompt.csv")
        prompt["seed"] = seed
        relation_frames.append(prompt)
        by_class = pd.read_csv(directory / "prompt_class_relation_by_true_class.csv")
        by_class["seed"] = seed
        class_frames.append(by_class)
        ablation = pd.read_csv(directory / "prompt_ablation_by_true_class.csv")
        ablation["seed"] = seed
        ablation_frames.append(ablation)

        prediction_cases = pd.read_csv(directory / "paired_prompt_ablation_cases.csv")
        baseline = prediction_cases.loc[prediction_cases["condition"] == "baseline"].set_index("sample_id")
        singles = {
            prompt_id: prediction_cases.loc[
                prediction_cases["condition"] == f"remove_prompt_{prompt_id}"
            ].set_index("sample_id")
            for prompt_id in range(5)
        }
        if any(set(frame.index.astype(str)) != set(baseline.index.astype(str)) for frame in singles.values()):
            raise ValueError(f"ablation patient IDs do not match baseline for seed {seed}")
        for true_kl in range(5):
            selected_ids = baseline.loc[baseline["true_kl"] == true_kl].index
            base_margin = baseline.loc[selected_ids, "true_class_margin"].to_numpy(dtype=float)
            base_correct = baseline.loc[selected_ids, "correct"].to_numpy(dtype=float)
            margin_effects = []
            accuracy_effects = []
            for prompt_id in range(5):
                condition = singles[prompt_id].loc[selected_ids]
                margin_effects.append(condition["true_class_margin"].to_numpy(dtype=float) - base_margin)
                accuracy_effects.append(condition["correct"].to_numpy(dtype=float) - base_correct)
            margin_effects = np.stack(margin_effects, axis=1)
            accuracy_effects = np.stack(accuracy_effects, axis=1)
            other_prompts = [idx for idx in range(5) if idx != true_kl]
            margin_specificity = margin_effects[:, true_kl] - margin_effects[:, other_prompts].mean(axis=1)
            accuracy_specificity = accuracy_effects[:, true_kl] - accuracy_effects[:, other_prompts].mean(axis=1)
            margin_low, margin_high = bootstrap_mean_ci(margin_specificity, seed * 100 + true_kl)
            accuracy_low, accuracy_high = bootstrap_mean_ci(accuracy_specificity, seed * 100 + 20 + true_kl)
            assigned_vs_other_rows.append({
                "seed": seed,
                "true_kl": true_kl,
                "assigned_prompt_id": true_kl,
                "n_cases": int(len(selected_ids)),
                "assigned_minus_other_prompts_margin_effect": float(margin_specificity.mean()),
                "margin_specificity_ci95_low": margin_low,
                "margin_specificity_ci95_high": margin_high,
                "assigned_minus_other_prompts_accuracy_effect": float(accuracy_specificity.mean()),
                "accuracy_specificity_ci95_low": accuracy_low,
                "accuracy_specificity_ci95_high": accuracy_high,
            })

        for true_kl in range(5):
            for prompt_id in range(5):
                selected = relation.loc[relation["true_kl"] == true_kl, f"prompt_{prompt_id}_cosine"]
                similarity_frames.append({
                    "seed": seed,
                    "true_kl": true_kl,
                    "prompt_id": prompt_id,
                    "mean_cosine": float(selected.mean()),
                })
        classifier = json.loads((directory / "prompt_similarity_classifier_summary.json").read_text(encoding="utf-8"))
        matrix = np.asarray(json.loads(classifier["prompt_similarity_confusion_matrix"]), dtype=float)
        normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        for true_kl in range(5):
            for prompt_id in range(5):
                confusion_frames.append({
                    "seed": seed,
                    "true_kl": true_kl,
                    "prompt_id_prediction": prompt_id,
                    "row_normalized_fraction": float(normalized[true_kl, prompt_id]),
                })
        metadata.append({"seed": seed, **meta})

    relation_all = pd.concat(relation_frames, ignore_index=True)
    class_all = pd.concat(class_frames, ignore_index=True)
    ablation_all = pd.concat(ablation_frames, ignore_index=True)
    similarity_all = pd.DataFrame(similarity_frames)
    confusion_all = pd.DataFrame(confusion_frames)
    assigned_vs_other = pd.DataFrame(assigned_vs_other_rows)

    relation_all.to_csv(args.out_dir / "prompt_alignment_by_prompt_per_seed.csv", index=False)
    mean_std_range(
        relation_all, ["prompt_id", "assigned_kl"],
        ["mean_cosine_assigned_class", "mean_cosine_other_classes", "assigned_minus_other_cosine",
         "one_vs_rest_auroc", "one_vs_rest_average_precision"],
    ).to_csv(args.out_dir / "prompt_alignment_by_prompt_across_seeds.csv", index=False)
    class_all.to_csv(args.out_dir / "prompt_alignment_by_true_class_per_seed.csv", index=False)
    mean_std_range(
        class_all, ["true_kl"], ["prompt_similarity_top1_recall", "mean_assigned_minus_hardest_other_cosine"]
    ).to_csv(args.out_dir / "prompt_alignment_by_true_class_across_seeds.csv", index=False)
    ablation_all.to_csv(args.out_dir / "prompt_ablation_by_true_class_per_seed.csv", index=False)
    mean_std_range(
        ablation_all, ["true_kl", "removed_prompt_id", "assigned_kl"],
        ["baseline_accuracy", "ablated_accuracy", "delta_accuracy", "mean_true_margin_delta",
         "prediction_flip_fraction"],
    ).to_csv(args.out_dir / "prompt_ablation_by_true_class_across_seeds.csv", index=False)
    assigned_vs_other.to_csv(
        args.out_dir / "prompt_assigned_vs_other_ablation_per_seed.csv", index=False
    )
    mean_std_range(
        assigned_vs_other, ["true_kl", "assigned_prompt_id"],
        ["assigned_minus_other_prompts_margin_effect", "assigned_minus_other_prompts_accuracy_effect"],
    ).to_csv(args.out_dir / "prompt_assigned_vs_other_ablation_across_seeds.csv", index=False)

    similarity_all.to_csv(args.out_dir / "prompt_similarity_matrix_per_seed.csv", index=False)
    similarity_mean = similarity_all.groupby(["true_kl", "prompt_id"], as_index=False)["mean_cosine"].mean()
    similarity_matrix = similarity_mean.pivot(index="true_kl", columns="prompt_id", values="mean_cosine")
    similarity_matrix.to_csv(args.out_dir / "prompt_similarity_matrix_across_seeds.csv")

    confusion_all.to_csv(args.out_dir / "prompt_similarity_confusion_per_seed.csv", index=False)
    confusion_mean = confusion_all.groupby(["true_kl", "prompt_id_prediction"], as_index=False)["row_normalized_fraction"].mean()
    confusion_matrix = confusion_mean.pivot(index="true_kl", columns="prompt_id_prediction", values="row_normalized_fraction")
    confusion_matrix.to_csv(args.out_dir / "prompt_similarity_confusion_across_seeds.csv")

    ablation_mean = mean_std_range(
        ablation_all, ["true_kl", "removed_prompt_id", "assigned_kl"], ["mean_true_margin_delta"]
    )
    ablation_matrix = ablation_mean.pivot(index="true_kl", columns="removed_prompt_id",
                                           values="mean_true_margin_delta_mean_across_seeds")
    save_summary_figure(args.out_dir, similarity_matrix, ablation_matrix,
                        relation_all, confusion_matrix, assigned_vs_other)
    (args.out_dir / "summary_metadata.json").write_text(
        json.dumps({
            "analysis": "descriptive full-test DA-VPT prompt-class relation summary",
            "seeds": sorted(seed_dirs),
            "test_case_count": 1636,
            "same_test_ids_and_labels_across_seeds": True,
            "checkpoint_or_threshold_selection_on_test": False,
            "seed_metadata": metadata,
            "interpretation": "seed-level descriptive summaries; patient and seed dependence must be respected; no causal or anatomical claim",
        }, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"summary outputs: {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

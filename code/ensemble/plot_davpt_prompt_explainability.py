"""Plot cross-seed DA-VPT attention stability and token perturbation sensitivity."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity-summary", type=Path, required=True)
    parser.add_argument("--attention-pairs", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    for path in (args.sensitivity_summary, args.attention_pairs):
        if not path.is_file():
            raise FileNotFoundError(path)
    sensitivity = pd.read_csv(args.sensitivity_summary)
    attention = pd.read_csv(args.attention_pairs)
    expected = {0, 1, 2, 3, 4}
    if set(sensitivity.true_kl.unique()) != expected:
        raise ValueError("sensitivity summary must contain all five KL grades")
    if set(attention.layer.unique()) != {0, 6, 12, 18, 23}:
        raise ValueError("attention summary must contain blocks 0, 6, 12, 18, and 23")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    colors = {"mean": "#0072B2", "donor_token": "#D55E00"}
    labels = {"mean": "Mean embedding", "donor_token": "Donor token"}
    fractions = [0.005, 0.01, 0.02]
    patch_counts = [5, 10, 20]

    for kl in range(5):
        ax = axes.flat[kl]
        for mode in ("mean", "donor_token"):
            subset = sensitivity[
                (sensitivity.true_kl == kl)
                & (sensitivity.replacement_mode == mode)
                & (sensitivity.condition == "high_minus_random")
            ].sort_values("top_fraction")
            if len(subset) != len(fractions):
                raise ValueError(f"expected three perturbation sizes for KL{kl}/{mode}")
            x = subset.patch_count.to_numpy(dtype=float)
            y = subset.mean_margin_delta_across_seeds.to_numpy(dtype=float)
            sd = subset.sd_seed_means.to_numpy(dtype=float)
            ax.errorbar(
                x, y, yerr=sd, marker="o", capsize=3, linewidth=1.8,
                color=colors[mode], label=labels[mode],
            )
        ax.axhline(0, color="#444444", linewidth=0.8, linestyle="--")
        ax.set_title(f"KL{kl}: assigned prompt")
        ax.set_xticks(patch_counts, ["5 (0.5%)", "10 (1%)", "20 (2%)"])
        ax.set_xlabel("Patch tokens replaced")
        ax.set_ylabel("High minus random\ntrue-class margin")
        ax.grid(alpha=0.22)

    ax = axes.flat[5]
    layer_stats = attention.groupby("layer").agg(
        spearman=("spearman_rank_correlation", "mean"),
        top10=("top10pct_overlap_fraction", "mean"),
    ).reindex([0, 6, 12, 18, 23])
    ax.plot(layer_stats.index, layer_stats.spearman, marker="o", linewidth=1.8,
            color="#009E73", label="Spearman rank correlation")
    ax.plot(layer_stats.index, layer_stats.top10, marker="s", linewidth=1.8,
            color="#CC79A7", label="Top-10% overlap fraction")
    ax.set_title("Attention map agreement across seeds")
    ax.set_xlabel("3DINO block")
    ax.set_ylabel("Mean across patients, prompts, and seed pairs")
    ax.set_xticks([0, 6, 12, 18, 23])
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.22)

    handles, legend_labels = [], []
    for legend_ax in (axes.flat[0], axes.flat[5]):
        axis_handles, axis_labels = legend_ax.get_legend_handles_labels()
        handles.extend(axis_handles)
        legend_labels.extend(axis_labels)
    fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=4, frameon=False, fontsize=9)
    fig.suptitle(
        "DA-VPT prompt attention: five-seed validation pilot (100 shared patients)",
        fontsize=13, y=0.995,
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.95))
    png_path = out_dir / "davpt_b2_prompt_explainability_sensitivity.png"
    pdf_path = out_dir / "davpt_b2_prompt_explainability_sensitivity.pdf"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {png_path} and {pdf_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

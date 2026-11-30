"""Plot cross-seed prompt-attention map stability by block and prompt."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    table = pd.read_csv(args.summary_csv)
    required = {
        "layer", "prompt_id", "spearman_rank_correlation_mean",
        "top10pct_overlap_fraction_mean",
    }
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"attention stability table is missing columns: {sorted(missing)}")
    averaged = table.groupby(["layer", "prompt_id"], as_index=False)[
        ["spearman_rank_correlation_mean", "top10pct_overlap_fraction_mean"]
    ].mean()
    layers = sorted(averaged["layer"].unique().astype(int).tolist())
    prompts = sorted(averaged["prompt_id"].unique().astype(int).tolist())
    if len(layers) != 5 or prompts != list(range(5)):
        raise ValueError(f"expected five attention layers and prompts 0–4; got {layers}, {prompts}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), constrained_layout=True)
    items = [
        ("spearman_rank_correlation_mean", "Spearman rank correlation", "viridis"),
        ("top10pct_overlap_fraction_mean", "Top 10% overlap fraction", "magma"),
    ]
    for ax, (column, title, cmap) in zip(axes, items):
        matrix = averaged.pivot(index="layer", columns="prompt_id", values=column).reindex(
            index=layers, columns=prompts
        ).to_numpy(dtype=float)
        image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_title(title)
        ax.set_xlabel("Prompt (assigned KL)")
        ax.set_ylabel("3DINO block")
        ax.set_xticks(range(5), [f"{value}" for value in prompts])
        ax.set_yticks(range(len(layers)), [f"{value}" for value in layers])
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                color = "white" if matrix[row, col] < 0.55 else "black"
                ax.text(col, row, f"{matrix[row, col]:.2f}", ha="center", va="center", color=color)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("DA-VPT B2 prompt-to-patch attention stability across seeds 42–46\n"
                 "Mean across the shared full-test cohort", fontsize=13)
    for suffix in ("png", "pdf"):
        fig.savefig(args.out_dir / f"davpt_b2_attention_stability_evalbatch4.{suffix}",
                    dpi=240 if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"saved attention stability figures under {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

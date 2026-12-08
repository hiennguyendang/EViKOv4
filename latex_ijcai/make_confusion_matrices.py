"""Render the three five-seed mean confusion matrices used in the IJCAI paper.

Cell text contains row-normalized percentages only. Row support remains in the
true-label tick labels so the plotted rates retain their sample-size context.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FIGURES = Path(__file__).resolve().parent / "figures"
RESULTS = ROOT / "latex_dacn" / "graphics" / "results"
ENSEMBLE = (
    ROOT
    / "output"
    / "local_ensemble_full_12_candidate_reduced_cpu_20261111"
    / "group_top80_single_report_20261113"
    / "confusion_matrix_gallery"
    / "mean_seed42_46"
)
KL = tuple(f"KL{i}" for i in range(5))


def load_matrix(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    if len(rows) != 6 or tuple(rows[0][1:]) != KL:
        raise ValueError(f"Unexpected 5x5 confusion CSV: {path}")
    if tuple(row[0] for row in rows[1:]) != KL:
        raise ValueError(f"Unexpected KL row labels in: {path}")
    return np.asarray([[float(value) for value in row[1:]] for row in rows[1:]])


def load_ensemble_matrix(path: Path, group_name: str) -> np.ndarray:
    matrix = np.zeros((5, 5), dtype=np.float64)
    seen: set[tuple[int, int]] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["group"] != group_name:
                continue
            i, j = int(row["true_kl"]), int(row["predicted_kl"])
            if (i, j) in seen:
                raise ValueError(f"Duplicate {group_name} cell {(i, j)} in {path}")
            matrix[i, j] = float(row["mean_count_over_seeds_42_46"])
            seen.add((i, j))
    if len(seen) != 25:
        raise ValueError(f"Expected 25 {group_name} cells, found {len(seen)} in {path}")
    return matrix


def draw_matrix(
    ax: plt.Axes,
    matrix: np.ndarray,
    title: str,
    *,
    small: bool,
    show_ylabel: bool = True,
) -> matplotlib.image.AxesImage:
    support = matrix.sum(axis=1)
    rates = matrix / support[:, None] * 100.0
    image = ax.imshow(rates, cmap="Blues", vmin=0.0, vmax=100.0, aspect="equal")
    ax.set_title(title, fontsize=8.5 if small else 13, pad=5 if small else 8)
    ax.set_xticks(range(5), KL, fontsize=6.2 if small else 10)
    ax.set_yticks(
        range(5),
        [f"{label}\n(n={int(round(n)):,})" for label, n in zip(KL, support)],
        fontsize=5.8 if small else 10,
    )
    ax.set_xlabel("Predicted KL", fontsize=6.2 if small else 10, labelpad=2)
    ax.set_ylabel("True KL" if show_ylabel else "", fontsize=6.2 if small else 10, labelpad=2)
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    # Keep the 5x5 cells contiguous; the image itself carries their boundaries.
    ax.grid(which="minor", color="white", linewidth=0)
    ax.tick_params(which="minor", bottom=False, left=False)
    for i in range(5):
        for j in range(5):
            color = "white" if rates[i, j] >= 52.0 else "#172033"
            ax.text(
                j,
                i,
                f"{rates[i, j]:.1f}" if small else f"{rates[i, j]:.1f}%",
                ha="center",
                va="center",
                color=color,
                fontsize=5.5 if small else 10,
            )
    return image


def save_single(matrix: np.ndarray, title: str, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6.6), constrained_layout=True)
    image = draw_matrix(ax, matrix, title, small=False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_ticks(range(0, 101, 20))
    colorbar.set_label("Row-normalized (%)")
    fig.savefig(FIGURES / filename, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    ensemble_csv = ENSEMBLE / "mean_confusion_matrices_seed42_46.csv"
    matrices = [
        load_matrix(RESULTS / "eviko_confusion_mean_seed42_46.csv"),
        load_matrix(RESULTS / "densenet121_moco_full_confusion_mean_seed42_46.csv"),
        load_ensemble_matrix(ensemble_csv, "hybrid_with_ours"),
    ]
    titles = ["EViKO", "DenseNet-121", "Hybrid ensemble"]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65))
    fig.subplots_adjust(left=0.085, right=0.935, bottom=0.22, top=0.84, wspace=0.18)
    images = [
        draw_matrix(ax, matrix, title, small=True, show_ylabel=(i == 0))
        for i, (ax, matrix, title) in enumerate(zip(axes, matrices, titles))
    ]
    fig.canvas.draw()
    matrix_bbox = images[-1].get_window_extent(fig.canvas.get_renderer()).transformed(
        fig.transFigure.inverted()
    )
    cax = fig.add_axes(
        [matrix_bbox.x1 + 0.018, matrix_bbox.y0, 0.009, matrix_bbox.height]
    )
    colorbar = fig.colorbar(images[-1], cax=cax)
    colorbar.set_ticks(range(0, 101, 20))
    colorbar.ax.tick_params(labelsize=6, length=2, pad=1)
    colorbar.set_label("Row-normalized (%)", fontsize=7)
    fig.savefig(FIGURES / "confusion_matrices_3models_en.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    save_single(matrices[0], titles[0], "eviko_confusion_mean_seed42_46.png")
    save_single(matrices[1], titles[1], "densenet121_confusion_mean_seed42_46.png")
    save_single(matrices[2], titles[2], "hybrid_eviko_confusion_mean_seed42_46.png")


if __name__ == "__main__":
    main()

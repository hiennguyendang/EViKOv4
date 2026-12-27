"""Render the three five-seed mean confusion matrices used by the IJCAI study.

Inputs are the saved EViKO, DenseNet-121 MoCo, and hybrid-ensemble confusion
matrix CSVs. The script does not run inference or inspect patient volumes.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EViKO = ROOT / "output" / "interpretability" / "eviko_h030_paper" / "test_confusion_mean_seed42_46.csv"
DEFAULT_DENSENET = ROOT / "output" / "interpretability" / "densenet_moco_figure21" / "confusion_seed42_46" / "test_confusion_mean_seed42_46.csv"
DEFAULT_HYBRID = ROOT / "output" / "local_ensemble_ijcai_h030_20261220" / "confusion_matrices" / "hybrid_with_eviko_mean_confusion_seed42_46.csv"
KL = tuple(f"KL{i}" for i in range(5))


def load_matrix(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    if len(rows) != 6 or tuple(rows[0][1:]) != KL:
        raise ValueError(f"Unexpected 5x5 confusion CSV: {path}")
    if tuple(row[0] for row in rows[1:]) != KL:
        raise ValueError(f"Unexpected KL row labels in: {path}")
    return np.asarray([[float(value) for value in row[1:]] for row in rows[1:]], dtype=np.float64)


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
    ax.grid(which="minor", color="white", linewidth=0)
    ax.tick_params(which="minor", bottom=False, left=False)
    for i in range(5):
        for j in range(5):
            color = "white" if rates[i, j] >= 52.0 else "#172033"
            ax.text(
                j, i, f"{rates[i, j]:.1f}" if small else f"{rates[i, j]:.1f}%",
                ha="center", va="center", color=color,
                fontsize=5.5 if small else 10,
            )
    return image


def save_single(matrix: np.ndarray, title: str, filename: str, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6.6), constrained_layout=True)
    image = draw_matrix(ax, matrix, title, small=False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_ticks(range(0, 101, 20))
    colorbar.set_label("Row-normalized (%)")
    fig.savefig(output_dir / filename, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eviko-csv", type=Path, default=DEFAULT_EViKO)
    parser.add_argument("--densenet-csv", type=Path, default=DEFAULT_DENSENET)
    parser.add_argument("--hybrid-csv", type=Path, default=DEFAULT_HYBRID)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output" / "paper_figures")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    matrices = [load_matrix(path) for path in (args.eviko_csv, args.densenet_csv, args.hybrid_csv)]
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
    cax = fig.add_axes([matrix_bbox.x1 + 0.018, matrix_bbox.y0, 0.009, matrix_bbox.height])
    colorbar = fig.colorbar(images[-1], cax=cax)
    colorbar.set_ticks(range(0, 101, 20))
    colorbar.ax.tick_params(labelsize=6, length=2, pad=1)
    colorbar.set_label("Row-normalized (%)", fontsize=7)
    fig.savefig(
        args.output_dir / "confusion_matrices_3models_en.pdf",
        dpi=300, bbox_inches="tight", facecolor="white",
    )
    plt.close(fig)

    for matrix, title, filename in zip(
        matrices,
        titles,
        ("eviko_confusion_mean_seed42_46.png", "densenet121_confusion_mean_seed42_46.png", "hybrid_eviko_confusion_mean_seed42_46.png"),
    ):
        save_single(matrix, title, filename, args.output_dir)
    print(f"Saved four confusion figures under {args.output_dir}")


if __name__ == "__main__":
    main()

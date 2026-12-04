"""Plot the element-wise mean test confusion matrix over seeds 42--46.

The five runs use the same fixed test split, so each cell is the mean number
of patients assigned to that true/predicted KL pair.  The plotted color is the
row-normalized rate; annotations show mean count and rate.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from confusion_matrix_plot import add_percent_colorbar, plot_mean_confusion, read_mean_count_csv


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "checkpoints" / "13. 3DINO + DenseBus Weighted Sum + DA-VPT"
DEFAULT_PNG = ROOT / "latex_dacn" / "graphics" / "results" / "eviko_confusion_mean_seed42_46.png"
DEFAULT_CSV = ROOT / "latex_dacn" / "graphics" / "results" / "eviko_confusion_mean_seed42_46.csv"
SEEDS = (42, 43, 44, 45, 46)
LABELS = tuple(f"KL{i}" for i in range(5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=RUNS)
    parser.add_argument("--output-png", type=Path, default=DEFAULT_PNG)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--matrix-csv", type=Path, default=None,
                        help="plot an already aggregated 5x5 mean-count CSV without reading run artifacts")
    parser.add_argument("--title", default="EViKO", help="model or ensemble name shown above the matrix")
    args = parser.parse_args()

    if args.matrix_csv is not None:
        mean_matrix = read_mean_count_csv(str(args.matrix_csv))
    else:
        matrices = []
        for seed in SEEDS:
            metrics_path = args.run_root / f"seed{seed}" / "test_evaluation" / "test_metrics.json"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            matrix = np.asarray(metrics["confusion_matrix"], dtype=np.float64)
            if matrix.shape != (5, 5):
                raise ValueError(f"Expected a 5x5 matrix at {metrics_path}, got {matrix.shape}")
            matrices.append(matrix)

        row_supports = np.stack(matrices).sum(axis=2)
        if not np.all(row_supports == row_supports[0]):
            raise ValueError("Seeds do not use the same per-class test support")
        mean_matrix = np.stack(matrices).mean(axis=0)

    args.output_png.parent.mkdir(parents=True, exist_ok=True)
    if args.matrix_csv is None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["true_label/predicted_label", *LABELS])
            for label, row in zip(LABELS, mean_matrix):
                writer.writerow([label, *(f"{value:.1f}" for value in row)])

    fig, ax = plt.subplots(figsize=(9.6, 6.6), constrained_layout=True)
    image = plot_mean_confusion(ax, mean_matrix, title=args.title, cell_fontsize=12)
    add_percent_colorbar(fig, image, ax=ax)
    fig.savefig(args.output_png, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    if args.matrix_csv is None:
        print("Seeds:", ", ".join(map(str, SEEDS)))
    else:
        print(f"Source mean-count CSV: {args.matrix_csv}")
    print("Mean confusion matrix (rows=true, columns=predicted):")
    print(np.array2string(mean_matrix, precision=1, suppress_small=True))
    print(f"PNG: {args.output_png}")
    if args.matrix_csv is None:
        print(f"CSV: {args.output_csv}")


if __name__ == "__main__":
    main()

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
    args = parser.parse_args()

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
    row_totals = mean_matrix.sum(axis=1, keepdims=True)
    row_rates = mean_matrix / row_totals

    args.output_png.parent.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_label/predicted_label", *LABELS])
        for label, row in zip(LABELS, mean_matrix):
            writer.writerow([label, *(f"{value:.1f}" for value in row)])

    fig, ax = plt.subplots(figsize=(9.6, 6.6), constrained_layout=True)
    image = ax.imshow(row_rates, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
    ax.set_xticks(range(5), LABELS)
    ax.set_yticks(range(5), LABELS)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    for true_label in range(5):
        for predicted_label in range(5):
            rate = row_rates[true_label, predicted_label]
            color = "white" if rate >= 0.52 else "#172033"
            ax.text(
                predicted_label,
                true_label,
                f"{mean_matrix[true_label, predicted_label]:.1f}\n{rate:.1%}",
                ha="center",
                va="center",
                color=color,
                fontsize=12,
            )

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Tỷ lệ chuẩn hóa theo hàng")
    fig.savefig(args.output_png, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print("Seeds:", ", ".join(map(str, SEEDS)))
    print("Mean confusion matrix (rows=true, columns=predicted):")
    print(np.array2string(mean_matrix, precision=1, suppress_small=True))
    print(f"PNG: {args.output_png}")
    print(f"CSV: {args.output_csv}")


if __name__ == "__main__":
    main()

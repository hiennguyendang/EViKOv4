"""Shared plotting style for row-normalized KL confusion matrices."""

from __future__ import annotations

from typing import Any

import numpy as np


KL_LABELS = tuple(f"KL{i}" for i in range(5))
COLORBAR_TICKS = tuple(range(0, 101, 20))


def plot_mean_confusion(
    ax: Any,
    mean_counts: np.ndarray,
    *,
    title: str | None = None,
    title_fontsize: float = 12,
    cell_fontsize: float = 10,
    tick_fontsize: float = 10,
    grid_width: float = 2.0,
) -> Any:
    """Draw mean counts with a fixed 0--100% row-normalized color scale."""
    counts = np.asarray(mean_counts, dtype=np.float64)
    if counts.shape != (5, 5):
        raise ValueError(f"Expected a 5x5 confusion matrix, got {counts.shape}")
    supports = counts.sum(axis=1)
    if np.any(supports <= 0):
        raise ValueError("Every true-label row must have positive support")

    rates = counts / supports[:, None] * 100.0
    image = ax.imshow(rates, cmap="Blues", vmin=0.0, vmax=100.0, aspect="equal")
    if title:
        ax.set_title(title, fontsize=title_fontsize, pad=10)
    ax.set_xticks(range(5), KL_LABELS, fontsize=tick_fontsize)
    ax.set_yticks(
        range(5),
        [f"{label}\n(n={int(round(support)):,})" for label, support in zip(KL_LABELS, supports)],
        fontsize=tick_fontsize,
    )
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=grid_width)
    ax.tick_params(which="minor", bottom=False, left=False)

    for row in range(5):
        for col in range(5):
            rate = rates[row, col]
            color = "white" if rate >= 52.0 else "#172033"
            ax.text(
                col,
                row,
                f"{counts[row, col]:.1f}\n{rate:.1f}%",
                ha="center",
                va="center",
                color=color,
                fontsize=cell_fontsize,
            )
    return image


def add_percent_colorbar(
    fig: Any,
    image: Any,
    *,
    ax: Any,
    label: str = "Tỷ lệ chuẩn hóa theo hàng (%)",
    fraction: float = 0.046,
    pad: float = 0.04,
) -> Any:
    colorbar = fig.colorbar(image, ax=ax, fraction=fraction, pad=pad)
    colorbar.set_ticks(COLORBAR_TICKS)
    colorbar.set_ticklabels([str(value) for value in COLORBAR_TICKS])
    colorbar.set_label(label)
    return colorbar


def read_mean_count_csv(path: str) -> np.ndarray:
    """Read the 5x5 CSV form with a row-label column and KL0--KL4 headers."""
    import csv
    from pathlib import Path

    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    if len(rows) != 6 or len(rows[0]) != 6:
        raise ValueError(f"Expected a header plus five 5-value rows in {path}")
    if tuple(rows[0][1:]) != KL_LABELS:
        raise ValueError(f"Expected columns {KL_LABELS} in {path}, got {rows[0][1:]}")
    if tuple(row[0] for row in rows[1:]) != KL_LABELS:
        raise ValueError(f"Expected row labels {KL_LABELS} in {path}")
    matrix = np.asarray([[float(value) for value in row[1:]] for row in rows[1:]])
    if np.any(matrix < 0):
        raise ValueError(f"Confusion counts cannot be negative: {path}")
    return matrix

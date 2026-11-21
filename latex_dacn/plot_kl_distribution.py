"""Create the report's KL-grade distribution figure from the pinned split CSV."""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter


EXPECTED_SHA256 = "b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a"
SPLITS = ("train", "val", "test")
SPLIT_LABELS = {"train": "Train", "val": "Validation", "test": "Test"}
COLORS = {"train": "#4477AA", "val": "#EEAA33", "test": "#228833"}
EXPECTED_TOTALS = {"train": 5698, "val": 815, "test": 1636}


def load_counts(csv_path: Path) -> dict[str, list[int]]:
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(
            f"Unexpected CSV SHA-256: {digest}; expected the locked dataset "
            f"{EXPECTED_SHA256}."
        )

    counters = {split: Counter() for split in SPLITS}
    with csv_path.open("r", newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            split = row["subset"].strip().lower()
            if split not in counters:
                raise ValueError(f"Unknown split name: {split!r}")
            grade = int(row["kl_grade"])
            if grade not in range(5):
                raise ValueError(f"Unexpected KL grade: {grade}")
            counters[split][grade] += 1

    for split in SPLITS:
        actual = sum(counters[split].values())
        if actual != EXPECTED_TOTALS[split]:
            raise ValueError(
                f"{split} has {actual} rows; expected {EXPECTED_TOTALS[split]}"
            )
    return {split: [counters[split][grade] for grade in range(5)] for split in SPLITS}


def make_figure(counts: dict[str, list[int]], pdf_path: Path, png_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    grades = list(range(5))
    totals = [sum(counts[split][i] for split in SPLITS) for i in grades]
    fig = plt.figure(figsize=(7.3, 3.55))
    grid = fig.add_gridspec(1, 2, width_ratios=(5.5, 1.25), wspace=0.06)
    ax = fig.add_subplot(grid[0, 0])
    legend_ax = fig.add_subplot(grid[0, 1])

    bottom = [0] * len(grades)
    for split in SPLITS:
        values = counts[split]
        ax.bar(
            grades,
            values,
            bottom=bottom,
            width=0.66,
            color=COLORS[split],
            edgecolor="white",
            linewidth=0.8,
        )
        bottom = [b + v for b, v in zip(bottom, values)]

    offset = max(totals) * 0.012
    for grade, total in zip(grades, totals):
        label = f"{total:,}".replace(",", "\u202f")
        ax.text(grade, total + offset, label, ha="center", va="bottom", fontsize=9)

    ax.set_xticks(grades, [f"KL{grade}" for grade in grades])
    ax.set_xlabel("Cấp độ KL")
    ax.set_ylabel("Số lượng thể tích MRI")
    ax.set_ylim(0, max(totals) * 1.13)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D8DDE3", linewidth=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_ax.axis("off")
    legend_ax.text(
        0.5, 0.73, "Chú giải", ha="center", va="center", fontsize=9, fontweight="bold"
    )
    table = legend_ax.table(
        cellText=[["", SPLIT_LABELS[split]] for split in SPLITS],
        colLabels=["", "Tập"],
        colWidths=[0.24, 0.76],
        cellLoc="left",
        bbox=[0.0, 0.25, 1.0, 0.42],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#AAB2BC")
        cell.set_linewidth(0.55)
        if row == 0:
            cell.set_facecolor("#F1F3F5")
            cell.set_text_props(weight="bold", ha="center" if col == 0 else "left")
        elif col == 0:
            cell.set_facecolor(COLORS[SPLITS[row - 1]])
            cell.get_text().set_text("")
        else:
            cell.set_facecolor("white")

    fig.subplots_adjust(left=0.105, right=0.985, top=0.93, bottom=0.19)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=180, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main() -> None:
    report_root = Path(__file__).resolve().parent
    repo_root = report_root.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=repo_root / "data" / "unified_xray_mri_label.csv",
        help="Pinned unified label CSV used for the reported experiment splits.",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=report_root / "graphics" / "results" / "kl_distribution_by_split.pdf",
    )
    parser.add_argument(
        "--preview",
        type=Path,
        default=report_root / "build" / "kl_distribution_by_split.png",
    )
    args = parser.parse_args()

    counts = load_counts(args.csv)
    make_figure(counts, args.pdf, args.preview)
    for split in SPLITS:
        print(f"{SPLIT_LABELS[split]}: {counts[split]}")
    print(f"Wrote {args.pdf}")
    print(f"Preview {args.preview}")


if __name__ == "__main__":
    main()

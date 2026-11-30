"""Plot paired full-test confusion matrices for DA-VPT prompt masking."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SEEDS = (42, 43, 44, 45, 46)
LABELS = tuple(f"KL{i}" for i in range(5))
DEFAULT_INPUT_ROOT = ROOT / "output" / "prompt_explainability"
DEFAULT_OUTPUT_ROOT = ROOT / "latex_dacn" / "graphics" / "results"


def condition_for_prompt(prompt_id: str) -> tuple[str, str]:
    if prompt_id == "all":
        return "remove_all_prompts", "all_5_prompts"
    index = int(prompt_id)
    return f"remove_prompt_{index}", f"kl{index}"


def load_seed_predictions(
    input_root: Path, seed: int, condition: str, analysis_suffix: str
) -> dict[str, pd.DataFrame]:
    path = input_root / f"davpt_b2_fulltest_seed{seed}_{analysis_suffix}" / "paired_prompt_ablation_cases.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing per-case predictions: {path}")
    frame = pd.read_csv(path)
    outputs: dict[str, pd.DataFrame] = {}
    for name in ("baseline", condition):
        part = frame.loc[frame["condition"] == name, ["sample_id", "true_kl", "prediction"]].copy()
        if len(part) != 1636:
            raise ValueError(f"Expected 1,636 cases for seed {seed}, {name}; got {len(part)}")
        if part["sample_id"].duplicated().any():
            raise ValueError(f"Duplicate sample IDs for seed {seed}, {name}")
        if not part["true_kl"].isin(range(5)).all() or not part["prediction"].isin(range(5)).all():
            raise ValueError(f"Unexpected class index for seed {seed}, {name}")
        outputs[name] = part.set_index("sample_id").sort_index()

    baseline, masked = outputs.values()
    if not baseline.index.equals(masked.index) or not baseline["true_kl"].equals(masked["true_kl"]):
        raise ValueError(f"Baseline and masked cases/labels do not match for seed {seed}")
    return outputs


def confusion_from_frame(frame: pd.DataFrame) -> np.ndarray:
    matrix = np.zeros((5, 5), dtype=np.int64)
    np.add.at(
        matrix,
        (frame["true_kl"].to_numpy(dtype=int), frame["prediction"].to_numpy(dtype=int)),
        1,
    )
    return matrix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--prompt-id", choices=["0", "1", "2", "3", "4", "all"], default="0")
    parser.add_argument("--analysis-suffix", default="20261121",
                        help="suffix in davpt_b2_fulltest_seed{seed}_{suffix}")
    parser.add_argument("--stem", default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None,
                        help="shown in the figure subtitle when supplied")
    args = parser.parse_args()

    masked_condition, prompt_label = condition_for_prompt(args.prompt_id)
    conditions = ("baseline", masked_condition)
    stem = args.stem or f"davpt_b2_prompt_{prompt_label}_masking_confusion_seed42_46"
    matrices: dict[str, list[np.ndarray]] = {name: [] for name in conditions}
    supports: np.ndarray | None = None
    for seed in SEEDS:
        predictions = load_seed_predictions(
            args.input_root, seed, masked_condition, args.analysis_suffix
        )
        for condition in conditions:
            frame = predictions[condition]
            current_supports = np.bincount(frame["true_kl"].to_numpy(dtype=int), minlength=5)
            if supports is None:
                supports = current_supports
            elif not np.array_equal(supports, current_supports):
                raise ValueError(f"Test class support differs for seed {seed}, {condition}")
            matrices[condition].append(confusion_from_frame(frame))

    assert supports is not None
    mean_counts = {name: np.stack(values).mean(axis=0) for name, values in matrices.items()}
    rates = {name: mean_counts[name] / supports[:, None] for name in conditions}
    accuracies = {
        name: float(np.mean([np.trace(matrix) / matrix.sum() for matrix in matrices[name]]))
        for name in conditions
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / f"{stem}.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "true_label", "predicted_label", "test_support",
            "baseline_mean_count_per_seed", "baseline_mean_row_rate",
            f"{masked_condition}_mean_count_per_seed", f"{masked_condition}_mean_row_rate",
            "masked_minus_baseline_rate_pp",
        ])
        for true_idx, true_label in enumerate(LABELS):
            for pred_idx, pred_label in enumerate(LABELS):
                writer.writerow([
                    true_label, pred_label, int(supports[true_idx]),
                    f"{mean_counts['baseline'][true_idx, pred_idx]:.4f}",
                    f"{rates['baseline'][true_idx, pred_idx]:.8f}",
                    f"{mean_counts[masked_condition][true_idx, pred_idx]:.4f}",
                    f"{rates[masked_condition][true_idx, pred_idx]:.8f}",
                    f"{(rates[masked_condition][true_idx, pred_idx] - rates['baseline'][true_idx, pred_idx]) * 100:.4f}",
                ])

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.0), constrained_layout=True)
    image = None
    masked_title = "Che cả 5 prompt" if args.prompt_id == "all" else f"Che prompt KL{args.prompt_id}"
    titles = (
        f"Baseline\nMean Accuracy {accuracies['baseline']:.2%}",
        f"{masked_title}\nMean Accuracy {accuracies[masked_condition]:.2%}",
    )
    for ax, condition, title in zip(axes, conditions, titles):
        image = ax.imshow(rates[condition], cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
        ax.set_title(title, fontsize=12, pad=12)
        ax.set_xticks(range(5), LABELS)
        ax.set_yticks(range(5), LABELS)
        ax.set_xlabel("Nhãn dự đoán")
        ax.set_ylabel("Nhãn thật")
        ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2.0)
        ax.tick_params(which="minor", bottom=False, left=False)
        for true_idx in range(5):
            for pred_idx in range(5):
                rate = rates[condition][true_idx, pred_idx]
                count = mean_counts[condition][true_idx, pred_idx]
                text_color = "white" if rate >= 0.52 else "#172033"
                ax.text(pred_idx, true_idx, f"{rate:.1%}\n({count:.1f})",
                        ha="center", va="center", color=text_color, fontsize=9.5)

    assert image is not None
    colorbar = fig.colorbar(image, ax=axes, fraction=0.035, pad=0.025)
    colorbar.set_label("Tỷ lệ chuẩn hóa theo hàng")
    batch_text = f"Eval batch {args.eval_batch_size}" if args.eval_batch_size else "Paired full-test re-inference"
    fig.suptitle(
        f"DA-VPT B2 trên toàn bộ test: baseline và {masked_title.lower()}\n"
        f"5 seed (42–46); mỗi ô: tỷ lệ hàng (số ca trung bình/seed); {batch_text}",
        fontsize=14,
    )
    png_path = args.output_dir / f"{stem}.png"
    pdf_path = args.output_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Seeds: {', '.join(map(str, SEEDS))}; class support: {supports.tolist()}")
    print(f"Masked condition: {masked_condition}; mean accuracy: {accuracies[masked_condition]:.6f}")
    print(f"PNG: {png_path}")
    print(f"PDF: {pdf_path}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()

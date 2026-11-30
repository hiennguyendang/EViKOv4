"""Evaluate DA-VPT B2 after masking all five prompts, then plot test confusion.

The paired baseline predictions already exist in the full-test explainability
artifacts. This script reuses their exact test cohort and evaluates the
all-prompts-masked condition for seeds 42--46 with batch size 1 and BF16 AMP.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
sys.path.insert(0, str(CODE / "baselines"))
sys.path.insert(0, str(CODE))

from baselines.common.checkpoint import load_checkpoint  # noqa: E402
from baselines.common.config import Config  # noqa: E402
from baselines.common.data import CustomDataset  # noqa: E402
from baselines.densetransformer_3dino.src.model import build_model  # noqa: E402
from baselines.ijepa.data import build_transforms  # noqa: E402
from ensemble.analyze_davpt_prompt_explainability import (  # noqa: E402
    choose_split_frame,
    install_key_value_ablation,
    sha256_file,
)


SEEDS = (42, 43, 44, 45, 46)
RUN_ROOT = ROOT / "checkpoints" / "13. 3DINO + DenseBus Weighted Sum + DA-VPT"
INPUT_ROOT = ROOT / "output" / "prompt_explainability"
OUTPUT_ROOT = ROOT / "output" / "prompt_explainability" / "davpt_b2_fulltest_all5_masked_seed42_46_20261122"
PLOT_ROOT = ROOT / "latex_dacn" / "graphics" / "results"
LABELS = tuple(f"KL{i}" for i in range(5))


def confusion_matrix(labels: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    matrix = np.zeros((5, 5), dtype=np.int64)
    np.add.at(matrix, (labels.astype(int), predictions.astype(int)), 1)
    return matrix


def load_baseline(seed: int, expected_ids: set[str], expected_labels: dict[str, int]):
    path = INPUT_ROOT / f"davpt_b2_fulltest_seed{seed}_20261121" / "paired_prompt_ablation_cases.csv"
    frame = pd.read_csv(path)
    baseline = frame.loc[frame["condition"] == "baseline", ["sample_id", "true_kl", "prediction"]]
    if len(baseline) != len(expected_ids) or set(baseline.sample_id.astype(str)) != expected_ids:
        raise ValueError(f"Full-test baseline IDs do not match test CSV for seed {seed}")
    baseline_labels = dict(zip(baseline.sample_id.astype(str), baseline.true_kl.astype(int)))
    if baseline_labels != expected_labels:
        raise ValueError(f"Full-test baseline labels do not match test CSV for seed {seed}")
    return baseline


def run_seed(seed: int, args) -> tuple[pd.DataFrame, pd.DataFrame]:
    run_dir = args.run_root / f"seed{seed}"
    checkpoint_path = run_dir / "best.pt"
    meta_path = run_dir / "meta.json"
    for path in (checkpoint_path, meta_path, args.csv, args.data_root, args.pretrained):
        if not path.exists():
            raise FileNotFoundError(path)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model_kwargs = dict(meta.get("model_kwargs", {}))
    if model_kwargs.get("prompt_mode") != "davpt" or int(model_kwargs.get("num_prompts", 0)) != 5:
        raise ValueError(f"Expected five-prompt DA-VPT checkpoint for seed {seed}")
    if model_kwargs.get("prompt_head_mode", "cls") != "cls":
        raise ValueError(f"Expected CLS-only B2 head for seed {seed}")

    config = Config(
        csv_path=str(args.csv.resolve()),
        data_root=str(args.data_root.resolve()),
        data_pipeline="ijepa_r1",
        pretrained_path=str(args.pretrained.resolve()),
        out_dir=str((args.out_dir / f"seed{seed}").resolve()),
        mode="ordinal",
        seed=seed,
        model_kwargs=model_kwargs,
    )
    model = build_model(config)
    model, checkpoint = load_checkpoint(
        model, str(checkpoint_path), device="cpu", strict=True, verbose=True
    )
    model.eval().to(args.device)
    state = install_key_value_ablation(model)
    state["removed"] = list(range(5))

    frame = choose_split_frame(args.csv, "test", 0, 42)
    _, eval_transform = build_transforms()
    dataset = CustomDataset(frame, str(args.data_root), eval_transform, mode="ordinal")
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    labels = frame["kl_grade"].to_numpy(dtype=np.int64)
    sample_ids = frame["mri_path"].astype(str).to_numpy()
    amp = bool(meta.get("config", {}).get("amp", False) and args.device.type == "cuda")
    prediction_rows = []

    for index, (images, _) in enumerate(loader):
        images = images.to(device=args.device, dtype=torch.float32, non_blocking=args.device.type == "cuda")
        with torch.inference_mode():
            if amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(images)
            else:
                logits = model(images)
        prediction = int(logits.float().argmax(dim=-1).item())
        prediction_rows.append({
            "sample_id": sample_ids[index],
            "true_kl": int(labels[index]),
            "prediction": prediction,
            "correct": int(prediction == labels[index]),
        })
        if (index + 1) % 100 == 0 or index + 1 == len(loader):
            print(f"seed {seed}: masked all prompts {index + 1}/{len(loader)}", flush=True)

    state["removed"] = []
    result = pd.DataFrame(prediction_rows)
    if len(result) != 1636:
        raise ValueError(f"Expected 1,636 test predictions for seed {seed}; got {len(result)}")
    baseline = load_baseline(
        seed,
        set(sample_ids.tolist()),
        dict(zip(sample_ids.tolist(), labels.tolist())),
    )

    seed_dir = args.out_dir / f"seed{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(seed_dir / "all5_prompts_masked_predictions.csv", index=False)
    info = {
        "analysis": "inference-only DA-VPT B2 all-five-prompts key/value masking",
        "seed": seed,
        "split": "test",
        "sample_count": len(result),
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "csv_sha256": sha256_file(args.csv),
        "pretrained_sha256": sha256_file(args.pretrained),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "masked_prompt_ids": [0, 1, 2, 3, 4],
        "mask": "mask prompt key/value columns in all MHSA blocks; CLS-only classifier; no retraining",
        "batch_size": 1,
        "amp_bfloat16": amp,
        "num_workers": args.num_workers,
        "baseline_source": str((INPUT_ROOT / f"davpt_b2_fulltest_seed{seed}_20261121" / "paired_prompt_ablation_cases.csv").resolve()),
        "interpretation_limit": "fixed-checkpoint diagnostic on a previously inspected test split; not independent confirmation",
    }
    (seed_dir / "analysis_metadata.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    del model, loader, dataset
    if args.device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return result, baseline


def plot_summary(results: dict[int, pd.DataFrame], baselines: dict[int, pd.DataFrame], out_dir: Path):
    matrices = {"baseline": [], "all5_masked": []}
    supports = None
    for seed in SEEDS:
        masked = results[seed]
        base = baselines[seed]
        joined = masked.merge(
            base[["sample_id", "prediction"]].rename(columns={"prediction": "baseline_prediction"}),
            on="sample_id", validate="one_to_one",
        )
        if not np.array_equal(joined.true_kl.to_numpy(), joined.true_kl.to_numpy()):
            raise ValueError(f"Mismatched labels in paired cases for seed {seed}")
        y = joined.true_kl.to_numpy(dtype=int)
        current_supports = np.bincount(y, minlength=5)
        if supports is None:
            supports = current_supports
        elif not np.array_equal(supports, current_supports):
            raise ValueError("Test supports differ across seeds")
        matrices["baseline"].append(confusion_matrix(y, joined.baseline_prediction.to_numpy()))
        matrices["all5_masked"].append(confusion_matrix(y, joined.prediction.to_numpy()))

    mean_counts = {key: np.stack(value).mean(axis=0) for key, value in matrices.items()}
    rates = {key: mean_counts[key] / supports[:, None] for key in matrices}
    accuracy = {
        key: float(np.mean([np.trace(matrix) / matrix.sum() for matrix in matrices[key]]))
        for key in matrices
    }
    stem = "davpt_b2_all5_prompts_masked_confusion_seed42_46"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for true_idx, true_label in enumerate(LABELS):
        for pred_idx, pred_label in enumerate(LABELS):
            rows.append({
                "true_label": true_label,
                "predicted_label": pred_label,
                "test_support": int(supports[true_idx]),
                "baseline_mean_count_per_seed": mean_counts["baseline"][true_idx, pred_idx],
                "baseline_mean_row_rate": rates["baseline"][true_idx, pred_idx],
                "all5_masked_mean_count_per_seed": mean_counts["all5_masked"][true_idx, pred_idx],
                "all5_masked_mean_row_rate": rates["all5_masked"][true_idx, pred_idx],
                "masked_minus_baseline_pp": 100 * (rates["all5_masked"][true_idx, pred_idx] - rates["baseline"][true_idx, pred_idx]),
            })
    pd.DataFrame(rows).to_csv(out_dir / f"{stem}.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.0), constrained_layout=True)
    for ax, key, title in zip(
        axes,
        ("baseline", "all5_masked"),
        (f"Baseline\nMean Accuracy {accuracy['baseline']:.2%}",
         f"Che cả 5 prompt\nMean Accuracy {accuracy['all5_masked']:.2%}"),
    ):
        image = ax.imshow(rates[key], cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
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
                rate = rates[key][true_idx, pred_idx]
                color = "white" if rate >= 0.52 else "#172033"
                ax.text(
                    pred_idx, true_idx,
                    f"{rate:.1%}\n({mean_counts[key][true_idx, pred_idx]:.1f})",
                    ha="center", va="center", color=color, fontsize=9.5,
                )
    colorbar = fig.colorbar(image, ax=axes, fraction=0.035, pad=0.025)
    colorbar.set_label("Tỷ lệ chuẩn hóa theo hàng")
    fig.suptitle(
        "DA-VPT B2: confusion matrix trước và sau khi che đồng thời cả 5 prompt\n"
        "Paired re-inference, batch 1 + BF16; mỗi ô: tỷ lệ hàng (số ca trung bình/seed)\n"
        "Accuracy baseline chính thức: 67,16 ± 0,54% (eval batch 4)",
        fontsize=14,
    )
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Mean baseline accuracy (paired analysis): {accuracy['baseline']:.6f}")
    print(f"Mean accuracy after masking all five prompts: {accuracy['all5_masked']:.6f}")
    print("Mean row-normalized all-five-masked confusion matrix (%):")
    print(np.array2string(rates["all5_masked"] * 100, precision=2, suppress_small=True))
    print(f"Summary figure: {out_dir / f'{stem}.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--input-root", type=Path, default=INPUT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--plot-dir", type=Path, default=PLOT_ROOT)
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "unified_xray_mri_label.csv")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "SAG_3D_DESS_v2_full" / "MRI_Numpy")
    parser.add_argument("--pretrained", type=Path, default=ROOT / "pretrained" / "3dino_vit_weights.pth")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.device = torch.device(args.device)
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    test_frame = choose_split_frame(args.csv, "test", 0, 42)
    expected_ids = set(test_frame["mri_path"].astype(str))
    if len(expected_ids) != 1636:
        raise ValueError(f"Expected 1,636 unique test paths; found {len(expected_ids)}")
    results, baselines = {}, {}
    for seed in SEEDS:
        results[seed], baselines[seed] = run_seed(seed, args)
    plot_summary(results, baselines, args.plot_dir)


if __name__ == "__main__":
    main()

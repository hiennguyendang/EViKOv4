"""Refresh DA-VPT B2 figures from the saved full-test batch-4 outputs.

No model is loaded and no inference is performed. The third figure averages
the five saved conditional attention maps for the same validation KL2 case
used in the existing five-prompt image.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANALYSIS_ROOT = ROOT / "output" / "prompt_explainability"
DEFAULT_SUFFIX = "bs4_retry2_20261122"
DEFAULT_RESULTS = ROOT / "latex_dacn" / "graphics" / "results"
PILOT_SEED42 = DEFAULT_ANALYSIS_ROOT / "davpt_b2_seed42_pilot_20261120"
DEFAULT_DATA_ROOT = ROOT / "data" / "SAG_3D_DESS_v2_full" / "MRI_Numpy"
SEEDS = (42, 43, 44, 45, 46)
GRADES = tuple(range(5))
CONDITIONS = tuple([f"remove_prompt_{i}" for i in GRADES] + ["remove_all_prompts"])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_fulltest_inputs(analysis_root: Path, suffix: str):
    case_frames: dict[int, pd.DataFrame] = {}
    relation_frames: dict[int, pd.DataFrame] = {}
    reference_ids: list[str] | None = None
    reference_labels: list[int] | None = None
    for seed in SEEDS:
        directory = analysis_root / f"davpt_b2_fulltest_seed{seed}_{suffix}"
        metadata_path = directory / "analysis_metadata.json"
        cases_path = directory / "paired_prompt_ablation_cases.csv"
        relation_path = directory / "prompt_class_relation_cases.csv"
        for path in (metadata_path, cases_path, relation_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            int(metadata.get("seed", -1)) != seed
            or metadata.get("split") != "test"
            or int(metadata.get("evaluation_batch_size", -1)) != 4
            or int(metadata.get("sample_count", -1)) != 1636
        ):
            raise ValueError(f"seed {seed} is not a complete batch-4 test analysis: {directory}")

        cases = pd.read_csv(cases_path)
        baseline = cases.loc[cases.condition == "baseline"].drop_duplicates("sample_id")
        ids = baseline.sample_id.astype(str).tolist()
        labels = baseline.true_kl.astype(int).tolist()
        if len(ids) != 1636:
            raise ValueError(f"seed {seed} has {len(ids)} baseline test cases, expected 1636")
        if reference_ids is None:
            reference_ids, reference_labels = ids, labels
        elif ids != reference_ids or labels != reference_labels:
            raise ValueError(f"test cohort/order differs for seed {seed}")
        missing = set(["baseline", *CONDITIONS]) - set(cases.condition.unique())
        if missing:
            raise ValueError(f"seed {seed} is missing conditions: {sorted(missing)}")

        relation = pd.read_csv(relation_path)
        if relation.sample_id.astype(str).tolist() != ids:
            raise ValueError(f"prompt relation rows do not match baseline order for seed {seed}")
        if relation.true_kl.astype(int).tolist() != labels:
            raise ValueError(f"prompt relation labels do not match baseline for seed {seed}")
        case_frames[seed] = cases
        relation_frames[seed] = relation
    return case_frames, relation_frames


def paired_class_effects(case_frames: dict[int, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for seed, cases in case_frames.items():
        baseline = (
            cases.loc[cases.condition == "baseline", ["sample_id", "true_kl", "correct"]]
            .drop_duplicates("sample_id")
            .set_index("sample_id")
        )
        for condition in CONDITIONS:
            ablated = (
                cases.loc[cases.condition == condition, ["sample_id", "true_kl", "correct"]]
                .drop_duplicates("sample_id")
                .set_index("sample_id")
                .reindex(baseline.index)
            )
            if ablated.correct.isna().any() or not ablated.true_kl.equals(baseline.true_kl):
                raise ValueError(f"paired patient IDs/labels differ for seed {seed}, {condition}")
            delta = ablated.correct.astype(float) - baseline.correct.astype(float)
            for grade in GRADES:
                selected = baseline.true_kl == grade
                rows.append({
                    "seed": seed,
                    "condition": condition,
                    "true_kl": grade,
                    "n_cases": int(selected.sum()),
                    "delta_accuracy_pp": float(delta[selected].mean() * 100.0),
                })
    return pd.DataFrame(rows)


def prompt_similarity_confusion(relation_frames: dict[int, pd.DataFrame]) -> np.ndarray:
    matrix = np.zeros((5, 5), dtype=np.float64)
    support = np.zeros(5, dtype=np.int64)
    for relation in relation_frames.values():
        labels = relation.true_kl.to_numpy(dtype=np.int64)
        predictions = relation.prompt_similarity_argmax.to_numpy(dtype=np.int64)
        np.add.at(matrix, (labels, predictions), 1)
        support += np.bincount(labels, minlength=5)
    return matrix / np.maximum(support[:, None], 1)


def plot_class_masking_summary(
    relation_frames: dict[int, pd.DataFrame], effects: pd.DataFrame, output_dir: Path
) -> None:
    confusion = prompt_similarity_confusion(relation_frames)
    assigned_rows = []
    for grade in GRADES:
        selected = effects.loc[
            (effects.condition == f"remove_prompt_{grade}") & (effects.true_kl == grade)
        ]
        if len(selected) != len(SEEDS):
            raise ValueError(f"expected one assigned-prompt effect per seed for KL{grade}")
        assigned_rows.extend(selected.to_dict("records"))
    assigned = pd.DataFrame(assigned_rows)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.3), constrained_layout=True)

    ax = axes[0]
    image = ax.imshow(confusion, cmap="Blues", vmin=0, vmax=1, aspect="equal")
    ax.set_title("Lớp thật và prompt gần nhất theo cosine", fontsize=12)
    ax.set_xlabel("Prompt có cosine cao nhất")
    ax.set_ylabel("Lớp KL thật")
    ax.set_xticks(GRADES, [f"P{i}" for i in GRADES])
    ax.set_yticks(GRADES, [f"KL{i}" for i in GRADES])
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    for row in GRADES:
        for col in GRADES:
            value = confusion[row, col]
            ax.text(col, row, f"{value:.1%}", ha="center", va="center",
                    color="white" if value >= 0.55 else "#162033", fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Tỷ lệ trong lớp thật")

    ax = axes[1]
    seed_colors = dict(zip(SEEDS, plt.get_cmap("tab10").colors[:len(SEEDS)]))
    for seed_index, seed in enumerate(SEEDS):
        group = assigned.loc[assigned.seed == seed].sort_values("true_kl")
        x = group.true_kl.to_numpy(dtype=float) + (seed_index - 2) * 0.055
        ax.scatter(x, group.delta_accuracy_pp, s=34, color=seed_colors[seed],
                   alpha=0.9, label=f"Seed {seed}", zorder=3)
    means = assigned.groupby("true_kl").delta_accuracy_pp.mean().reindex(GRADES)
    sds = assigned.groupby("true_kl").delta_accuracy_pp.std(ddof=1).reindex(GRADES)
    ax.errorbar(GRADES, means, yerr=sds, fmt="D", markersize=6, color="black",
                ecolor="black", capsize=4, linewidth=1.4, label="Trung bình ± SD", zorder=4)
    ax.axhline(0, color="#555555", linestyle="--", linewidth=1)
    ax.set_title("Che prompt được gán cho lớp thật", fontsize=12)
    ax.set_xlabel("Lớp thật / prompt bị che")
    ax.set_ylabel("Thay đổi Accuracy (điểm phần trăm)")
    ax.set_xticks(GRADES, [f"KL{i}\n(P{i})" for i in GRADES])
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=3,
              frameon=False, fontsize=8)

    fig.suptitle("Quan hệ prompt-lớp và ảnh hưởng của che prompt\n"
                 "Toàn bộ test, eval batch 4, năm seed (42-46)", fontsize=14)
    stem = "davpt_prompt_class_masking_summary_vi"
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_sensitivity_stability(
    effects: pd.DataFrame, stability_pairs_path: Path, output_dir: Path, suffix: str
) -> None:
    if not stability_pairs_path.is_file():
        raise FileNotFoundError(stability_pairs_path)
    pairs = pd.read_csv(stability_pairs_path)
    required = {"layer", "prompt_id", "spearman_rank_correlation", "top10pct_overlap_fraction"}
    if not required.issubset(pairs.columns):
        raise ValueError(f"attention pair table lacks columns {sorted(required - set(pairs.columns))}")

    layer_ids = [0, 6, 12, 18, 23]
    prompts = list(GRADES)
    spearman = pairs.groupby(["layer", "prompt_id"])["spearman_rank_correlation"].mean().unstack()
    overlap = pairs.groupby(["layer", "prompt_id"])["top10pct_overlap_fraction"].mean().unstack()
    spearman = spearman.reindex(index=layer_ids, columns=prompts).to_numpy(dtype=float)
    overlap = overlap.reindex(index=layer_ids, columns=prompts).to_numpy(dtype=float)

    condition_order = [*CONDITIONS]
    effect_mean = np.zeros((len(condition_order), 5), dtype=float)
    effect_sd = np.zeros_like(effect_mean)
    for row_idx, condition in enumerate(condition_order):
        for grade in GRADES:
            values = effects.loc[
                (effects.condition == condition) & (effects.true_kl == grade), "delta_accuracy_pp"
            ].to_numpy(dtype=float)
            if len(values) != len(SEEDS):
                raise ValueError(f"expected five seed values for {condition}, KL{grade}")
            effect_mean[row_idx, grade] = values.mean()
            effect_sd[row_idx, grade] = values.std(ddof=1)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig = plt.figure(figsize=(16.2, 6.4), constrained_layout=True)
    grid = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0])
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]

    ax = axes[0]
    lim = max(2.5, float(np.nanmax(np.abs(effect_mean))))
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    image = ax.imshow(effect_mean, cmap="RdBu_r", norm=norm, aspect="auto")
    row_labels = [f"Che P{i}" for i in GRADES] + ["Che cả 5"]
    ax.set_title("Độ nhạy Accuracy khi che prompt\nMean ± SD giữa seed (điểm %)", fontsize=10)
    ax.set_xlabel("Lớp thật")
    ax.set_ylabel("Can thiệp")
    ax.set_xticks(GRADES, [f"KL{i}" for i in GRADES])
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    for row in range(effect_mean.shape[0]):
        for col in range(effect_mean.shape[1]):
            value, sd = effect_mean[row, col], effect_sd[row, col]
            text_color = "white" if abs(value) > lim * 0.48 else "#172033"
            ax.text(col, row, f"{value:+.1f}\n±{sd:.1f}", ha="center", va="center",
                    color=text_color, fontsize=7.8)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Mean Δ Accuracy (điểm %)" )

    stability_image = None
    for panel_idx, (ax, matrix, title, cmap) in enumerate([
        (axes[1], spearman, "Spearman giữa bản đồ attention", "viridis"),
        (axes[2], overlap, "Overlap top-10% patch", "magma"),
    ]):
        img = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        stability_image = img
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Prompt")
        ax.set_ylabel("Block 3DINO" if panel_idx == 0 else "")
        ax.set_xticks(range(5), [f"P{i}" for i in prompts])
        ax.set_yticks(range(5), [str(x) for x in layer_ids])
        for row in range(5):
            for col in range(5):
                val = matrix[row, col]
                ax.text(col, row, f"{val:.2f}", ha="center", va="center",
                        color="white" if val < 0.5 else "#172033", fontsize=8)
    if stability_image is not None:
        fig.colorbar(stability_image, ax=axes[1:], fraction=0.035, pad=0.025,
                     label="Chỉ số ổn định (0-1)")

    fig.suptitle("Độ nhạy theo che prompt và độ ổn định attention\n"
                 "Toàn bộ test, eval batch 4, năm seed (42-46)", fontsize=14)
    stem = "davpt_prompt_sensitivity_stability_5seed"
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    effects.to_csv(output_dir / f"{stem}_class_effects_by_seed.csv", index=False)
    (output_dir / f"{stem}_metadata.json").write_text(
        json.dumps({
            "analysis": "full-test DA-VPT prompt masking sensitivity and attention map stability",
            "split": "test",
            "sample_count_per_seed": 1636,
            "seeds": list(SEEDS),
            "evaluation_batch_size": 4,
            "sensitivity_measure": "paired per-class Accuracy change after masking one or all prompt key/value positions",
            "stability_measure": "cross-seed-pair Spearman rank correlation and top-10-percent patch overlap, averaged over patients",
            "source_suffix": suffix,
            "no_new_inference": True,
        }, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def plot_mean_prompt_attention(
    analysis_root: Path, results_dir: Path, data_root: Path, suffix: str
) -> None:
    analysis_dir = analysis_root / "davpt_b2_seed42_pilot_20261120"
    attention_path = analysis_dir / "prompt_patch_attention.npz"
    cases_path = analysis_dir / "paired_prompt_ablation_cases.csv"
    for path in (attention_path, cases_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    cases = pd.read_csv(cases_path)
    baseline = cases.loc[cases.condition == "baseline"].drop_duplicates("sample_id")
    candidates = baseline.loc[baseline.true_kl == 2]
    if candidates.empty:
        raise ValueError("the fixed validation pilot does not contain a KL2 case")
    sample_id = str(candidates.iloc[0].sample_id)

    with np.load(attention_path, allow_pickle=False) as attention:
        case_ids = attention["case_ids"].astype(str)
        layers = attention["layers"].astype(int)
        maps = attention["conditional_mean_head"].astype(np.float32)
        masses = attention["original_patch_attention_mass"].astype(np.float32)
    matches = np.flatnonzero(case_ids == sample_id)
    if len(matches) != 1:
        raise ValueError(f"expected one stored attention map for {sample_id}; got {len(matches)}")
    layer_matches = np.flatnonzero(layers == 23)
    if len(layer_matches) != 1:
        raise ValueError(f"attention maps do not include one block 23 map: {layers.tolist()}")
    case_idx, layer_pos = int(matches[0]), int(layer_matches[0])
    if maps.shape[2] != 5:
        raise ValueError(f"expected five prompt maps, got {maps.shape[2]}")
    mean_map = maps[case_idx, layer_pos].mean(axis=0, dtype=np.float32)
    mean_map /= max(float(mean_map.sum()), 1e-12)

    mri_path = data_root / sample_id
    if not mri_path.is_file():
        raise FileNotFoundError(mri_path)
    with np.load(mri_path, allow_pickle=False) as archive:
        volume = archive["data"].astype(np.float32)
    if tuple(volume.shape) != (120, 160, 160):
        raise ValueError(f"expected R1 MRI shape (120,160,160), got {volume.shape}")

    mid_d, mid_h, mid_w = (size // 2 for size in volume.shape)
    patch_mid = (5, 5, 5)
    planes = [
        (volume[mid_d], mean_map[patch_mid[0]], volume.shape[1:], "Mặt phẳng độ sâu"),
        (volume[:, mid_h, :], mean_map[:, patch_mid[1], :], (volume.shape[0], volume.shape[2]), "Mặt phẳng vành"),
        (volume[:, :, mid_w], mean_map[:, :, patch_mid[2]], (volume.shape[0], volume.shape[1]), "Mặt phẳng đứng dọc"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.8), constrained_layout=True)
    for ax, (mri_slice, map_slice, target_size, title) in zip(axes, planes):
        resized = F.interpolate(
            torch.from_numpy(map_slice.copy())[None, None],
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )[0, 0].numpy()
        lo, hi = np.percentile(mri_slice, (1, 99))
        display_mri = np.clip((mri_slice - lo) / max(float(hi - lo), 1e-8), 0, 1)
        ax.imshow(display_mri, cmap="gray")
        ax.imshow(resized, cmap="turbo", alpha=0.48)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Ca validation KL2 - block 23\nTrung bình đều attention có điều kiện của P0-P4",
                 fontsize=13)
    stem = "davpt_prompt_attention_mean5_kl2_seed42"
    fig.savefig(results_dir / f"{stem}.png", dpi=280, bbox_inches="tight", facecolor="white")
    fig.savefig(results_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    meta = {
        "analysis": "equal-weight mean of the five DA-VPT conditional prompt-to-patch attention maps",
        "source_split": "validation",
        "source_analysis": str(analysis_dir.resolve()),
        "attention_npz_sha256": sha256(attention_path),
        "sample_id": sample_id,
        "true_kl": 2,
        "seed": 42,
        "block": 23,
        "prompt_count": 5,
        "map_normalization": "arithmetic mean of each prompt map normalized conditionally over image patches; final map renormalized to sum to one",
        "mean_original_patch_attention_mass_by_prompt": masses[case_idx, layer_pos].tolist(),
        "new_inference_run": False,
        "interpretation_limit": "equal-weight visualization summary; it is not a model-generated single prompt and does not establish anatomical localization",
    }
    (results_dir / f"{stem}_metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, default=DEFAULT_ANALYSIS_ROOT)
    parser.add_argument("--suffix", default=DEFAULT_SUFFIX)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    case_frames, relation_frames = read_fulltest_inputs(args.analysis_root.resolve(), args.suffix)
    effects = paired_class_effects(case_frames)
    effects.to_csv(
        args.results_dir / "davpt_prompt_sensitivity_stability_5seed_class_effects_by_seed.csv",
        index=False,
    )
    plot_class_masking_summary(relation_frames, effects, args.results_dir.resolve())
    stability_pairs = (
        args.analysis_root.resolve()
        / f"davpt_b2_fulltest_{args.suffix}_summary"
        / "attention_stability"
        / "attention_stability_pairs.csv"
    )
    plot_sensitivity_stability(effects, stability_pairs, args.results_dir.resolve(), args.suffix)
    plot_mean_prompt_attention(
        args.analysis_root.resolve(), args.results_dir.resolve(), args.data_root.resolve(), args.suffix
    )
    print(f"refreshed report figures from full-test batch-4 outputs: {args.results_dir.resolve()}")
    print("no model checkpoint was loaded; no inference was run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

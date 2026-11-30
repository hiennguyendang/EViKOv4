"""Plot the equal-weight mean DA-VPT attention map over the full test set.

This consumes the saved batch-4 attention maps for seeds 42-46. It does not
load a model or run inference. The grayscale background is the mean of each
test patient's percentile-normalized central MRI slices; it is a cohort-level
template, not a scan belonging to one patient.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_ROOT = ROOT / "output" / "prompt_explainability"
DATA_ROOT = ROOT / "data" / "SAG_3D_DESS_v2_full" / "MRI_Numpy"
RESULTS_DIR = ROOT / "latex_dacn" / "graphics" / "results"
SUFFIX = "bs4_retry2_20261122"
SEEDS = tuple(range(42, 47))
EXPECTED_CASES = 1636
PROMPT_COUNT = 5
BLOCK_ID = 23
GRID_SHAPE = (10, 10, 10)
STEM = "davpt_prompt_attention_mean_fulltest_5seed_block23"


def percentile_normalize(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32, copy=False)
    low, high = np.percentile(image, (1, 99))
    return np.clip((image - low) / max(float(high - low), 1e-8), 0, 1)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_seed_attention(seed: int, reference_ids: np.ndarray | None):
    seed_dir = ANALYSIS_ROOT / f"davpt_b2_fulltest_seed{seed}_{SUFFIX}"
    metadata_path = seed_dir / "analysis_metadata.json"
    attention_path = seed_dir / "prompt_patch_attention.npz"
    relation_path = seed_dir / "prompt_class_relation_cases.csv"
    for path in (metadata_path, attention_path, relation_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        int(metadata.get("seed", -1)) != seed
        or metadata.get("split") != "test"
        or int(metadata.get("evaluation_batch_size", -1)) != 4
        or int(metadata.get("sample_count", -1)) != EXPECTED_CASES
        or int(metadata.get("prompt_count", -1)) != PROMPT_COUNT
    ):
        raise ValueError(f"seed {seed} metadata does not describe the expected full test run")

    with np.load(attention_path, allow_pickle=False) as data:
        case_ids = data["case_ids"].astype(str)
        layers = data["layers"].astype(int)
        maps = data["conditional_mean_head"]
        masses = data["original_patch_attention_mass"].astype(np.float64)

    if len(case_ids) != EXPECTED_CASES or maps.shape != (
        EXPECTED_CASES, 5, PROMPT_COUNT, *GRID_SHAPE
    ):
        raise ValueError(f"seed {seed} has an unexpected attention array shape: {maps.shape}")
    if not np.isfinite(maps).all():
        raise ValueError(f"seed {seed} contains non-finite attention values")
    if reference_ids is not None and not np.array_equal(case_ids, reference_ids):
        raise ValueError(f"test case order differs for seed {seed}")

    relation = pd.read_csv(relation_path)
    if relation.sample_id.astype(str).tolist() != case_ids.tolist():
        raise ValueError(f"test labels are not aligned with attention maps for seed {seed}")
    labels = relation.true_kl.to_numpy(dtype=np.int64)
    if np.any((labels < 0) | (labels > 4)):
        raise ValueError(f"seed {seed} contains invalid KL labels")
    if not np.array_equal(layers, np.asarray([0, 6, 12, 18, 23])):
        raise ValueError(f"seed {seed} has unexpected attention layers: {layers.tolist()}")

    block_pos = int(np.flatnonzero(layers == BLOCK_ID)[0])
    # Each prompt map is already conditionally normalized over image patches.
    # Sum over patients, leaving one mean map for each of the five prompts.
    prompt_sums = maps[:, block_pos].astype(np.float64).sum(axis=0)
    prompt_means = prompt_sums / EXPECTED_CASES
    class_prompt_means = []
    for grade in range(5):
        selected = labels == grade
        if not selected.any():
            raise ValueError(f"seed {seed} has no test cases for KL{grade}")
        class_prompt_means.append(
            maps[selected, block_pos].astype(np.float64).mean(axis=0)
        )
    class_prompt_means = np.stack(class_prompt_means, axis=0)
    patch_mass_by_prompt = masses[:, block_pos].mean(axis=0)
    return (
        case_ids,
        labels,
        prompt_means,
        class_prompt_means,
        patch_mass_by_prompt,
        attention_path,
    )


def mean_test_mri_planes(case_ids: np.ndarray, labels: np.ndarray):
    depth_sum = np.zeros((160, 160), dtype=np.float64)
    coronal_sum = np.zeros((120, 160), dtype=np.float64)
    sagittal_sum = np.zeros((120, 160), dtype=np.float64)
    class_depth_sum = np.zeros((5, 160, 160), dtype=np.float64)
    class_coronal_sum = np.zeros((5, 120, 160), dtype=np.float64)
    class_sagittal_sum = np.zeros((5, 120, 160), dtype=np.float64)
    class_counts = np.bincount(labels, minlength=5)
    for index, case_id in enumerate(case_ids):
        mri_path = DATA_ROOT / str(case_id)
        if not mri_path.is_file():
            raise FileNotFoundError(mri_path)
        with np.load(mri_path, allow_pickle=False) as archive:
            volume = archive["data"]
        if volume.shape != (120, 160, 160):
            raise ValueError(f"expected R1 shape (120,160,160), got {volume.shape}: {mri_path}")
        depth_sum += percentile_normalize(volume[60])
        coronal_sum += percentile_normalize(volume[:, 80, :])
        sagittal_sum += percentile_normalize(volume[:, :, 80])
        grade = int(labels[index])
        class_depth_sum[grade] += percentile_normalize(volume[60])
        class_coronal_sum[grade] += percentile_normalize(volume[:, 80, :])
        class_sagittal_sum[grade] += percentile_normalize(volume[:, :, 80])
    count = len(case_ids)
    overall_planes = (depth_sum / count, coronal_sum / count, sagittal_sum / count)
    class_planes = [
        (
            class_depth_sum[grade] / class_counts[grade],
            class_coronal_sum[grade] / class_counts[grade],
            class_sagittal_sum[grade] / class_counts[grade],
        )
        for grade in range(5)
    ]
    return overall_planes, class_planes


def plot(mean_map: np.ndarray, mri_planes, case_count: int) -> None:
    depth_mri, coronal_mri, sagittal_mri = mri_planes
    depth_attention = mean_map[5, :, :]
    coronal_attention = mean_map[:, 5, :]
    sagittal_attention = mean_map[:, :, 5]
    planes = [
        (depth_mri, depth_attention, "Mặt phẳng độ sâu"),
        (coronal_mri, coronal_attention, "Mặt phẳng vành"),
        (sagittal_mri, sagittal_attention, "Mặt phẳng đứng dọc"),
    ]
    vmax = max(float(att.max()) for _, att, _ in planes)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.0), constrained_layout=True)
    heatmap = None
    for ax, (mri, attention, title) in zip(axes, planes):
        ax.imshow(mri, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        extent = (-0.5, mri.shape[1] - 0.5, mri.shape[0] - 0.5, -0.5)
        heatmap = ax.imshow(
            attention * 100,
            cmap="turbo",
            alpha=0.52,
            vmin=0,
            vmax=vmax * 100,
            interpolation="bilinear",
            extent=extent,
        )
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    if heatmap is not None:
        fig.colorbar(
            heatmap,
            ax=axes,
            fraction=0.026,
            pad=0.025,
            label="Attention có điều kiện trung bình / patch (%)",
        )
    fig.suptitle(
        "DA-VPT B2: attention trung bình trên toàn bộ test\n"
        f"{case_count:,} bệnh nhân × 5 prompt × 5 seed (42–46), block {BLOCK_ID}",
        fontsize=13,
    )
    fig.text(
        0.5,
        -0.015,
        "Nền xám: trung bình các lát trung tâm đã chuẩn hóa theo từng bệnh nhân. "
        "Map là trung bình có điều kiện trên patch tokens, không phải bản đồ nhân quả hay định vị cho một ca.",
        ha="center",
        va="top",
        fontsize=8,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_DIR / f"{STEM}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(RESULTS_DIR / f"{STEM}.png", dpi=280, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_prompt_maps(mean_by_prompt: np.ndarray, mri_planes, case_count: int) -> None:
    depth_mri, coronal_mri, sagittal_mri = mri_planes
    background_planes = [depth_mri, coronal_mri, sagittal_mri]
    plane_titles = ["Mặt phẳng độ sâu", "Mặt phẳng vành", "Mặt phẳng đứng dọc"]
    attention_planes = [
        [maps[5, :, :], maps[:, 5, :], maps[:, :, 5]]
        for maps in mean_by_prompt
    ]
    # One shared scale makes intensity comparable across P0-P4.
    vmax = max(float(plane.max()) for group in attention_planes for plane in group)

    def draw_overlay(ax, mri, attention, scale_max):
        ax.imshow(mri, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        extent = (-0.5, mri.shape[1] - 0.5, mri.shape[0] - 0.5, -0.5)
        return ax.imshow(
            attention * 100,
            cmap="turbo",
            alpha=0.52,
            vmin=0,
            vmax=scale_max * 100,
            interpolation="bilinear",
            extent=extent,
        )

    # Combined overview: each row is one prompt; each column is one plane.
    fig, axes = plt.subplots(5, 3, figsize=(13.2, 15.6), constrained_layout=True)
    last_heatmap = None
    for prompt_id in range(PROMPT_COUNT):
        for plane_id in range(3):
            ax = axes[prompt_id, plane_id]
            last_heatmap = draw_overlay(
                ax, background_planes[plane_id], attention_planes[prompt_id][plane_id], vmax
            )
            if prompt_id == 0:
                ax.set_title(plane_titles[plane_id], fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])
            if plane_id == 0:
                ax.set_ylabel(f"P{prompt_id}", fontsize=12, rotation=0, labelpad=24)
    if last_heatmap is not None:
        fig.colorbar(
            last_heatmap,
            ax=axes,
            fraction=0.025,
            pad=0.02,
            label="Attention có điều kiện trung bình / patch (%)",
        )
    fig.suptitle(
        "DA-VPT B2: attention riêng từng prompt trên toàn bộ test\n"
        f"{case_count:,} bệnh nhân × 5 seed (42–46), block {BLOCK_ID}; cùng thang màu",
        fontsize=14,
    )
    fig.text(
        0.5,
        -0.006,
        "Nền xám là trung bình lát MRI đã chuẩn hóa theo từng bệnh nhân. "
        "Mỗi map là trung bình có điều kiện trên patch tokens; đây không phải bản đồ nhân quả.",
        ha="center",
        va="top",
        fontsize=8,
    )
    combined_stem = "davpt_prompt_attention_mean_fulltest_allprompts_5seed_block23"
    fig.savefig(RESULTS_DIR / f"{combined_stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(
        RESULTS_DIR / f"{combined_stem}.png", dpi=240, bbox_inches="tight", facecolor="white"
    )
    plt.close(fig)

    # Separate triptychs are useful when inspecting each prompt at full size.
    for prompt_id in range(PROMPT_COUNT):
        prompt_vmax = max(float(plane.max()) for plane in attention_planes[prompt_id])
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.0), constrained_layout=True)
        last_heatmap = None
        for plane_id, ax in enumerate(axes):
            last_heatmap = draw_overlay(
                ax,
                background_planes[plane_id],
                attention_planes[prompt_id][plane_id],
                prompt_vmax,
            )
            ax.set_title(plane_titles[plane_id], fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])
        if last_heatmap is not None:
            fig.colorbar(
                last_heatmap,
                ax=axes,
                fraction=0.026,
                pad=0.025,
                label="Attention có điều kiện trung bình / patch (%)",
            )
        fig.suptitle(
            f"DA-VPT B2: P{prompt_id} — mean trên {case_count:,} ca test, 5 seed (42–46), "
            f"block {BLOCK_ID}; thang màu riêng",
            fontsize=12,
        )
        prompt_stem = f"davpt_prompt_attention_mean_fulltest_p{prompt_id}_5seed_block23"
        fig.savefig(RESULTS_DIR / f"{prompt_stem}.pdf", bbox_inches="tight", facecolor="white")
        fig.savefig(
            RESULTS_DIR / f"{prompt_stem}.png", dpi=280, bbox_inches="tight", facecolor="white"
        )
        plt.close(fig)


def plot_kl_prompt_maps(
    mean_by_kl_prompt: np.ndarray,
    mri_planes_by_kl,
    class_counts: np.ndarray,
) -> float:
    plane_titles = ["Mặt phẳng độ sâu", "Mặt phẳng vành", "Mặt phẳng đứng dọc"]
    attention_planes = [
        [maps[5, :, :], maps[:, 5, :], maps[:, :, 5]]
        for kl_maps in mean_by_kl_prompt
        for maps in kl_maps
    ]
    # A single scale is shared by every KL figure and every prompt.
    shared_vmax = max(float(plane.max()) for group in attention_planes for plane in group)

    def draw_overlay(ax, mri, attention):
        ax.imshow(mri, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        extent = (-0.5, mri.shape[1] - 0.5, mri.shape[0] - 0.5, -0.5)
        return ax.imshow(
            attention * 100,
            cmap="turbo",
            alpha=0.52,
            vmin=0,
            vmax=shared_vmax * 100,
            interpolation="bilinear",
            extent=extent,
        )

    for grade in range(5):
        background_planes = mri_planes_by_kl[grade]
        fig, axes = plt.subplots(5, 3, figsize=(13.2, 15.6), constrained_layout=True)
        last_heatmap = None
        for prompt_id in range(PROMPT_COUNT):
            maps = mean_by_kl_prompt[grade, prompt_id]
            attention_for_prompt = [maps[5, :, :], maps[:, 5, :], maps[:, :, 5]]
            for plane_id in range(3):
                ax = axes[prompt_id, plane_id]
                last_heatmap = draw_overlay(
                    ax, background_planes[plane_id], attention_for_prompt[plane_id]
                )
                if prompt_id == 0:
                    ax.set_title(plane_titles[plane_id], fontsize=11)
                ax.set_xticks([])
                ax.set_yticks([])
                if plane_id == 0:
                    ax.set_ylabel(f"P{prompt_id}", fontsize=12, rotation=0, labelpad=24)
        if last_heatmap is not None:
            fig.colorbar(
                last_heatmap,
                ax=axes,
                fraction=0.025,
                pad=0.02,
                label="Attention có điều kiện trung bình / patch (%)",
            )
        fig.suptitle(
            f"DA-VPT B2: attention theo prompt — test KL{grade}\n"
            f"n={int(class_counts[grade])} bệnh nhân × 5 seed (42–46), block {BLOCK_ID}; "
            "thang màu chung cho mọi KL và prompt",
            fontsize=13,
        )
        fig.text(
            0.5,
            -0.006,
            "Nền xám: trung bình lát MRI đã chuẩn hóa trong nhóm KL này. "
            "Mỗi map là trung bình có điều kiện trên patch tokens; không phải bản đồ nhân quả.",
            ha="center",
            va="top",
            fontsize=8,
        )
        stem = f"davpt_prompt_attention_mean_fulltest_kl{grade}_5prompts_5seed_block23"
        fig.savefig(RESULTS_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
        fig.savefig(RESULTS_DIR / f"{stem}.png", dpi=240, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return shared_vmax


def main() -> None:
    reference_ids = None
    reference_labels = None
    seed_prompt_means = []
    seed_class_prompt_means = []
    seed_patch_masses = []
    source_paths = []
    for seed in SEEDS:
        (
            case_ids,
            labels,
            prompt_means,
            class_prompt_means,
            patch_masses,
            attention_path,
        ) = load_seed_attention(seed, reference_ids)
        if reference_ids is None:
            reference_ids = case_ids
            reference_labels = labels
        elif not np.array_equal(labels, reference_labels):
            raise ValueError(f"test labels differ for seed {seed}")
        seed_prompt_means.append(prompt_means)
        seed_class_prompt_means.append(class_prompt_means)
        seed_patch_masses.append(patch_masses)
        source_paths.append(attention_path)

    # Equal weight per seed, patient and prompt; every individual map has unit
    # mass over image patches, so the final average is normalized to sum to one.
    mean_by_prompt = np.stack(seed_prompt_means, axis=0).mean(axis=0)
    mean_map = mean_by_prompt.mean(axis=0)
    mean_map /= max(float(mean_map.sum()), 1e-12)
    mean_by_kl_prompt = np.stack(seed_class_prompt_means, axis=0).mean(axis=0)
    mean_by_kl_prompt /= np.maximum(
        mean_by_kl_prompt.sum(axis=(-3, -2, -1), keepdims=True), 1e-12
    )
    patch_mass_by_seed_prompt = np.stack(seed_patch_masses, axis=0)

    mri_planes, mri_planes_by_kl = mean_test_mri_planes(reference_ids, reference_labels)
    plot(mean_map, mri_planes, len(reference_ids))
    plot_prompt_maps(mean_by_prompt, mri_planes, len(reference_ids))
    class_counts = np.bincount(reference_labels, minlength=5)
    shared_kl_vmax = plot_kl_prompt_maps(
        mean_by_kl_prompt, mri_planes_by_kl, class_counts
    )

    np.savez_compressed(
        RESULTS_DIR / f"{STEM}.npz",
        mean_attention=mean_map.astype(np.float32),
        mean_attention_by_prompt=mean_by_prompt.astype(np.float32),
        layers=np.asarray([0, 6, 12, 18, 23], dtype=np.int64),
        seeds=np.asarray(SEEDS, dtype=np.int64),
        case_ids=reference_ids,
    )
    class_npz_stem = "davpt_prompt_attention_mean_fulltest_by_kl_5seed_block23"
    np.savez_compressed(
        RESULTS_DIR / f"{class_npz_stem}.npz",
        mean_attention_by_kl_prompt=mean_by_kl_prompt.astype(np.float32),
        class_counts=class_counts.astype(np.int64),
        seeds=np.asarray(SEEDS, dtype=np.int64),
        case_ids=reference_ids,
        true_kl=reference_labels,
    )
    metadata = {
        "analysis": "equal-weight mean of conditional DA-VPT prompt-to-patch attention over the full test cohort",
        "split": "test",
        "sample_count": int(len(reference_ids)),
        "seeds": list(SEEDS),
        "prompt_count": PROMPT_COUNT,
        "attention_map_count": int(len(reference_ids) * len(SEEDS) * PROMPT_COUNT),
        "evaluation_batch_size": 4,
        "block": BLOCK_ID,
        "patch_grid": list(GRID_SHAPE),
        "normalization": "each saved prompt map is conditional over image patches; average equally by patient, prompt and seed; renormalize final map to sum to one",
        "class_counts": {f"KL{i}": int(class_counts[i]) for i in range(5)},
        "class_weighting": "natural test-set prevalence; not class-balanced",
        "mean_original_image_patch_attention_mass_by_seed_prompt": patch_mass_by_seed_prompt.tolist(),
        "mean_original_image_patch_attention_mass_by_prompt": patch_mass_by_seed_prompt.mean(axis=0).tolist(),
        "mean_map_sum": float(mean_map.sum()),
        "attention_sources": [
            {"seed": seed, "path": str(path.resolve()), "sha256": sha256(path)}
            for seed, path in zip(SEEDS, source_paths)
        ],
        "mri_background": "mean of per-patient central MRI slices normalized independently to their 1st and 99th percentiles",
        "new_inference_run": False,
        "interpretation_limit": "cohort-level descriptive average; it is not patient-specific and does not establish anatomical causality",
        "per_prompt_figures": "separate P0-P4 triptychs use prompt-specific color scales; the combined 5-row figure uses one shared color scale",
        "per_kl_figures": "five separate figures, one per true KL grade, each with five prompt rows and three planes",
        "per_kl_color_scale": "shared across all grades and prompts",
        "per_kl_attention_map_count": {
            f"KL{i}": int(class_counts[i] * len(SEEDS) * PROMPT_COUNT) for i in range(5)
        },
        "per_kl_shared_vmax_percent_per_patch": float(shared_kl_vmax * 100),
    }
    (RESULTS_DIR / f"{STEM}_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote full-test mean attention figure to {RESULTS_DIR / (STEM + '.pdf')}")
    print("Used saved batch-4 attention maps; no model was loaded and no inference was run.")


if __name__ == "__main__":
    main()

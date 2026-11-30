"""Matched patch-token perturbation for class-assigned DA-VPT prompts.

This validation-only follow-up compares removing patch content from the
highest-attention, lowest-attention, or random patch locations for the prompt
assigned to each patient's true KL grade. Patch content is replaced at the
patch-embedding output by that patient's mean patch embedding; positional
embeddings and all downstream tokens remain intact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
sys.path.insert(0, str(CODE / "baselines"))
sys.path.insert(0, str(CODE))

from common.checkpoint import load_checkpoint  # noqa: E402
from common.config import Config  # noqa: E402
from common.data import CustomDataset  # noqa: E402
from densetransformer_3dino.src.model import build_model  # noqa: E402
from ijepa.data import build_transforms  # noqa: E402
from analyze_davpt_prompt_explainability import (  # noqa: E402
    capture_attention,
    choose_validation_frame,
    prompt_patch_maps,
    sha256_file,
)


def true_class_margin(logits: torch.Tensor, label: int) -> float:
    values = logits.detach().float().reshape(-1)
    other = torch.cat([values[:label], values[label + 1:]])
    return float((values[label] - other.max()).item())


def deterministic_random_patches(
    case_id: str,
    prompt_id: int,
    sampling_seed: int,
    salt: str,
    patch_count: int,
    excluded: set[int],
    count: int,
) -> list[int]:
    key = f"{sampling_seed}|{case_id}|{prompt_id}|{salt}".encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    candidates = np.asarray(
        [idx for idx in range(patch_count) if idx not in excluded], dtype=np.int64
    )
    if candidates.size < count:
        raise RuntimeError("not enough candidate patch positions for random control")
    return np.random.default_rng(seed).choice(
        candidates, size=count, replace=False
    ).astype(int).tolist()


def patch_embedding_replacement(
    model,
    patch_ids: list[list[int]],
    replacement_mode: str,
    donor_ids: list[list[int] | None],
):
    """Return a batch-aware hook replacing selected patch-token contents."""

    def replace(_module, _inputs, output):
        if output.ndim != 3 or output.shape[0] != len(patch_ids):
            raise RuntimeError(
                "expected patch embeddings with shape (batch, patches, dim), got "
                f"{tuple(output.shape)}"
            )
        source = output
        output = output.clone()
        for batch_idx, selected_ids in enumerate(patch_ids):
            indices = torch.as_tensor(selected_ids, device=output.device, dtype=torch.long)
            if indices.numel() == 0 or int(indices.max()) >= output.shape[1]:
                raise RuntimeError("selected patch index is empty or exceeds patch count")
            if replacement_mode == "mean":
                values = source[batch_idx].mean(dim=0, keepdim=True).expand(indices.numel(), -1)
            elif replacement_mode == "donor_token":
                donors = donor_ids[batch_idx]
                if donors is None or len(donors) != len(selected_ids):
                    raise RuntimeError("donor-token mode requires one donor index per selected patch")
                donor_indices = torch.as_tensor(donors, device=output.device, dtype=torch.long)
                values = source[batch_idx].index_select(0, donor_indices)
            else:
                raise ValueError(f"unknown replacement mode: {replacement_mode}")
            output[batch_idx, indices, :] = values
        return output

    return model.backbone.patch_embed.register_forward_hook(replace)


def bootstrap_mean_ci(values: np.ndarray, seed: int, iterations: int = 4000):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None, None
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, values.size, size=(iterations, values.size))
    means = values[sampled].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-per-class", type=int, default=20)
    parser.add_argument("--sampling-seed", type=int, default=42)
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--top-fraction", type=float, default=None,
                        help="single perturbation fraction (legacy single-size form)")
    parser.add_argument("--top-fractions", type=float, nargs="+", default=None,
                        help="sweep multiple matched patch fractions in one pass")
    parser.add_argument("--replacement-modes", nargs="+", choices=["mean", "donor_token"],
                        default=["mean"])
    parser.add_argument("--intervention-batch-size", type=int, default=2)
    parser.add_argument("--random-repeats", type=int, default=3)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    checkpoint_path = args.checkpoint.resolve()
    meta_path = run_dir / "meta.json"
    for path in (meta_path, checkpoint_path, args.csv, args.data_root, args.pretrained):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.max_per_class < 0 or args.random_repeats < 1 or args.intervention_batch_size < 1:
        raise ValueError("max-per-class must be >= 0; repeats and intervention batch must be positive")
    top_fractions = args.top_fractions or [args.top_fraction if args.top_fraction is not None else 0.01]
    top_fractions = sorted(set(float(value) for value in top_fractions))
    if not top_fractions or any(not 0.0 < value < 0.5 for value in top_fractions):
        raise ValueError("top fractions must be in (0, 0.5)")
    replacement_modes = list(dict.fromkeys(args.replacement_modes))
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model_kwargs = dict(meta.get("model_kwargs", {}))
    if (
        model_kwargs.get("prompt_mode") != "davpt"
        or int(model_kwargs.get("num_prompts", 0)) != 5
        or model_kwargs.get("prompt_head_mode", "cls") != "cls"
        or model_kwargs.get("last_prompt_to_head", False)
    ):
        raise ValueError("expected standard five-prompt DA-VPT with CLS-only head")

    config = Config(
        csv_path=str(args.csv.resolve()),
        data_root=str(args.data_root.resolve()),
        data_pipeline="ijepa_r1",
        pretrained_path=str(args.pretrained.resolve()),
        out_dir=str(args.out_dir.resolve()),
        mode="ordinal",
        seed=int(meta.get("config", {}).get("seed", 42)),
        model_kwargs=model_kwargs,
    )
    model = build_model(config)
    model, checkpoint = load_checkpoint(
        model, str(checkpoint_path), device="cpu", strict=True, verbose=True
    )
    model.eval()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    model.to(device)
    if args.layer < 0 or args.layer >= model.depth:
        raise ValueError(f"layer must be in [0, {model.depth - 1}]")

    frame = choose_validation_frame(args.csv, args.max_per_class, args.sampling_seed)
    _, eval_transform = build_transforms()
    dataset = CustomDataset(frame, str(args.data_root), eval_transform, mode="ordinal")
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    labels = frame["kl_grade"].to_numpy(dtype=np.int64)
    case_ids = frame["mri_path"].astype(str).to_numpy()
    qkv_cache, handles = capture_attention(model, [args.layer])
    patch_count = int(model.backbone.pos_embed.shape[1] - 1)
    patch_count_side = int(round(patch_count ** (1 / 3)))
    if patch_count_side ** 3 != patch_count:
        raise ValueError(f"expected cubic patch grid, got {patch_count} patches")
    patch_size = tuple(int(x) for x in model.backbone.patch_embed.proj.kernel_size)
    replacement_counts = {
        fraction: max(1, int(round(patch_count * fraction)))
        for fraction in top_fractions
    }
    rows: list[dict[str, Any]] = []
    amp = bool(meta.get("config", {}).get("amp", False) and device.type == "cuda")

    try:
        for index, (images, _) in enumerate(loader):
            images = images.to(device=device, dtype=torch.float32)
            label = int(labels[index])
            prompt_id = label  # B2's fixed identity prompt-to-grade assignment.
            case_id = str(case_ids[index])
            with torch.inference_mode():
                if amp:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        baseline_logits = model(images)
                else:
                    baseline_logits = model(images)
            maps, _, _ = prompt_patch_maps(model, qkv_cache, [args.layer])
            prompt_map = maps[0, prompt_id].reshape(-1).astype(np.float64)
            high_order = np.argsort(prompt_map, kind="stable")
            low_order = np.argsort(prompt_map, kind="stable")
            max_count = max(replacement_counts.values())
            high_max = high_order[-max_count:]
            low_max = low_order[:max_count]
            excluded = set(high_max.tolist()) | set(low_max.tolist())
            random_orders = [
                deterministic_random_patches(
                    case_id,
                    prompt_id,
                    args.sampling_seed,
                    f"random-{repeat}",
                    patch_count,
                    excluded,
                    max_count,
                )
                for repeat in range(args.random_repeats)
            ]
            interventions: list[dict[str, Any]] = []
            for fraction in top_fractions:
                count = replacement_counts[fraction]
                selected_by_condition = [
                    ("high_attention", high_order[-count:].astype(int).tolist()),
                    ("low_attention", low_order[:count].astype(int).tolist()),
                    *[
                        (f"random_{repeat}", random_order[:count])
                        for repeat, random_order in enumerate(random_orders)
                    ],
                ]
                for mode in replacement_modes:
                    for condition, selected_ids in selected_by_condition:
                        donor_ids = None
                        if mode == "donor_token":
                            donor_ids = deterministic_random_patches(
                                case_id,
                                prompt_id,
                                args.sampling_seed,
                                f"donor-{fraction:g}-{condition}",
                                patch_count,
                                set(selected_ids),
                                count,
                            )
                        interventions.append({
                            "top_fraction": fraction,
                            "replacement_mode": mode,
                            "condition": condition,
                            "selected_ids": selected_ids,
                            "donor_ids": donor_ids,
                        })
            baseline_margin = true_class_margin(baseline_logits[0], label)
            baseline_prediction = int(baseline_logits[0].argmax().item())
            for mode in replacement_modes:
                mode_interventions = [
                    item for item in interventions if item["replacement_mode"] == mode
                ]
                for start in range(0, len(mode_interventions), args.intervention_batch_size):
                    chunk = mode_interventions[start:start + args.intervention_batch_size]
                    hook = patch_embedding_replacement(
                        model,
                        [item["selected_ids"] for item in chunk],
                        mode,
                        [item["donor_ids"] for item in chunk],
                    )
                    try:
                        intervention_images = images.expand(len(chunk), *images.shape[1:]).contiguous()
                        with torch.inference_mode():
                            if amp:
                                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                    logits = model(intervention_images)
                            else:
                                logits = model(intervention_images)
                    finally:
                        hook.remove()
                    for intervention_idx, item in enumerate(chunk):
                        logits_row = logits[intervention_idx]
                        prediction = int(logits_row.argmax().item())
                        margin = true_class_margin(logits_row, label)
                        rows.append({
                            "sample_id": case_id,
                            "true_kl": label,
                            "prompt_id": prompt_id,
                            "layer": int(args.layer),
                            "top_fraction": item["top_fraction"],
                            "replacement_mode": item["replacement_mode"],
                            "condition": item["condition"],
                            "replaced_patch_count": len(item["selected_ids"]),
                            "replaced_patch_ids": json.dumps(item["selected_ids"]),
                            "donor_patch_ids": json.dumps(item["donor_ids"] or []),
                            "baseline_prediction": baseline_prediction,
                            "prediction": prediction,
                            "baseline_correct": baseline_prediction == label,
                            "correct": prediction == label,
                            "baseline_true_class_margin": baseline_margin,
                            "true_class_margin": margin,
                            "margin_delta_vs_baseline": margin - baseline_margin,
                            "prediction_changed_vs_baseline": prediction != baseline_prediction,
                        })
            if (index + 1) % 10 == 0 or index + 1 == len(loader):
                print(f"processed validation cases {index + 1}/{len(loader)}", flush=True)
    finally:
        for handle in handles:
            handle.remove()

    cases = pd.DataFrame(rows)
    cases.to_csv(args.out_dir / "patch_perturbation_cases.csv", index=False)
    summary_rows = []
    for label in range(5):
        for fraction_index, fraction in enumerate(top_fractions):
            for mode_index, mode in enumerate(replacement_modes):
                subset = cases.loc[
                    (cases.true_kl == label)
                    & (cases.top_fraction == fraction)
                    & (cases.replacement_mode == mode)
                ]
                pivot_margin = subset.pivot(
                    index="sample_id", columns="condition", values="margin_delta_vs_baseline"
                )
                pivot_correct = subset.pivot(
                    index="sample_id", columns="condition", values="correct"
                )
                random_columns = [f"random_{repeat}" for repeat in range(args.random_repeats)]
                random_margin = pivot_margin[random_columns].mean(axis=1)
                contrasts = {
                    "high_attention": pivot_margin["high_attention"],
                    "low_attention": pivot_margin["low_attention"],
                    "random_mean": random_margin,
                    "high_minus_random": pivot_margin["high_attention"] - random_margin,
                    "high_minus_low": pivot_margin["high_attention"] - pivot_margin["low_attention"],
                }
                bootstrap_seed = (
                    config.seed + label * 100_000 + fraction_index * 1_000 + mode_index * 100
                )
                for condition in ("high_attention", "low_attention", "random_mean"):
                    correct = (
                        pivot_correct[random_columns].mean(axis=1)
                        if condition == "random_mean"
                        else pivot_correct[condition].astype(float)
                    )
                    values = contrasts[condition].to_numpy()
                    ci_low, ci_high = bootstrap_mean_ci(values, bootstrap_seed)
                    summary_rows.append({
                        "true_kl": label,
                        "prompt_id": label,
                        "top_fraction": fraction,
                        "replacement_mode": mode,
                        "condition": condition,
                        "n_patients": int(len(pivot_margin)),
                        "mean_margin_delta_vs_baseline": float(values.mean()),
                        "margin_delta_ci95_low": ci_low,
                        "margin_delta_ci95_high": ci_high,
                        "mean_accuracy_under_perturbation": float(correct.mean()),
                        "baseline_accuracy": float(subset.baseline_correct.mean()),
                    })
                for contrast_index, contrast_name in enumerate(("high_minus_random", "high_minus_low")):
                    values = contrasts[contrast_name].to_numpy()
                    ci_low, ci_high = bootstrap_mean_ci(
                        values, bootstrap_seed + 50 + contrast_index
                    )
                    summary_rows.append({
                        "true_kl": label,
                        "prompt_id": label,
                        "top_fraction": fraction,
                        "replacement_mode": mode,
                        "condition": contrast_name,
                        "n_patients": int(values.size),
                        "mean_margin_delta_vs_baseline": float(values.mean()),
                        "margin_delta_ci95_low": ci_low,
                        "margin_delta_ci95_high": ci_high,
                        "mean_accuracy_under_perturbation": float("nan"),
                        "baseline_accuracy": float(subset.baseline_correct.mean()),
                    })
    pd.DataFrame(summary_rows).to_csv(
        args.out_dir / "patch_perturbation_summary.csv", index=False
    )

    metadata = {
        "analysis": "matched DA-VPT prompt-attention patch-token perturbation",
        "split": "validation",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "pretrained_sha256": sha256_file(args.pretrained),
        "csv_sha256": sha256_file(args.csv),
        "seed": int(config.seed),
        "validation_sampling_seed": int(args.sampling_seed),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "sample_count": int(len(frame)),
        "max_per_class": int(args.max_per_class),
        "layer": int(args.layer),
        "prompt_selection": "fixed B2 prompt assigned to each patient's true KL grade",
        "patch_grid": [patch_count_side] * 3,
        "patch_embedding_kernel": list(patch_size),
        "top_fractions": top_fractions,
        "replacement_counts": {str(key): value for key, value in replacement_counts.items()},
        "replacement_modes": replacement_modes,
        "random_repeats": int(args.random_repeats),
        "intervention_batch_size": int(args.intervention_batch_size),
        "random_control_sampling": "random target positions are sampled without replacement outside the union of the highest- and lowest-attention sets at the largest tested fraction; the same random set prefix is used for smaller fractions",
        "donor_sampling": "donor source positions are sampled without replacement from the same MRI and exclude the target positions; target positional embeddings are kept",
        "replacement": {
            "mean": "replace selected patch content with the patient's mean patch embedding",
            "donor_token": "replace selected patch content with a different patch embedding from the same MRI; keep target positional embedding",
        },
        "interpretation_limit": "token-content intervention tests representation dependence; it is not pixel-space lesion occlusion or clinical localization",
        "device": str(device),
        "amp": amp,
    }
    (args.out_dir / "patch_perturbation_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"analysis outputs: {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

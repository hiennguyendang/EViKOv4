"""Compare DA-VPT prompt attention maps across seeds on the same patients."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def parse_seed_dirs(values: list[str]) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"seed directories must use SEED=PATH, got {value!r}")
        seed_text, path_text = value.split("=", 1)
        seed = int(seed_text)
        if seed in result:
            raise ValueError(f"duplicate seed {seed}")
        result[seed] = Path(path_text).resolve()
    if len(result) < 2:
        raise ValueError("provide at least two model seeds")
    return result


def rank_correlation(left: np.ndarray, right: np.ndarray) -> float:
    a = rankdata(left, method="average").astype(np.float64)
    b = rankdata(right, method="average").astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    denom = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(np.dot(a, b) / denom) if denom > 0 else float("nan")


def top_set_metrics(left: np.ndarray, right: np.ndarray, count: int) -> tuple[float, float]:
    left_ids = set(np.argsort(left, kind="stable")[-count:].tolist())
    right_ids = set(np.argsort(right, kind="stable")[-count:].tolist())
    overlap = len(left_ids & right_ids)
    union = len(left_ids | right_ids)
    return overlap / max(union, 1), overlap / count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-analysis", nargs="+", required=True, metavar="SEED=DIR")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--top-fractions", type=float, nargs="+", default=[0.01, 0.05, 0.10])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    seed_dirs = parse_seed_dirs(args.seed_analysis)
    for fraction in args.top_fractions:
        if not 0.0 < fraction < 1.0:
            raise ValueError("top fractions must be in (0, 1)")
    seeds = sorted(seed_dirs)
    case_ids = None
    labels = None
    expected_layers = None
    expected_sampling_seed = None
    maps_by_seed: dict[int, np.ndarray] = {}
    for seed in seeds:
        directory = seed_dirs[seed]
        metadata_path = directory / "analysis_metadata.json"
        attention_path = directory / "prompt_patch_attention.npz"
        cases_path = directory / "paired_prompt_ablation_cases.csv"
        for path in (metadata_path, attention_path, cases_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if int(metadata["seed"]) != seed or metadata["split"] != args.split:
            raise ValueError(f"seed or split mismatch for seed {seed}")
        sampling_seed = int(metadata.get("sampling_seed", metadata.get("validation_sampling_seed", -1)))
        if expected_sampling_seed is None:
            expected_sampling_seed = sampling_seed
        elif sampling_seed != expected_sampling_seed:
            raise ValueError("validation sampling seeds differ")
        cases = pd.read_csv(cases_path)
        baseline = cases[cases.condition == "baseline"].drop_duplicates("sample_id")
        current_ids = baseline.sample_id.astype(str).to_numpy()
        current_labels = baseline.true_kl.to_numpy(dtype=np.int64)
        with np.load(attention_path, allow_pickle=False) as data:
            current_map_ids = data["case_ids"].astype(str)
            current_layers = data["layers"].astype(int)
            current_maps = data["conditional_mean_head"].astype(np.float32)
        if not np.array_equal(current_ids, current_map_ids):
            raise ValueError(f"CSV and attention map patient order differs for seed {seed}")
        if case_ids is None:
            case_ids = current_ids
            labels = current_labels
            expected_layers = current_layers
        elif (
            not np.array_equal(case_ids, current_ids)
            or not np.array_equal(labels, current_labels)
            or not np.array_equal(expected_layers, current_layers)
        ):
            raise ValueError(f"cohort, labels, or attention layers differ for seed {seed}")
        maps_by_seed[seed] = current_maps

    if case_ids is None or expected_layers is None:
        raise RuntimeError("no attention maps were loaded")
    sample_count, layer_count, prompt_count, depth, height, width = maps_by_seed[seeds[0]].shape
    if sample_count != len(case_ids) or prompt_count != 5:
        raise ValueError("unexpected attention map dimensions")
    patch_count = depth * height * width
    fractions = sorted(set(float(x) for x in args.top_fractions))
    top_counts = {fraction: max(1, int(round(patch_count * fraction))) for fraction in fractions}

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [
        "attention_stability_pairs.csv",
        "attention_stability_summary.csv",
        "attention_stability_by_seed_pair.csv",
        "attention_stability_metadata.json",
    ]
    existing = [name for name in names if (out_dir / name).exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"outputs already exist in {out_dir}: {existing}")

    pair_rows = []
    for sample_idx, (case_id, label) in enumerate(zip(case_ids, labels)):
        for layer_pos, layer_id in enumerate(expected_layers):
            for prompt_id in range(prompt_count):
                maps = {
                    seed: maps_by_seed[seed][sample_idx, layer_pos, prompt_id].reshape(-1)
                    for seed in seeds
                }
                for seed_a, seed_b in combinations(seeds, 2):
                    left, right = maps[seed_a], maps[seed_b]
                    row = {
                        "sample_id": case_id,
                        "true_kl": int(label),
                        "layer": int(layer_id),
                        "prompt_id": prompt_id,
                        "seed_a": seed_a,
                        "seed_b": seed_b,
                        "spearman_rank_correlation": rank_correlation(left, right),
                    }
                    for fraction, count in top_counts.items():
                        jaccard, overlap_fraction = top_set_metrics(left, right, count)
                        tag = f"top{fraction * 100:g}pct"
                        row[f"{tag}_jaccard"] = jaccard
                        row[f"{tag}_overlap_fraction"] = overlap_fraction
                    pair_rows.append(row)
    pair_frame = pd.DataFrame(pair_rows)
    pair_frame.to_csv(out_dir / names[0], index=False)

    metric_columns = [
        "spearman_rank_correlation",
        *[f"top{fraction * 100:g}pct_{metric}" for fraction in top_counts for metric in ("jaccard", "overlap_fraction")],
    ]
    group_cols = ["layer", "prompt_id", "true_kl"]
    summary = pair_frame.groupby(group_cols)[metric_columns].agg(["mean", "median", "std"]).reset_index()
    summary.columns = [
        "_".join(str(part) for part in column if part).rstrip("_")
        if isinstance(column, tuple) else str(column)
        for column in summary.columns
    ]
    summary.to_csv(out_dir / names[1], index=False)
    pair_summary = pair_frame.groupby(
        ["seed_a", "seed_b", "layer", "prompt_id"], as_index=False
    )[metric_columns].mean()
    pair_summary.to_csv(out_dir / names[2], index=False)

    metadata = {
        "analysis": "cross-seed DA-VPT prompt attention stability",
        "split": args.split,
        "seeds": seeds,
        "sampling_seed": expected_sampling_seed,
        "sample_count": int(len(case_ids)),
        "prompt_count": prompt_count,
        "layers": expected_layers.tolist(),
        "patch_grid": [depth, height, width],
        "top_fractions": fractions,
        "top_counts": {str(key): value for key, value in top_counts.items()},
        "pairwise_seed_comparisons": len(seeds) * (len(seeds) - 1) // 2,
        "attention_map": "head-averaged prompt-to-patch distribution conditional on patch keys",
        "interpretation_limit": "map similarity measures spatial ranking consistency, not pathology localization or predictive necessity",
    }
    (out_dir / names[3]).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"wrote attention stability for {len(seeds)} seeds, {len(case_ids)} patients, "
        f"{layer_count} layers, and {prompt_count} prompts to {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

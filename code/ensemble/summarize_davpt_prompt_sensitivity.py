"""Summarize DA-VPT attention perturbation size/replacement sweeps across seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-dir", nargs="+", required=True, metavar="SEED=DIR")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    seed_dirs = parse_seed_dirs(args.seed_dir)
    seeds = sorted(seed_dirs)
    expected_ids = None
    expected_labels = None
    expected_sampling_seed = None
    expected_patch_count = None
    expected_fractions = None
    expected_modes = None
    frames: dict[int, pd.DataFrame] = {}
    summaries: dict[int, pd.DataFrame] = {}

    for seed in seeds:
        directory = seed_dirs[seed]
        cases_path = directory / "patch_perturbation_cases.csv"
        summary_path = directory / "patch_perturbation_summary.csv"
        metadata_path = directory / "patch_perturbation_metadata.json"
        for path in (cases_path, summary_path, metadata_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if int(metadata["seed"]) != seed or metadata["split"] != "validation":
            raise ValueError(f"seed/split mismatch for seed {seed}")
        sampling_seed = int(metadata["validation_sampling_seed"])
        fractions = sorted(float(value) for value in metadata["top_fractions"])
        modes = sorted(metadata["replacement_modes"])
        patch_grid = metadata.get("patch_grid")
        if not patch_grid or len(set(int(value) for value in patch_grid)) != 1:
            raise ValueError(f"expected cubic patch grid in seed {seed} metadata")
        patch_count = int(np.prod(patch_grid))
        if expected_sampling_seed is None:
            expected_sampling_seed = sampling_seed
            expected_fractions = fractions
            expected_modes = modes
            expected_patch_count = patch_count
        elif (
            sampling_seed != expected_sampling_seed
            or fractions != expected_fractions
            or modes != expected_modes
            or patch_count != expected_patch_count
        ):
            raise ValueError(f"sampling seed or sweep configuration differs for seed {seed}")

        cases = pd.read_csv(cases_path)
        baseline = cases.drop_duplicates("sample_id").sort_values("sample_id")
        ids = baseline.sample_id.astype(str).to_numpy()
        labels = baseline.true_kl.to_numpy(dtype=np.int64)
        if expected_ids is None:
            expected_ids, expected_labels = ids, labels
        elif not np.array_equal(ids, expected_ids) or not np.array_equal(labels, expected_labels):
            raise ValueError(f"patient cohort or labels differ for seed {seed}")
        if len(ids) != int(metadata["sample_count"]):
            raise ValueError(f"sample count mismatch for seed {seed}")
        frames[seed] = cases
        summaries[seed] = pd.read_csv(summary_path)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    output_names = [
        "attention_sensitivity_multiseed_summary.csv",
        "attention_sensitivity_multiseed_accuracy.csv",
        "attention_sensitivity_metadata.json",
    ]
    existing = [name for name in output_names if (out_dir / name).exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"outputs already exist in {out_dir}: {existing}")

    margin_rows = []
    for kl in range(5):
        for fraction in expected_fractions:
            for mode in expected_modes:
                for condition in ["high_attention", "low_attention", "random_mean", "high_minus_random", "high_minus_low"]:
                    values, ci_excludes_zero = [], []
                    for seed in seeds:
                        table = summaries[seed]
                        selected = table[
                            (table.true_kl == kl)
                            & np.isclose(table.top_fraction, fraction)
                            & (table.replacement_mode == mode)
                            & (table.condition == condition)
                        ]
                        if len(selected) != 1:
                            raise ValueError(
                                f"expected one summary row for seed={seed}, KL={kl}, "
                                f"fraction={fraction}, mode={mode}, condition={condition}"
                            )
                        row = selected.iloc[0]
                        values.append(float(row.mean_margin_delta_vs_baseline))
                        lo, hi = float(row.margin_delta_ci95_low), float(row.margin_delta_ci95_high)
                        ci_excludes_zero.append(hi < 0 or lo > 0)
                    arr = np.asarray(values, dtype=float)
                    margin_rows.append({
                        "true_kl": kl,
                        "prompt_id": kl,
                        "top_fraction": fraction,
                        "patch_count": max(1, int(round(expected_patch_count * fraction))),
                        "replacement_mode": mode,
                        "condition": condition,
                        "n_seeds": len(seeds),
                        "n_patients_per_seed": int(len(expected_ids) / 5),
                        "mean_margin_delta_across_seeds": float(arr.mean()),
                        "sd_seed_means": float(arr.std(ddof=1)),
                        "min_seed_mean": float(arr.min()),
                        "max_seed_mean": float(arr.max()),
                        "negative_seed_count": int((arr < 0).sum()),
                        "positive_seed_count": int((arr > 0).sum()),
                        "seed_patient_bootstrap_ci_excludes_zero_count": int(sum(ci_excludes_zero)),
                        "seed_means": json.dumps([float(value) for value in arr]),
                    })
    pd.DataFrame(margin_rows).to_csv(out_dir / output_names[0], index=False)

    accuracy_rows = []
    for kl in range(5):
        for fraction in expected_fractions:
            for mode in expected_modes:
                seed_values: dict[str, list[float]] = {
                    name: [] for name in ["baseline", "high_attention", "low_attention", "random_mean", "high_minus_random", "high_minus_low"]
                }
                for seed in seeds:
                    cases = frames[seed]
                    subset = cases[
                        (cases.true_kl == kl)
                        & np.isclose(cases.top_fraction, fraction)
                        & (cases.replacement_mode == mode)
                    ]
                    pivot = subset.pivot(index="sample_id", columns="condition", values="correct")
                    baseline = subset.drop_duplicates("sample_id").set_index("sample_id").loc[pivot.index, "baseline_correct"].astype(float)
                    high = pivot["high_attention"].astype(float)
                    low = pivot["low_attention"].astype(float)
                    random = pivot[[f"random_{repeat}" for repeat in range(3)]].astype(float).mean(axis=1)
                    seed_values["baseline"].append(float(baseline.mean()))
                    seed_values["high_attention"].append(float(high.mean()))
                    seed_values["low_attention"].append(float(low.mean()))
                    seed_values["random_mean"].append(float(random.mean()))
                    seed_values["high_minus_random"].append(float((high - random).mean()))
                    seed_values["high_minus_low"].append(float((high - low).mean()))
                for condition, values in seed_values.items():
                    arr = np.asarray(values, dtype=float)
                    accuracy_rows.append({
                        "true_kl": kl,
                        "prompt_id": kl,
                        "top_fraction": fraction,
                        "patch_count": max(1, int(round(expected_patch_count * fraction))),
                        "replacement_mode": mode,
                        "condition": condition,
                        "n_seeds": len(seeds),
                        "mean_accuracy_or_difference_across_seeds": float(arr.mean()),
                        "sd_seed_means": float(arr.std(ddof=1)),
                        "min_seed_mean": float(arr.min()),
                        "max_seed_mean": float(arr.max()),
                        "negative_seed_count": int((arr < 0).sum()),
                        "positive_seed_count": int((arr > 0).sum()),
                        "seed_means": json.dumps([float(value) for value in arr]),
                    })
    pd.DataFrame(accuracy_rows).to_csv(out_dir / output_names[1], index=False)

    metadata = {
        "analysis": "multi-seed DA-VPT prompt attention perturbation sensitivity",
        "split": "validation",
        "seeds": seeds,
        "validation_sampling_seed": expected_sampling_seed,
        "sample_count": int(len(expected_ids)),
        "top_fractions": expected_fractions,
        "replacement_modes": expected_modes,
        "class_counts": {str(kl): int(np.sum(expected_labels == kl)) for kl in range(5)},
        "cohort_validation": "patient IDs and labels verified identical and sorted to compare paired analyses",
        "interpretation_limit": "seed means and within-seed patient bootstrap intervals are exploratory; the pilot patients were used for validation checkpoint selection",
    }
    (out_dir / output_names[2]).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"wrote sensitivity summaries for seeds {seeds}, {len(expected_ids)} shared patients, "
        f"fractions {expected_fractions}, modes {expected_modes}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

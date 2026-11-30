"""Bootstrap mean paired effects across matched seeds and test patients.

The estimand is the mean of the five seed-specific metric differences. Each
bootstrap draw resamples patient clusters and seed IDs, keeping the same sampled
seed IDs and patient clusters paired between the two sides of a contrast.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

import analyze_selected_paired_statistics as base


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = ROOT / "output/local_ensemble_full_12_candidate_reduced_cpu_20261111"
DEFAULT_OUT = DEFAULT_ROOT / "paired_statistics_20261120_ours_3dino_ablation"
ENDPOINTS = ("Accuracy", "QWK", "Macro AUC", "KL0 AUC", "KL1 AUC", "KL2 AUC", "KL3 AUC", "KL4 AUC")


def weighted_qwk(y: np.ndarray, pred: np.ndarray, row_weights: np.ndarray) -> float:
    confusion = np.bincount(
        y * len(base.CLASSES) + pred,
        weights=row_weights,
        minlength=len(base.CLASSES) ** 2,
    ).reshape(len(base.CLASSES), len(base.CLASSES))
    total = confusion.sum()
    expected = np.outer(confusion.sum(axis=1), confusion.sum(axis=0)) / total
    labels = np.arange(len(base.CLASSES), dtype=np.float64)
    weight_matrix = ((labels[:, None] - labels[None, :]) ** 2) / (len(labels) - 1) ** 2
    denominator = float(np.sum(weight_matrix * expected))
    if denominator <= 0:
        return float("nan")
    return float(1.0 - np.sum(weight_matrix * confusion) / denominator)


def weighted_auc(binary: np.ndarray, group_ids: np.ndarray, n_groups: int,
                 row_weights: np.ndarray) -> float:
    positive = np.bincount(
        group_ids, weights=row_weights * binary, minlength=n_groups
    )
    negative = np.bincount(
        group_ids, weights=row_weights * (~binary), minlength=n_groups
    )
    negatives_below = np.cumsum(negative) - negative
    denominator = positive.sum() * negative.sum()
    if denominator <= 0:
        return float("nan")
    return float(np.dot(positive, negatives_below + 0.5 * negative) / denominator)


def sha_record(cache_hashes: list[dict[str, str]]) -> list[dict[str, str]]:
    return sorted(cache_hashes, key=lambda row: row["path"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261114)
    args = parser.parse_args()
    root = args.root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    report_dir = root / "group_top80_single_report_20261113"
    config_path = report_dir / "unique_validation_top80_configs.csv"
    archived_path = report_dir / "test_predictions_uint8.npy"
    archive_labels_path = report_dir / "test_labels.npy"
    config_index = pd.read_csv(config_path, dtype={"config_id": str})
    config_rows = {str(row.config_id): row._asdict() for row in config_index.itertuples(index=False)}
    config_positions = {str(cid): i for i, cid in enumerate(config_index["config_id"].astype(str))}
    archived_predictions = np.load(archived_path, mmap_mode="r")
    archived_labels = np.load(archive_labels_path).astype(np.int64)

    all_members: set[str] = set()
    for contrast in base.CONTRASTS:
        all_members.update(key for key in (contrast["side_a"], contrast["side_b"]) if key)
        for cid in (contrast["config_a"], contrast["config_b"]):
            if cid:
                if cid not in config_rows:
                    raise KeyError(f"selected ensemble config is missing: {cid}")
                all_members.update(ast.literal_eval(config_rows[cid]["members"]))
    cache, source_hashes = base.load_cache(root, all_members)

    anchor = cache[sorted(all_members)[0]][base.SEEDS[0]]["test"]
    sample_ids = anchor["sample_ids"].astype(str)
    patient_ids = anchor["patient_ids"].astype(str)
    labels = anchor["labels"].astype(np.int64)
    if len(labels) != 1636 or len(np.unique(patient_ids)) != 825:
        raise RuntimeError("unexpected held-out cohort size or patient cluster count")
    if not np.array_equal(labels, archived_labels):
        raise RuntimeError("test labels do not align with the archived ensemble predictions")

    for key in all_members:
        for seed in base.SEEDS:
            for split in ("validation", "test"):
                entry = cache[key][seed][split]
                base.validate_prediction_record(entry, key, seed, split)
                if split == "test":
                    if not np.array_equal(entry["sample_ids"].astype(str), sample_ids):
                        raise RuntimeError(f"test ID/order mismatch: {key} seed {seed}")
                    if not np.array_equal(entry["patient_ids"].astype(str), patient_ids):
                        raise RuntimeError(f"patient ID/order mismatch: {key} seed {seed}")
                    if not np.array_equal(entry["labels"].astype(np.int64), labels):
                        raise RuntimeError(f"test labels mismatch: {key} seed {seed}")

    score_cache: dict[tuple[str, int], np.ndarray] = {}
    config_match_checks = 0

    def scores_for(contrast: dict[str, Any], side: str, seed: int) -> np.ndarray:
        nonlocal config_match_checks
        cid = contrast[f"config_{side}"]
        key = contrast[f"side_{side}"]
        cache_id = cid or key
        lookup = (str(cache_id), seed)
        if lookup in score_cache:
            return score_cache[lookup]
        if cid is None:
            scores = cache[str(key)][seed]["test"]["probs"].astype(np.float64)
        else:
            row = config_rows[cid]
            method = contrast[f"method_{side}"]
            if str(row["group_key"]) != contrast[f"group_{side}"]:
                raise RuntimeError(f"ensemble group mismatch: {cid}")
            if str(row["method"]) != method:
                raise RuntimeError(f"ensemble rule mismatch: {cid}")
            members = ast.literal_eval(row["members"])
            test_probs = np.stack(
                [cache[name][seed]["test"]["probs"].astype(np.float64) for name in members], axis=1
            )
            val_probs = np.stack(
                [cache[name][seed]["validation"]["probs"].astype(np.float64) for name in members], axis=1
            )
            val_labels = cache[members[0]][seed]["validation"]["labels"].astype(np.int64)
            for name in members[1:]:
                ref = cache[members[0]][seed]["validation"]
                current = cache[name][seed]["validation"]
                if not np.array_equal(current["sample_ids"].astype(str), ref["sample_ids"].astype(str)):
                    raise RuntimeError(f"validation ID/order mismatch in {cid} seed {seed}")
                if not np.array_equal(current["labels"].astype(np.int64), val_labels):
                    raise RuntimeError(f"validation labels mismatch in {cid} seed {seed}")
            scores, _ = base.ensemble_scores(method, test_probs, val_labels, val_probs)
            row_index = config_positions[cid]
            expected = np.asarray(
                archived_predictions[row_index * len(base.SEEDS) + base.SEEDS.index(seed)],
                dtype=np.int64,
            )
            if not np.array_equal(scores.argmax(axis=1), expected):
                raise RuntimeError(f"ensemble prediction mismatch: {cid} seed {seed}")
            config_match_checks += 1
        score_cache[lookup] = scores
        return scores

    patient_values, inverse = np.unique(patient_ids, return_inverse=True)
    n_patients = len(patient_values)
    n_seeds = len(base.SEEDS)
    all_results: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []

    for contrast_index, contrast in enumerate(base.CONTRASTS):
        score_a = np.stack([scores_for(contrast, "a", s) for s in base.SEEDS])
        score_b = np.stack([scores_for(contrast, "b", s) for s in base.SEEDS])
        pred_a = score_a.argmax(axis=2).astype(np.int64)
        pred_b = score_b.argmax(axis=2).astype(np.int64)

        # Precompute ROC score tie groups; weighted AUCs then need only grouped sums.
        auc_group: dict[tuple[int, str, int], tuple[np.ndarray, int]] = {}
        for seed_idx in range(n_seeds):
            for side, values in (("a", score_a), ("b", score_b)):
                for cls in base.CLASSES:
                    unique_scores, group_ids = np.unique(values[seed_idx, :, cls], return_inverse=True)
                    auc_group[(seed_idx, side, cls)] = (group_ids, len(unique_scores))

        observed_seed_values = {name: np.zeros(n_seeds, dtype=np.float64) for name in ENDPOINTS}
        mean_side_values = {name: [np.zeros(n_seeds), np.zeros(n_seeds)] for name in ENDPOINTS}
        for seed_idx, seed in enumerate(base.SEEDS):
            for side, probs, preds in (("a", score_a, pred_a), ("b", score_b, pred_b)):
                acc = float(np.mean(preds[seed_idx] == labels))
                qwk = float(cohen_kappa_score(labels, preds[seed_idx], labels=list(base.CLASSES), weights="quadratic"))
                per_class_auc = [float(roc_auc_score(labels == cls, probs[seed_idx, :, cls])) for cls in base.CLASSES]
                macro_auc = float(np.mean(per_class_auc))
                values = {"Accuracy": acc, "QWK": qwk, "Macro AUC": macro_auc}
                values.update({f"KL{cls} AUC": per_class_auc[cls] for cls in base.CLASSES})
                for endpoint, value in values.items():
                    mean_side_values[endpoint][0 if side == "a" else 1][seed_idx] = value
            for endpoint in ENDPOINTS:
                observed_seed_values[endpoint][seed_idx] = (
                    mean_side_values[endpoint][0][seed_idx] - mean_side_values[endpoint][1][seed_idx]
                )

        # Validate weighted QWK and rank-based weighted AUC calculations against
        # standard metric implementations on the observed test set.
        ones = np.ones(len(labels), dtype=np.float64)
        for seed_idx in range(n_seeds):
            for side, preds, probs in (("a", pred_a, score_a), ("b", pred_b, score_b)):
                qwk_fast = weighted_qwk(labels, preds[seed_idx], ones)
                qwk_ref = cohen_kappa_score(labels, preds[seed_idx], labels=list(base.CLASSES), weights="quadratic")
                if not np.isclose(qwk_fast, qwk_ref, atol=1e-12, rtol=1e-12):
                    raise RuntimeError("weighted QWK implementation disagrees with sklearn")
                for cls in base.CLASSES:
                    groups, n_groups = auc_group[(seed_idx, side, cls)]
                    auc_fast = weighted_auc(labels == cls, groups, n_groups, ones)
                    auc_ref = roc_auc_score(labels == cls, probs[seed_idx, :, cls])
                    if not np.isclose(auc_fast, auc_ref, atol=1e-12, rtol=1e-12):
                        raise RuntimeError(f"weighted AUC implementation disagrees with sklearn for KL{cls}")

        observed_delta = {endpoint: float(np.mean(values)) for endpoint, values in observed_seed_values.items()}
        bootstrap_delta = {endpoint: np.empty(args.bootstrap, dtype=np.float64) for endpoint in ENDPOINTS}
        rng = np.random.default_rng(args.bootstrap_seed + contrast_index * 1009)

        for replicate in range(args.bootstrap):
            while True:
                sampled_patients = rng.integers(0, n_patients, size=n_patients)
                patient_counts = np.bincount(sampled_patients, minlength=n_patients)
                row_weights = patient_counts[inverse].astype(np.float64)
                if all(row_weights[labels == cls].sum() > 0 for cls in base.CLASSES):
                    break

            # Resample matched seed IDs (42-46) as pairs across the two methods.
            seed_draw = rng.integers(0, n_seeds, size=n_seeds)
            seed_counts = np.bincount(seed_draw, minlength=n_seeds).astype(np.float64)
            selected = np.flatnonzero(seed_counts)
            per_seed = {endpoint: np.zeros(n_seeds, dtype=np.float64) for endpoint in ENDPOINTS}

            for seed_idx in selected:
                acc_a = float(np.average(pred_a[seed_idx] == labels, weights=row_weights))
                acc_b = float(np.average(pred_b[seed_idx] == labels, weights=row_weights))
                per_seed["Accuracy"][seed_idx] = acc_a - acc_b
                per_seed["QWK"][seed_idx] = (
                    weighted_qwk(labels, pred_a[seed_idx], row_weights)
                    - weighted_qwk(labels, pred_b[seed_idx], row_weights)
                )
                class_deltas = []
                for cls in base.CLASSES:
                    binary = labels == cls
                    groups_a, n_a = auc_group[(seed_idx, "a", cls)]
                    groups_b, n_b = auc_group[(seed_idx, "b", cls)]
                    auc_a = weighted_auc(binary, groups_a, n_a, row_weights)
                    auc_b = weighted_auc(binary, groups_b, n_b, row_weights)
                    delta = auc_a - auc_b
                    per_seed[f"KL{cls} AUC"][seed_idx] = delta
                    class_deltas.append(delta)
                per_seed["Macro AUC"][seed_idx] = float(np.mean(class_deltas))

            for endpoint in ENDPOINTS:
                bootstrap_delta[endpoint][replicate] = float(
                    np.dot(seed_counts, per_seed[endpoint]) / n_seeds
                )

            if (replicate + 1) % 2000 == 0:
                print(f"{contrast['contrast_id']}: bootstrap {replicate + 1}/{args.bootstrap}", flush=True)

        contrast_summary: dict[str, Any] = {
            "contrast_id": contrast["contrast_id"],
            "contrast_label": contrast["label"],
            "seed_ids": list(base.SEEDS),
            "seed_pairing": "same numeric seed ID resampled jointly on both sides",
            "endpoints": {},
        }
        for endpoint in ENDPOINTS:
            a_values, b_values = mean_side_values[endpoint]
            delta_values = observed_seed_values[endpoint]
            observed = observed_delta[endpoint]
            draws = bootstrap_delta[endpoint]
            centered = draws - observed
            p_value = (1 + int(np.sum(np.abs(centered) >= abs(observed)))) / (args.bootstrap + 1)
            class_name = endpoint.removesuffix(" AUC") if endpoint.startswith("KL") else ("macro" if endpoint == "Macro AUC" else "all")
            all_results.append({
                "contrast_id": contrast["contrast_id"],
                "contrast_label": contrast["label"],
                "endpoint": endpoint,
                "class": class_name,
                "seed_pairing": "matched numeric seed IDs; resampled jointly",
                "n_seeds": n_seeds,
                "n_test_scans": len(labels),
                "n_patient_clusters": n_patients,
                "estimate_a_mean_pct": 100.0 * float(np.mean(a_values)),
                "estimate_b_mean_pct": 100.0 * float(np.mean(b_values)),
                "delta_mean_pp": 100.0 * observed,
                "delta_sd_across_seeds_pp": 100.0 * float(np.std(delta_values, ddof=1)),
                "delta_by_seed_pp": json.dumps((100.0 * delta_values).round(6).tolist()),
                "ci95_low_pp": 100.0 * float(np.quantile(draws, 0.025)),
                "ci95_high_pp": 100.0 * float(np.quantile(draws, 0.975)),
                "p_raw_hierarchical": float(p_value),
                "bootstrap_replicates": args.bootstrap,
                "bootstrap_seed": args.bootstrap_seed + contrast_index * 1009,
            })
            contrast_summary["endpoints"][endpoint] = {
                "mean_a_pct": 100.0 * float(np.mean(a_values)),
                "mean_b_pct": 100.0 * float(np.mean(b_values)),
                "delta_mean_pp": 100.0 * observed,
                "delta_sd_across_seeds_pp": 100.0 * float(np.std(delta_values, ddof=1)),
                "delta_by_seed_pp": (100.0 * delta_values).round(6).tolist(),
                "ci95_pp": [100.0 * float(np.quantile(draws, 0.025)), 100.0 * float(np.quantile(draws, 0.975))],
                "p_raw": float(p_value),
            }
        summary.append(contrast_summary)
        print(f"completed {contrast['contrast_id']}", flush=True)

    result = pd.DataFrame(all_results)
    holm_family_size = int(len(result))
    hierarchical_holm_column = f"p_holm_hierarchical_{holm_family_size}"
    result[hierarchical_holm_column] = base.holm_adjust(result["p_raw_hierarchical"].astype(float).tolist())
    result["significant_holm_0_05"] = result[hierarchical_holm_column] < 0.05

    result_path = out_dir / "hierarchical_seed_patient_bootstrap.csv"
    summary_path = out_dir / "hierarchical_seed_patient_summary.json"
    manifest_path = out_dir / "hierarchical_seed_patient_manifest.json"
    result.to_csv(result_path, index=False, encoding="utf-8-sig")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = {
        "analysis": "paired hierarchical bootstrap over matched seed IDs and patient clusters",
        "source_root": str(root),
        "output_dir": str(out_dir),
        "seed_ids": list(base.SEEDS),
        "seed_pairing_assumption": "same numeric seed IDs are treated as matched pairs between the two sides; this does not prove identical stochastic training trajectories",
        "test_scans": int(len(labels)),
        "patient_clusters": int(n_patients),
        "bootstrap_replicates": int(args.bootstrap),
        "bootstrap_seed_base": int(args.bootstrap_seed),
        "resampling": "Each replicate samples 825 patient IDs with replacement, retaining all scans per sampled patient; it also samples five seed IDs with replacement and applies the same seed draw to both sides. The estimand is the mean of seed-specific metric differences, not an ensemble of averaged predictions.",
        "endpoints": list(ENDPOINTS),
        "holm_family": f"{holm_family_size} tests: {len(base.CONTRASTS)} unique contrasts x {len(ENDPOINTS)} endpoints (Accuracy, QWK, macro AUC and five KL one-vs-rest AUCs)",
        "ensemble_vs_single_selection": "For each unique Ours-containing ensemble configuration, the strongest single member was selected by mean validation Accuracy over seeds 42-46. E2 and E3 share the same Ours-containing hybrid config and are not duplicated in this family.",
        "p_value": "two-sided null-centered hierarchical bootstrap; p=(1+#(|draw-observed|>=|observed|))/(B+1)",
        "selection_status": "exploratory; representatives/configurations were selected after test-evaluated results were available",
        "ensemble_prediction_reconstruction_checks": int(config_match_checks),
        "source_hashes": sha_record(source_hashes),
        "other_source_hashes": {
            str(config_path.relative_to(ROOT)): base.sha256(config_path),
            str(archived_path.relative_to(ROOT)): base.sha256(archived_path),
            str(archive_labels_path.relative_to(ROOT)): base.sha256(archive_labels_path),
        },
        "outputs": {
            "results_csv": str(result_path.relative_to(ROOT)),
            "summary_json": str(summary_path.relative_to(ROOT)),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {result_path}")
    print(f"wrote {summary_path}")
    print(f"wrote {manifest_path}")
    print("HOLM_REJECTIONS", int(result["significant_holm_0_05"].sum()), "of", len(result))


if __name__ == "__main__":
    main()

"""Paired exploratory statistics for the user-selected single/ensemble models.

Reconstructs ensemble scores from the already cached validation/test candidate
probabilities, verifies them against the archived 305 x 5 hard-prediction
matrix, and writes paired McNemar, cluster-bootstrap QWK, and one-vs-rest
DeLong results. It does not load checkpoints or run inference.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import binomtest, norm
from sklearn.metrics import cohen_kappa_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = ROOT / "output/local_ensemble_full_12_candidate_reduced_cpu_20261111"
DEFAULT_OUTPUT = DEFAULT_ROOT / "paired_statistics_20261120_ours_3dino_ablation"
SEEDS = (42, 43, 44, 45, 46)
CLASSES = tuple(range(5))

# The nominated methods are fixed here and matched by their exact config IDs in
# the archived validation-Top-80 index, not by searching for a favorable test row.
CONTRASTS = (
    {
        "contrast_id": "S1_ours_vs_fft",
        "label": "Single: 3DINO DenseBus weighted-sum + DA-VPT vs DenseNet MoCo full FT",
        "side_a": "3dino_densebus_weighted_sum_davpt",
        "side_b": "densenet_moco_full",
        "config_a": None,
        "config_b": None,
        "group_a": "single",
        "group_b": "single",
        "method_a": "single_model",
        "method_b": "single_model",
    },
    {
        "contrast_id": "S2_ours_vs_peft",
        "label": "Single: 3DINO DenseBus weighted-sum + DA-VPT vs Adaptformer",
        "side_a": "3dino_densebus_weighted_sum_davpt",
        "side_b": "3dino_adaptformer",
        "config_a": None,
        "config_b": None,
        "group_a": "single",
        "group_b": "single",
        "method_a": "single_model",
        "method_b": "single_model",
    },
    {
        "contrast_id": "S3_ours_vs_densebus_weighted_sum",
        "label": "Single ablation: 3DINO DenseBus weighted-sum + DA-VPT vs DenseBus weighted-sum without DA-VPT",
        "side_a": "3dino_densebus_weighted_sum_davpt",
        "side_b": "3dino_densebus_weighted_sum",
        "config_a": None,
        "config_b": None,
        "group_a": "single",
        "group_b": "single",
        "method_a": "single_model",
        "method_b": "single_model",
    },
    {
        "contrast_id": "S4_ours_vs_davpt",
        "label": "Single ablation: 3DINO DenseBus weighted-sum + DA-VPT vs 3DINO DA-VPT B2_c050",
        "side_a": "3dino_densebus_weighted_sum_davpt",
        "side_b": "3dino_davpt_b2_c050",
        "config_a": None,
        "config_b": None,
        "group_a": "single",
        "group_b": "single",
        "method_a": "single_model",
        "method_b": "single_model",
    },
    {
        "contrast_id": "E1_peft_ours_vs_no_ours",
        "label": "Ensemble PEFT: with Ours vs without Ours (hard vote)",
        "side_a": None,
        "side_b": None,
        "config_a": "212bcf613dbcba7a",
        "config_b": "b88ba711ea93eb34",
        "group_a": "peft_with_ours",
        "group_b": "peft_without_ours",
        "method_a": "hard_vote",
        "method_b": "hard_vote",
    },
    {
        "contrast_id": "E2_hybrid_ours_vs_no_ours",
        "label": "Ensemble hybrid: with Ours soft mean vs without Ours weighted soft",
        "side_a": None,
        "side_b": None,
        "config_a": "adb4472b9a57b1bb",
        "config_b": "b327935f70209d12",
        "group_a": "hybrid_with_ours",
        "group_b": "hybrid_without_ours",
        "method_a": "soft_mean",
        "method_b": "weighted_soft",
    },
    {
        "contrast_id": "E3_hybrid_ours_vs_fft",
        "label": "Ensemble: hybrid with Ours soft mean vs FFT soft mean",
        "side_a": None,
        "side_b": None,
        "config_a": "adb4472b9a57b1bb",
        "config_b": "ff850b775d88508c",
        "group_a": "hybrid_with_ours",
        "group_b": "fft_only",
        "method_a": "soft_mean",
        "method_b": "soft_mean",
    },
    # Ensemble-versus-single contrasts. The E2 and E3 Ours-containing sides
    # are the same frozen hybrid configuration (adb4472b9a57b1bb), so they
    # contribute one unique ensemble-vs-single set rather than duplicate tests.
    {
        "contrast_id": "ES1_peft_ours_vs_ours_single",
        "label": "Ensemble vs single: PEFT with Ours hard vote vs Ours single",
        "side_a": None,
        "side_b": "3dino_densebus_weighted_sum_davpt",
        "config_a": "212bcf613dbcba7a",
        "config_b": None,
        "group_a": "peft_with_ours",
        "group_b": "single",
        "method_a": "hard_vote",
        "method_b": "single_model",
    },
    {
        "contrast_id": "ES2_peft_ours_vs_adaptformer_single",
        "label": "Ensemble vs single: PEFT with Ours hard vote vs Adaptformer",
        "side_a": None,
        "side_b": "3dino_adaptformer",
        "config_a": "212bcf613dbcba7a",
        "config_b": None,
        "group_a": "peft_with_ours",
        "group_b": "single",
        "method_a": "hard_vote",
        "method_b": "single_model",
    },
    {
        "contrast_id": "ES3_hybrid_ours_vs_ours_single",
        "label": "Ensemble vs single: hybrid with Ours soft mean vs Ours single",
        "side_a": None,
        "side_b": "3dino_densebus_weighted_sum_davpt",
        "config_a": "adb4472b9a57b1bb",
        "config_b": None,
        "group_a": "hybrid_with_ours",
        "group_b": "single",
        "method_a": "soft_mean",
        "method_b": "single_model",
    },
    {
        "contrast_id": "ES4_hybrid_ours_vs_densenet_single",
        "label": "Ensemble vs single: hybrid with Ours soft mean vs DenseNet MoCo full FT",
        "side_a": None,
        "side_b": "densenet_moco_full",
        "config_a": "adb4472b9a57b1bb",
        "config_b": None,
        "group_a": "hybrid_with_ours",
        "group_b": "single",
        "method_a": "soft_mean",
        "method_b": "single_model",
    },
)

STRONGEST_MEMBER_EXPECTATIONS = {
    "ES2_peft_ours_vs_adaptformer_single": {
        "ensemble_config_id": "212bcf613dbcba7a",
        "expected_member": "3dino_adaptformer",
    },
    "ES4_hybrid_ours_vs_densenet_single": {
        "ensemble_config_id": "adb4472b9a57b1bb",
        "expected_member": "densenet_moco_full",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def holm_adjust(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    adjusted_sorted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted.tolist()


def fit_weighted_soft(labels: np.ndarray, probabilities: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Same full-validation NLL simplex fit as run_full_pool_5seed_exhaustive.py."""
    p = np.asarray(probabilities, dtype=np.float64)
    n_models = p.shape[1]

    def objective(weights: np.ndarray) -> float:
        mixed = np.einsum("m,nmc->nc", weights, p, optimize=True)
        return float(-np.log(np.clip(mixed[np.arange(len(labels)), labels], 1e-15, 1.0)).mean())

    def gradient(weights: np.ndarray) -> np.ndarray:
        mixed = np.einsum("m,nmc->nc", weights, p, optimize=True)
        selected = p[np.arange(len(labels)), :, labels]
        return -np.mean(selected / np.clip(mixed[np.arange(len(labels)), labels, None], 1e-15, None), axis=0)

    if n_models == 1:
        return np.ones(1, dtype=np.float64), {"success": True, "iterations": 0, "nll": objective(np.ones(1))}
    result = minimize(
        objective,
        np.full(n_models, 1.0 / n_models),
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints=[
            {"type": "eq", "fun": lambda w: float(w.sum() - 1), "jac": lambda w: np.ones_like(w)}
        ],
        options={"maxiter": 300, "ftol": 1e-10, "disp": False},
    )
    weights = np.clip(np.asarray(result.x, dtype=np.float64), 0.0, 1.0)
    weights /= weights.sum() if weights.sum() > 0 else 1.0
    return weights, {
        "success": bool(result.success),
        "message": str(result.message),
        "iterations": int(result.nit),
        "nll": objective(weights),
    }


def ensemble_scores(method: str, member_probabilities: np.ndarray,
                    validation_labels: np.ndarray | None = None,
                    validation_probabilities: np.ndarray | None = None):
    """Return the exact archived method score vectors and optional recipe."""
    p_test = np.asarray(member_probabilities, dtype=np.float64)  # [N, M, C]
    recipe = None
    if method == "soft_mean":
        scores = p_test.mean(axis=1)
    elif method == "hard_vote":
        labels = p_test.argmax(axis=2)
        votes = np.eye(5, dtype=np.float64)[labels].sum(axis=1)
        scores = votes + 1e-12 * p_test.mean(axis=1)
        scores /= scores.sum(axis=1, keepdims=True)
    elif method == "weighted_soft":
        if validation_labels is None or validation_probabilities is None:
            raise ValueError("weighted_soft needs full validation labels/probabilities")
        weights, fit = fit_weighted_soft(validation_labels, validation_probabilities)
        scores = np.einsum("m,nmc->nc", weights, p_test, optimize=True)
        recipe = {"weights": weights.tolist(), **fit}
    else:
        raise ValueError(f"unsupported selected ensemble method: {method}")
    scores = np.clip(scores, 0.0, None)
    scores /= np.clip(scores.sum(axis=1, keepdims=True), 1e-15, None)
    return scores, recipe


def compute_midrank(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[start:end] = 0.5 * (start + end - 1) + 1.0
        start = end
    result = np.empty(len(values), dtype=np.float64)
    result[order] = ranks
    return result


def paired_delong(labels: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray,
                  positive_class: int) -> tuple[float, float, float, float]:
    y = np.asarray(labels) == positive_class
    m, n = int(y.sum()), int((~y).sum())
    if m < 2 or n < 2:
        raise ValueError(f"DeLong needs positives and negatives: m={m} n={n}")
    scores = np.stack([scores_a[:, positive_class], scores_b[:, positive_class]], axis=0)
    positive = scores[:, y]
    negative = scores[:, ~y]
    combined = np.concatenate([positive, negative], axis=1)
    tx = np.stack([compute_midrank(row) for row in positive])
    ty = np.stack([compute_midrank(row) for row in negative])
    tz = np.stack([compute_midrank(row) for row in combined])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    covariance = np.cov(v01, ddof=1) / m + np.cov(v10, ddof=1) / n
    contrast = np.array([1.0, -1.0])
    variance = float(contrast @ covariance @ contrast)
    delta = float(aucs[0] - aucs[1])
    if variance <= 0.0:
        p_value = 1.0 if delta == 0.0 else 0.0
    else:
        p_value = float(2.0 * norm.sf(abs(delta / np.sqrt(variance))))
    return float(aucs[0]), float(aucs[1]), delta, p_value


def weighted_qwk(y: np.ndarray, prediction: np.ndarray, row_weights: np.ndarray) -> float:
    return float(cohen_kappa_score(
        y, prediction, labels=list(CLASSES), weights="quadratic", sample_weight=row_weights
    ))


def paired_cluster_bootstrap(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                             patient_ids: np.ndarray, replicates: int,
                             random_seed: int) -> dict[str, float]:
    """Cluster bootstrap both knees/rows together for paired QWK and Accuracy."""
    patients, inverse = np.unique(patient_ids.astype(str), return_inverse=True)
    n_patients = len(patients)
    rng = np.random.default_rng(random_seed)
    delta_qwk = np.empty(replicates, dtype=np.float64)
    delta_accuracy = np.empty(replicates, dtype=np.float64)
    correct_delta = (pred_a == y).astype(np.float64) - (pred_b == y).astype(np.float64)
    observed_qwk = float(cohen_kappa_score(y, pred_a, labels=list(CLASSES), weights="quadratic") -
                         cohen_kappa_score(y, pred_b, labels=list(CLASSES), weights="quadratic"))
    observed_accuracy = float((pred_a == y).mean() - (pred_b == y).mean())
    for i in range(replicates):
        sampled = rng.integers(0, n_patients, size=n_patients)
        cluster_counts = np.bincount(sampled, minlength=n_patients)
        row_weights = cluster_counts[inverse]
        delta_accuracy[i] = np.average(correct_delta, weights=row_weights)
        delta_qwk[i] = weighted_qwk(y, pred_a, row_weights) - weighted_qwk(y, pred_b, row_weights)
    # Centered paired bootstrap test of the null difference = 0, following the
    # predeclared formula in STATISTICAL_COMPARISON_PLAN_20261114.md.
    qwk_error = delta_qwk - observed_qwk
    qwk_p = (1 + int(np.sum(np.abs(qwk_error) >= abs(observed_qwk)))) / (replicates + 1)
    acc_error = delta_accuracy - observed_accuracy
    acc_p = (1 + int(np.sum(np.abs(acc_error) >= abs(observed_accuracy)))) / (replicates + 1)
    return {
        "qwk_delta_observed": observed_qwk,
        "qwk_ci_low": float(np.quantile(delta_qwk, 0.025)),
        "qwk_ci_high": float(np.quantile(delta_qwk, 0.975)),
        "qwk_bootstrap_p": float(qwk_p),
        "accuracy_delta_observed": observed_accuracy,
        "accuracy_ci_low": float(np.quantile(delta_accuracy, 0.025)),
        "accuracy_ci_high": float(np.quantile(delta_accuracy, 0.975)),
        "accuracy_cluster_bootstrap_p": float(acc_p),
    }


def paired_cluster_auc_bootstrap(y: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray,
                                patient_ids: np.ndarray, replicates: int,
                                random_seed: int) -> dict[int, dict[str, float]]:
    """Paired patient-cluster bootstrap for each one-vs-rest AUC difference."""
    y = np.asarray(y, dtype=np.int64)
    patients, inverse = np.unique(patient_ids.astype(str), return_inverse=True)
    n_patients = len(patients)
    rng = np.random.default_rng(random_seed)
    deltas = {cls: np.empty(replicates, dtype=np.float64) for cls in CLASSES}
    observed = {}
    auc_groups = {}
    for cls in CLASSES:
        binary = y == cls
        observed[cls] = float(
            roc_auc_score(binary, scores_a[:, cls]) - roc_auc_score(binary, scores_b[:, cls])
        )
        group_a, unique_a = np.unique(scores_a[:, cls], return_inverse=True)
        group_b, unique_b = np.unique(scores_b[:, cls], return_inverse=True)
        auc_groups[cls] = (
            binary,
            unique_a,
            len(group_a),
            unique_b,
            len(group_b),
        )

    def weighted_auc_delta(binary, group_a, n_groups_a, group_b, n_groups_b, row_weights):
        pos_weights_a = np.bincount(group_a, weights=row_weights * binary, minlength=n_groups_a)
        neg_weights_a = np.bincount(group_a, weights=row_weights * ~binary, minlength=n_groups_a)
        pos_weights_b = np.bincount(group_b, weights=row_weights * binary, minlength=n_groups_b)
        neg_weights_b = np.bincount(group_b, weights=row_weights * ~binary, minlength=n_groups_b)

        neg_before_a = np.cumsum(neg_weights_a) - neg_weights_a
        neg_before_b = np.cumsum(neg_weights_b) - neg_weights_b
        denom_a = pos_weights_a.sum() * neg_weights_a.sum()
        denom_b = pos_weights_b.sum() * neg_weights_b.sum()
        auc_a = np.dot(pos_weights_a, neg_before_a + 0.5 * neg_weights_a) / denom_a
        auc_b = np.dot(pos_weights_b, neg_before_b + 0.5 * neg_weights_b) / denom_b
        return float(auc_a - auc_b)

    unit_weights = np.ones(len(y), dtype=np.float64)
    for cls in CLASSES:
        binary, group_a, n_groups_a, group_b, n_groups_b = auc_groups[cls]
        ranked_delta = weighted_auc_delta(
            binary, group_a, n_groups_a, group_b, n_groups_b, unit_weights
        )
        if not np.isclose(ranked_delta, observed[cls], atol=1e-12, rtol=1e-12):
            raise RuntimeError(f"rank-based AUC check failed for KL{cls}: {ranked_delta} != {observed[cls]}")

    completed = 0
    attempts = 0
    max_attempts = replicates * 20
    while completed < replicates and attempts < max_attempts:
        attempts += 1
        sampled = rng.integers(0, n_patients, size=n_patients)
        cluster_counts = np.bincount(sampled, minlength=n_patients)
        row_weights = cluster_counts[inverse]
        valid = True
        for cls in CLASSES:
            binary = y == cls
            if row_weights[binary].sum() == 0 or row_weights[~binary].sum() == 0:
                valid = False
                break
        if not valid:
            continue
        for cls in CLASSES:
            binary, group_a, n_groups_a, group_b, n_groups_b = auc_groups[cls]
            deltas[cls][completed] = weighted_auc_delta(
                binary, group_a, n_groups_a, group_b, n_groups_b, row_weights
            )
        completed += 1
    if completed != replicates:
        raise RuntimeError(f"only completed {completed}/{replicates} valid patient-cluster AUC resamples")

    results = {}
    for cls in CLASSES:
        observed_delta = observed[cls]
        null_centered = deltas[cls] - observed_delta
        p_value = (1 + int(np.sum(np.abs(null_centered) >= abs(observed_delta)))) / (replicates + 1)
        results[cls] = {
            "delta_observed": observed_delta,
            "ci_low": float(np.quantile(deltas[cls], 0.025)),
            "ci_high": float(np.quantile(deltas[cls], 0.975)),
            "p_value": float(p_value),
        }
    return results


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def load_cache(root: Path, keys: set[str]):
    cache_root = root / "candidate_predictions"
    cache: dict[str, dict[int, dict[str, dict[str, np.ndarray]]]] = {}
    hash_rows = []
    for key in sorted(keys):
        cache[key] = {}
        for seed in SEEDS:
            cache[key][seed] = {}
            for split in ("validation", "test"):
                path = cache_root / split / f"{key}_seed{seed}.npz"
                if not path.is_file():
                    raise FileNotFoundError(path)
                cache[key][seed][split] = load_npz(path)
                hash_rows.append({"path": str(path.relative_to(ROOT)), "sha256": sha256(path)})
    return cache, hash_rows


def validate_prediction_record(record: dict[str, np.ndarray], key: str, seed: int, split: str) -> None:
    labels = np.asarray(record["labels"], dtype=np.int64)
    predictions = np.asarray(record["predictions"], dtype=np.int64)
    probabilities = np.asarray(record["probs"], dtype=np.float64)
    if probabilities.shape != (len(labels), len(CLASSES)):
        raise RuntimeError(f"probability shape mismatch: {key} seed {seed} {split}: {probabilities.shape}")
    if predictions.shape != labels.shape or not np.array_equal(predictions, probabilities.argmax(axis=1)):
        raise RuntimeError(f"saved predictions are not probability argmax: {key} seed {seed} {split}")
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise RuntimeError(f"invalid probability values: {key} seed {seed} {split}")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=2e-4, rtol=2e-4):
        raise RuntimeError(f"probabilities do not sum to one: {key} seed {seed} {split}")
    if np.any((labels < min(CLASSES)) | (labels > max(CLASSES))):
        raise RuntimeError(f"label outside declared class range: {key} seed {seed} {split}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261114)
    args = parser.parse_args()
    root = args.root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    report_dir = root / "group_top80_single_report_20261113"
    config_index_path = report_dir / "unique_validation_top80_configs.csv"
    archived_pred_path = report_dir / "test_predictions_uint8.npy"
    archived_labels_path = report_dir / "test_labels.npy"
    index = pd.read_csv(config_index_path, dtype={"config_id": str})
    config_rows = {str(row.config_id): row._asdict() for row in index.itertuples(index=False)}
    config_position = {str(cid): i for i, cid in enumerate(index["config_id"].astype(str))}
    archived_predictions = np.load(archived_pred_path, mmap_mode="r")
    archived_labels = np.load(archived_labels_path).astype(np.int64)
    if archived_predictions.shape != (len(index) * len(SEEDS), len(archived_labels)):
        raise RuntimeError("Top-80 prediction array shape does not match config index, seed list, and labels")

    all_members: set[str] = set()
    for contrast in CONTRASTS:
        for key in (contrast["side_a"], contrast["side_b"]):
            if key:
                all_members.add(key)
        for config_id in (contrast["config_a"], contrast["config_b"]):
            if config_id:
                if config_id not in config_rows:
                    raise KeyError(f"selected config is absent from validation Top-80 index: {config_id}")
                all_members.update(ast.literal_eval(config_rows[config_id]["members"]))
    cache, source_hashes = load_cache(root, all_members)

    anchor = cache[sorted(all_members)[0]][SEEDS[0]]["test"]
    ids = anchor["sample_ids"].astype(str)
    patient_ids = anchor["patient_ids"].astype(str)
    labels = anchor["labels"].astype(np.int64)
    if len(labels) != 1636 or len(np.unique(patient_ids)) != 825:
        raise RuntimeError(f"unexpected test unit counts: rows={len(labels)} patients={len(np.unique(patient_ids))}")
    if not np.array_equal(labels, archived_labels):
        raise RuntimeError("Top-80 labels do not align with the selected single-model test cache")

    # Validate case order and labels across every selected member and seed.
    for key in all_members:
        for seed in SEEDS:
            for split in ("validation", "test"):
                entry = cache[key][seed][split]
                validate_prediction_record(entry, key, seed, split)
                if split != "test":
                    continue
                if not np.array_equal(entry["sample_ids"].astype(str), ids):
                    raise RuntimeError(f"sample ID/order mismatch: {key} seed {seed}")
                if not np.array_equal(entry["patient_ids"].astype(str), patient_ids):
                    raise RuntimeError(f"patient ID/order mismatch: {key} seed {seed}")
                if not np.array_equal(entry["labels"].astype(np.int64), labels):
                    raise RuntimeError(f"test label mismatch: {key} seed {seed}")

    # Audit that the nominated strongest standalone members are the highest
    # mean-validation-Accuracy members over the matched five seeds. Test metrics
    # are not read for this selection.
    validation_selection_audit: dict[str, Any] = {}
    for contrast_id, selection in STRONGEST_MEMBER_EXPECTATIONS.items():
        config_id = selection["ensemble_config_id"]
        members = ast.literal_eval(config_rows[config_id]["members"])
        member_scores: dict[str, dict[str, Any]] = {}
        for member in members:
            seed_accuracies = []
            for seed in SEEDS:
                val_record = cache[member][seed]["validation"]
                seed_accuracies.append(float(np.mean(
                    val_record["predictions"].astype(np.int64)
                    == val_record["labels"].astype(np.int64)
                )))
            member_scores[member] = {
                "accuracy_by_seed": seed_accuracies,
                "mean_accuracy": float(np.mean(seed_accuracies)),
            }
        selected_member = max(member_scores, key=lambda key: member_scores[key]["mean_accuracy"])
        if selected_member != selection["expected_member"]:
            raise RuntimeError(
                f"strongest-member validation selection changed for {contrast_id}: "
                f"expected {selection['expected_member']}, got {selected_member}"
            )
        validation_selection_audit[contrast_id] = {
            "ensemble_config_id": config_id,
            "selection_metric": "mean validation Accuracy over seeds 42-46",
            "selected_member": selected_member,
            "member_validation_accuracy": member_scores,
        }

    score_cache: dict[tuple[str, int], tuple[np.ndarray, dict[str, Any] | None]] = {}
    prediction_cache: dict[tuple[str, int], np.ndarray] = {}
    config_recipe_rows = []

    def selected_scores(side_id: str, side_key: str | None, config_id: str | None,
                        method: str, seed: int):
        cache_key = (side_id, seed)
        if cache_key in score_cache:
            return score_cache[cache_key]
        if config_id is None:
            record = cache[str(side_key)][seed]["test"]
            scores = record["probs"].astype(np.float64)
            recipe = None
        else:
            row = config_rows[config_id]
            members = ast.literal_eval(row["members"])
            methods = str(row["method"])
            if methods != method:
                raise RuntimeError(f"method mismatch for {config_id}: {methods} != {method}")
            p_test = np.stack(
                [cache[key][seed]["test"]["probs"].astype(np.float64) for key in members], axis=1
            )
            p_val = np.stack(
                [cache[key][seed]["validation"]["probs"].astype(np.float64) for key in members], axis=1
            )
            y_val = cache[members[0]][seed]["validation"]["labels"].astype(np.int64)
            for key in members[1:]:
                val_entry = cache[key][seed]["validation"]
                ref_entry = cache[members[0]][seed]["validation"]
                if not np.array_equal(val_entry["sample_ids"].astype(str), ref_entry["sample_ids"].astype(str)):
                    raise RuntimeError(f"validation ID/order mismatch for members in {config_id} seed {seed}")
                if not np.array_equal(val_entry["labels"].astype(np.int64), y_val):
                    raise RuntimeError(f"validation labels mismatch for members in {config_id} seed {seed}")
            scores, recipe = ensemble_scores(method, p_test, y_val, p_val)
            row_pos = config_position[config_id]
            expected = np.asarray(archived_predictions[row_pos * len(SEEDS) + SEEDS.index(seed)], dtype=np.int64)
            actual = scores.argmax(axis=1)
            if not np.array_equal(actual, expected):
                mismatch = int(np.sum(actual != expected))
                raise RuntimeError(f"reconstructed {config_id} seed {seed} differs from archived hard preds: {mismatch} cases")
            if recipe is not None:
                config_recipe_rows.append({
                    "config_id": config_id,
                    "seed": seed,
                    "members": members,
                    "method": method,
                    **recipe,
                })
        prediction = scores.argmax(axis=1).astype(np.int64)
        score_cache[cache_key] = (scores, recipe)
        prediction_cache[cache_key] = prediction
        return score_cache[cache_key]

    # Ensemble sides use config IDs to prevent accidental configuration drift.
    for contrast in CONTRASTS:
        for side in ("a", "b"):
            cid = contrast[f"config_{side}"]
            if cid:
                row = config_rows[cid]
                if str(row["group_key"]) != contrast[f"group_{side}"]:
                    raise RuntimeError(f"group mismatch for {cid}")
                if str(row["method"]) != contrast[f"method_{side}"]:
                    raise RuntimeError(f"method mismatch for {cid}")

    metric_rows: list[dict[str, Any]] = []
    for contrast_index, contrast in enumerate(CONTRASTS):
        for seed in SEEDS:
            a_id = contrast["config_a"] or contrast["side_a"]
            b_id = contrast["config_b"] or contrast["side_b"]
            score_a, _ = selected_scores(a_id, contrast["side_a"], contrast["config_a"], contrast["method_a"], seed)
            score_b, _ = selected_scores(b_id, contrast["side_b"], contrast["config_b"], contrast["method_b"], seed)
            pred_a = prediction_cache[(a_id, seed)]
            pred_b = prediction_cache[(b_id, seed)]
            acc_a = float(np.mean(pred_a == labels))
            acc_b = float(np.mean(pred_b == labels))
            delta_acc = acc_a - acc_b
            b = int(np.sum((pred_a == labels) & (pred_b != labels)))
            c = int(np.sum((pred_a != labels) & (pred_b == labels)))
            mc_p = float(binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue) if b + c else 1.0
            bootstrap_seed = args.bootstrap_seed + contrast_index * 100 + seed
            boot = paired_cluster_bootstrap(labels, pred_a, pred_b, patient_ids, args.bootstrap, bootstrap_seed)
            auc_boot = paired_cluster_auc_bootstrap(
                labels, score_a, score_b, patient_ids, args.bootstrap, bootstrap_seed + 50000
            )
            qwk_a = float(cohen_kappa_score(labels, pred_a, labels=list(CLASSES), weights="quadratic"))
            qwk_b = float(cohen_kappa_score(labels, pred_b, labels=list(CLASSES), weights="quadratic"))
            auc_a = [float(roc_auc_score(labels == cls, score_a[:, cls])) for cls in CLASSES]
            auc_b = [float(roc_auc_score(labels == cls, score_b[:, cls])) for cls in CLASSES]
            auc_macro_a = float(np.mean(auc_a))
            auc_macro_b = float(np.mean(auc_b))

            common = {
                "contrast_id": contrast["contrast_id"],
                "contrast_label": contrast["label"],
                "seed": seed,
                "side_a": a_id,
                "side_b": b_id,
                "n_test_scans": int(len(labels)),
                "n_patient_clusters": int(len(np.unique(patient_ids))),
            }
            metric_rows.append({
                **common,
                "endpoint": "accuracy_mcnemar_exact_two_sided",
                "class": "all",
                "estimate_a": acc_a,
                "estimate_b": acc_b,
                "delta_a_minus_b": delta_acc,
                "delta_pp": 100.0 * delta_acc,
                "ci95_low": boot["accuracy_ci_low"],
                "ci95_high": boot["accuracy_ci_high"],
                "discordant_a_correct_b_wrong": b,
                "discordant_a_wrong_b_correct": c,
                "p_raw": mc_p,
                "p_cluster_bootstrap": boot["accuracy_cluster_bootstrap_p"],
                "cluster_ci95_low": boot["accuracy_ci_low"],
                "cluster_ci95_high": boot["accuracy_ci_high"],
                "bootstrap_replicates": args.bootstrap,
                "bootstrap_seed": bootstrap_seed,
            })
            metric_rows.append({
                **common,
                "endpoint": "qwk_patient_cluster_bootstrap",
                "class": "all",
                "estimate_a": qwk_a,
                "estimate_b": qwk_b,
                "delta_a_minus_b": qwk_a - qwk_b,
                "delta_pp": 100.0 * (qwk_a - qwk_b),
                "ci95_low": boot["qwk_ci_low"],
                "ci95_high": boot["qwk_ci_high"],
                "discordant_a_correct_b_wrong": None,
                "discordant_a_wrong_b_correct": None,
                "p_raw": boot["qwk_bootstrap_p"],
                "p_cluster_bootstrap": boot["qwk_bootstrap_p"],
                "cluster_ci95_low": boot["qwk_ci_low"],
                "cluster_ci95_high": boot["qwk_ci_high"],
                "bootstrap_replicates": args.bootstrap,
                "bootstrap_seed": bootstrap_seed,
            })

            for cls in CLASSES:
                delong_a, delong_b, delta, delong_p = paired_delong(labels, score_a, score_b, cls)
                metric_rows.append({
                    **common,
                    "endpoint": "auc_ovr_paired_delong",
                    "class": f"KL{cls}",
                    "estimate_a": delong_a,
                    "estimate_b": delong_b,
                    "delta_a_minus_b": delta,
                    "delta_pp": 100.0 * delta,
                    "ci95_low": None,
                    "ci95_high": None,
                    "discordant_a_correct_b_wrong": None,
                    "discordant_a_wrong_b_correct": None,
                    "p_raw": delong_p,
                    "p_cluster_bootstrap": auc_boot[cls]["p_value"],
                    "cluster_ci95_low": auc_boot[cls]["ci_low"],
                    "cluster_ci95_high": auc_boot[cls]["ci_high"],
                    "bootstrap_replicates": args.bootstrap,
                    "bootstrap_seed": bootstrap_seed + 50000,
                })

            metric_rows.append({
                **common,
                "endpoint": "macro_auc_descriptive_only",
                "class": "macro",
                "estimate_a": auc_macro_a,
                "estimate_b": auc_macro_b,
                "delta_a_minus_b": auc_macro_a - auc_macro_b,
                "delta_pp": 100.0 * (auc_macro_a - auc_macro_b),
                "ci95_low": None,
                "ci95_high": None,
                "discordant_a_correct_b_wrong": None,
                "discordant_a_wrong_b_correct": None,
                "p_raw": None,
                "bootstrap_p_sensitivity": None,
                "bootstrap_replicates": None,
                "bootstrap_seed": None,
            })

    result = pd.DataFrame(metric_rows)
    # Keep the requested scan-level McNemar/DeLong family and the
    # patient-cluster-bootstrap family separate. The latter is primary for
    # inference because test scans are clustered within patients.
    inferential = result[ result["endpoint"].isin([
        "accuracy_mcnemar_exact_two_sided", "qwk_patient_cluster_bootstrap", "auc_ovr_paired_delong"
    ]) ].copy()
    requested_adjusted = holm_adjust(inferential["p_raw"].astype(float).tolist())
    cluster_adjusted = holm_adjust(inferential["p_cluster_bootstrap"].astype(float).tolist())
    holm_family_size = int(len(inferential))
    requested_holm_column = f"p_holm_requested_{holm_family_size}"
    cluster_holm_column = f"p_holm_global_{holm_family_size}"
    result[requested_holm_column] = np.nan
    result.loc[inferential.index, requested_holm_column] = requested_adjusted
    result[cluster_holm_column] = np.nan
    result.loc[inferential.index, cluster_holm_column] = cluster_adjusted
    result["significant_holm_0_05"] = result[cluster_holm_column] < 0.05

    summary_rows = []
    for contrast in CONTRASTS:
        rows = result[result["contrast_id"] == contrast["contrast_id"]]
        def seed_values(endpoint, cls="all", col="delta_pp"):
            q = rows[(rows.endpoint == endpoint) & (rows["class"] == cls)].sort_values("seed")
            return [None if pd.isna(v) else float(v) for v in q[col].tolist()]
        summary_rows.append({
            "contrast_id": contrast["contrast_id"],
            "contrast_label": contrast["label"],
            "side_a_is_ours_containing": True,
            "seed_order": list(SEEDS),
            "accuracy_delta_pp_by_seed": seed_values("accuracy_mcnemar_exact_two_sided"),
            "accuracy_mcnemar_p_by_seed": seed_values("accuracy_mcnemar_exact_two_sided", col="p_raw"),
            "accuracy_requested_holm_p_by_seed": seed_values("accuracy_mcnemar_exact_two_sided", col=requested_holm_column),
            "accuracy_cluster_holm_p_by_seed": seed_values("accuracy_mcnemar_exact_two_sided", col=cluster_holm_column),
            "accuracy_mean_a_pp": 100 * float(rows[rows.endpoint == "accuracy_mcnemar_exact_two_sided"].estimate_a.mean()),
            "accuracy_mean_b_pp": 100 * float(rows[rows.endpoint == "accuracy_mcnemar_exact_two_sided"].estimate_b.mean()),
            "qwk_delta_pp_by_seed": seed_values("qwk_patient_cluster_bootstrap"),
            "qwk_ci95_pp_by_seed": [
                [100 * float(x), 100 * float(y)]
                for x, y in zip(
                    rows[rows.endpoint == "qwk_patient_cluster_bootstrap"].sort_values("seed").ci95_low,
                    rows[rows.endpoint == "qwk_patient_cluster_bootstrap"].sort_values("seed").ci95_high,
                )
            ],
            "qwk_cluster_holm_p_by_seed": seed_values("qwk_patient_cluster_bootstrap", col=cluster_holm_column),
            "qwk_mean_a_pp": 100 * float(rows[rows.endpoint == "qwk_patient_cluster_bootstrap"].estimate_a.mean()),
            "qwk_mean_b_pp": 100 * float(rows[rows.endpoint == "qwk_patient_cluster_bootstrap"].estimate_b.mean()),
            "macro_auc_delta_pp_by_seed": seed_values("macro_auc_descriptive_only", "macro"),
            "macro_auc_mean_a_pp": 100 * float(rows[rows.endpoint == "macro_auc_descriptive_only"].estimate_a.mean()),
            "macro_auc_mean_b_pp": 100 * float(rows[rows.endpoint == "macro_auc_descriptive_only"].estimate_b.mean()),
            "auc_ovr_delta_pp_mean_by_class": {
                f"KL{cls}": float(rows[(rows.endpoint == "auc_ovr_paired_delong") & (rows["class"] == f"KL{cls}")].delta_pp.mean())
                for cls in CLASSES
            },
            "auc_ovr_requested_holm_significant_seed_class": [
                {"seed": int(row.seed), "class": row["class"], "p_holm": float(row[requested_holm_column])}
                for _, row in rows[(rows.endpoint == "auc_ovr_paired_delong") & (rows[requested_holm_column] < 0.05)].iterrows()
            ],
            "auc_ovr_cluster_holm_significant_seed_class": [
                {"seed": int(row.seed), "class": row["class"], "p_holm": float(row[cluster_holm_column])}
                for _, row in rows[(rows.endpoint == "auc_ovr_paired_delong") & rows.significant_holm_0_05].iterrows()
            ],
        })

    # The archive's full prediction tensor is uint8 hard labels. Record a hash
    # and a per-config/seed exact argmax verification; probabilities for tests
    # were reconstructed from the component cache and validation-fitted recipe.
    summary_frame = pd.DataFrame(summary_rows)
    result_path = out_dir / "paired_tests.csv"
    result.to_csv(result_path, index=False, encoding="utf-8-sig")
    summary_path = out_dir / "summary_by_contrast.json"
    summary_path.write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    recipes_path = out_dir / "weighted_soft_recipes_by_seed.json"
    recipes_path.write_text(json.dumps(config_recipe_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    config_manifest = []
    for contrast in CONTRASTS:
        for side in ("a", "b"):
            cid = contrast[f"config_{side}"]
            if cid:
                row = config_rows[cid]
                config_manifest.append({
                    "config_id": cid,
                    "group_key": str(row["group_key"]),
                    "group_validation_accuracy_rank": int(row["group_val_accuracy_rank"]),
                    "global_validation_accuracy_rank": int(row["global_val_accuracy_rank"]),
                    "members": ast.literal_eval(row["members"]),
                    "method": str(row["method"]),
                })
    manifest = {
        "analysis": "paired exploratory statistics for user-nominated configurations",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_root": str(root),
        "out_dir": str(out_dir),
        "seeds": list(SEEDS),
        "test_scans": int(len(labels)),
        "unique_patient_clusters": int(len(np.unique(patient_ids))),
        "class_counts": np.bincount(labels, minlength=5).tolist(),
        "class_order": [f"KL{i}" for i in CLASSES],
        "bootstrap_replicates": args.bootstrap,
        "bootstrap_seed_base": args.bootstrap_seed,
        "requested_test_holm_family": f"{holm_family_size} tests pooled: {len(CONTRASTS) * len(SEEDS)} scan-level exact McNemar + {len(CONTRASTS) * len(SEEDS)} patient-cluster QWK bootstrap + {len(CONTRASTS) * len(SEEDS) * len(CLASSES)} scan-level one-vs-rest paired DeLong tests, all contrasts and seeds",
        "patient_cluster_bootstrap_holm_family": f"{holm_family_size} tests pooled: paired patient-cluster bootstrap for Accuracy, QWK, and each of five one-vs-rest AUCs across {len(CONTRASTS)} unique contrasts and {len(SEEDS)} seeds; this is the primary adjusted inference",
        "ensemble_vs_single_selection": "For each unique Ours-containing ensemble configuration, the strongest single member was selected by mean validation Accuracy over seeds 42-46. E2 and E3 share the same Ours-containing hybrid config and are not duplicated in this family.",
        "ensemble_vs_single_validation_audit": validation_selection_audit,
        "qwk_bootstrap_p": "two-sided null-centered paired cluster bootstrap as documented in STATISTICAL_COMPARISON_PLAN_20261114.md",
        "accuracy_and_auc_cluster_inference": "paired patient-cluster bootstrap; class-wise AUC and Accuracy use null-centered p-values with percentile 95% CIs; QWK uses the same paired cluster resamples",
        "macro_auc": "descriptive only; one-vs-rest DeLong tests are inferential; no single DeLong macro-AUC p-value",
        "selection_status": "exploratory; user-nominated representatives and ensemble choices were specified after test-evaluated outputs were available; Holm does not repair winner-selection bias",
        "prediction_alignment": "all selected component test arrays had identical sample_ids, patient_ids, and labels; aggregate matrix labels equal candidate-cache labels; each reconstructed ensemble argmax exactly matched the archived uint8 row for all five seeds",
        "selected_ensemble_configs": config_manifest,
        "candidate_source_hashes": source_hashes,
        "other_source_hashes": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (config_index_path, archived_pred_path, archived_labels_path,
                         report_dir / "test_metrics_by_config_seed.csv")
        },
        "outputs": {
            "paired_tests_csv": str(result_path.relative_to(ROOT)),
            "summary_json": str(summary_path.relative_to(ROOT)),
            "weighted_soft_recipes_json": str(recipes_path.relative_to(ROOT)),
        },
    }
    manifest_path = out_dir / "analysis_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {result_path}")
    print(f"wrote {summary_path}")
    print(f"wrote {recipes_path}")
    print(f"wrote {manifest_path}")
    print("SUMMARY")
    for row in summary_rows:
        print(json.dumps(row, ensure_ascii=False))
    print("HOLM_REJECTIONS", int(result["significant_holm_0_05"].sum()), "of", int(inferential.shape[0]))


if __name__ == "__main__":
    main()

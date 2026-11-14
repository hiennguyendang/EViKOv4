"""Generate test confusion-matrix galleries for selected ensemble configurations.

This is post-processing only: it reads the saved candidate probability caches,
reuses saved ensemble predictions where available, and fits ensemble recipes on
the validation predictions for configurations that do not already have saved
test predictions. It never loads a checkpoint or runs model inference.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier


SEEDS = (42, 43, 44, 45, 46)
KL_LABELS = tuple(f"KL{i}" for i in range(5))


def parse_list(value: Any) -> list[Any]:
    if isinstance(value, str):
        return list(ast.literal_eval(value))
    return list(value)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        arrays: dict[str, np.ndarray] = {}
        for key in archive.files:
            try:
                arrays[key] = archive[key]
            except ValueError as exc:
                if "Object arrays cannot be loaded" not in str(exc):
                    raise
        return arrays


def fit_weighted_soft(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    n_models = p.shape[1]
    if n_models == 1:
        return np.ones(1, dtype=np.float64)

    def objective(w: np.ndarray) -> float:
        mixed = np.einsum("m,nmc->nc", w, p, optimize=True)
        return float(-np.log(np.clip(mixed[np.arange(len(y)), y], 1e-15, 1.0)).mean())

    def gradient(w: np.ndarray) -> np.ndarray:
        mixed = np.einsum("m,nmc->nc", w, p, optimize=True)
        selected = p[np.arange(len(y)), :, y]
        return -np.mean(selected / np.clip(mixed[np.arange(len(y)), y, None], 1e-15, None), axis=0)

    result = minimize(
        objective,
        np.full(n_models, 1.0 / n_models),
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints=[{
            "type": "eq",
            "fun": lambda w: float(w.sum() - 1.0),
            "jac": lambda w: np.ones_like(w),
        }],
        options={"maxiter": 300, "ftol": 1e-10, "disp": False},
    )
    weights = np.clip(np.asarray(result.x, dtype=np.float64), 0.0, 1.0)
    return weights / (weights.sum() if weights.sum() > 0 else 1.0)


def fit_weighted_soft_per_class(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    n_models = p.shape[1]
    if n_models == 1:
        return np.ones((5, 1), dtype=np.float64)

    def unpack(flat: np.ndarray) -> np.ndarray:
        return flat.reshape(5, n_models)

    def objective(flat: np.ndarray) -> float:
        weights = unpack(flat)
        mixed = np.einsum("km,nmk->nk", weights, p, optimize=True)
        mixed /= np.clip(mixed.sum(axis=1, keepdims=True), 1e-15, None)
        return float(-np.log(np.clip(mixed[np.arange(len(y)), y], 1e-15, 1.0)).mean())

    def gradient(flat: np.ndarray) -> np.ndarray:
        weights = unpack(flat)
        mixed = np.einsum("km,nmk->nk", weights, p, optimize=True)
        row_sums = np.clip(mixed.sum(axis=1), 1e-15, None)
        true_prob = np.clip(mixed[np.arange(len(y)), y], 1e-15, None)
        grad = p.transpose(0, 2, 1) / row_sums[:, None, None]
        grad[np.arange(len(y)), y, :] -= p[np.arange(len(y)), :, y] / true_prob[:, None]
        return grad.mean(axis=0).reshape(-1)

    constraint_jacobian = np.zeros((5, 5 * n_models), dtype=np.float64)
    for cls in range(5):
        constraint_jacobian[cls, cls * n_models:(cls + 1) * n_models] = 1.0
    initial = np.full((5, n_models), 1.0 / n_models, dtype=np.float64)
    result = minimize(
        objective,
        initial.reshape(-1),
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * (5 * n_models),
        constraints=[{
            "type": "eq",
            "fun": lambda flat: unpack(flat).sum(axis=1) - 1.0,
            "jac": lambda flat: constraint_jacobian,
        }],
        options={"maxiter": 300, "ftol": 1e-9, "disp": False},
    )
    weights = np.clip(unpack(result.x), 0.0, 1.0)
    totals = weights.sum(axis=1, keepdims=True)
    return np.divide(weights, totals, out=initial.copy(), where=totals > 1e-12)


def make_recipe(method: str, p_val: np.ndarray, y_val: np.ndarray) -> Any:
    if method in {"single_model", "hard_vote", "soft_mean", "soft_median"}:
        return None
    if method == "weighted_soft":
        return fit_weighted_soft(y_val, p_val)
    if method == "weighted_soft_per_class":
        return fit_weighted_soft_per_class(y_val, p_val)
    x = p_val.reshape(len(y_val), -1)
    if method == "logistic_c01":
        model = LogisticRegression(C=0.1, penalty="l2", solver="lbfgs", max_iter=2000, random_state=42)
    elif method == "mlp_tiny_h4_a1":
        model = MLPClassifier(hidden_layer_sizes=(4,), activation="relu", solver="lbfgs", alpha=1.0, max_iter=500, random_state=42)
    elif method == "decision_tree_d2":
        model = DecisionTreeClassifier(max_depth=2, min_samples_leaf=20, random_state=42)
    elif method == "random_forest_64_d3":
        model = RandomForestClassifier(n_estimators=64, max_depth=3, min_samples_leaf=10, max_features=1.0, n_jobs=1, random_state=42)
    else:
        raise ValueError(f"Unsupported fitted method without saved predictions: {method}")
    model.fit(x, y_val)
    return model


def apply_recipe(method: str, recipe: Any, probabilities: np.ndarray) -> np.ndarray:
    p = np.asarray(probabilities, dtype=np.float64)
    if method == "single_model":
        return p[:, 0, :]
    if method == "hard_vote":
        per_model = p.argmax(axis=2)
        votes = np.eye(5, dtype=np.float64)[per_model].sum(axis=1)
        scores = votes + 1e-12 * p.mean(axis=1)
        return scores / scores.sum(axis=1, keepdims=True)
    if method == "soft_mean":
        return p.mean(axis=1)
    if method == "soft_median":
        median = np.median(p, axis=1)
        return median / np.clip(median.sum(axis=1, keepdims=True), 1e-15, None)
    if method == "weighted_soft":
        return np.einsum("m,nmc->nc", recipe, p, optimize=True)
    if method == "weighted_soft_per_class":
        mixed = np.einsum("km,nmk->nk", recipe, p, optimize=True)
        return mixed / np.clip(mixed.sum(axis=1, keepdims=True), 1e-15, None)
    x = p.reshape(len(p), -1)
    raw = recipe.predict_proba(x)
    result = np.zeros((len(p), 5), dtype=np.float64)
    for column, label in enumerate(recipe.classes_):
        result[:, int(label)] = raw[:, column]
    return result / np.clip(result.sum(axis=1, keepdims=True), 1e-15, None)


def selection_tables(root: Path) -> list[dict[str, str]]:
    return [
        {"family": "01_fitted_ensemble", "label": "All candidates; all ensemble methods", "path": "top20_union.json"},
        {"family": "01_fitted_ensemble", "label": "Exclude both DenseBus Concat candidates", "path": "no_densebus_concat_candidates/top20_union.json"},
        {"family": "02_nonfitting_methods", "label": "With either DenseBus Concat candidate", "path": "nonfitting_method_ranking/with_densebus_concat_top20_union.json"},
        {"family": "02_nonfitting_methods", "label": "Without both DenseBus Concat candidates", "path": "nonfitting_method_ranking/without_densebus_concat_top20_union.json"},
        {"family": "03_exclude_weighted_soft_per_class", "label": "With either DenseBus Concat candidate", "path": "exclude_weighted_soft_per_class_ranking/with_densebus_concat_top20_union.json"},
        {"family": "03_exclude_weighted_soft_per_class", "label": "Without both DenseBus Concat candidates", "path": "exclude_weighted_soft_per_class_ranking/without_densebus_concat_top20_union.json"},
    ]


class Cache:
    def __init__(self, root: Path, candidate_keys: list[str]):
        self.root = root
        self.candidate_keys = candidate_keys
        self.arrays: dict[tuple[str, int, int], dict[str, np.ndarray]] = {}
        self.labels: dict[str, np.ndarray] = {}
        self.identities: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}

    def get(self, split: str, seed: int, index: int) -> dict[str, np.ndarray]:
        key = (split, seed, index)
        if key not in self.arrays:
            model_key = self.candidate_keys[index]
            path = self.root / "candidate_predictions" / split / f"{model_key}_seed{seed}.npz"
            manifest = path.with_suffix(".manifest.json")
            if not path.is_file() or not manifest.is_file():
                raise FileNotFoundError(f"Missing prediction cache or provenance manifest: {path}")
            provenance = json.loads(manifest.read_text(encoding="utf-8"))
            if provenance.get("candidate") != model_key or int(provenance.get("seed", -1)) != seed or provenance.get("split") != split:
                raise RuntimeError(f"Unexpected cache provenance in {manifest}")
            arrays = load_npz(path)
            identity_key = (split, seed)
            if identity_key in self.identities:
                ref_labels, ref_ids = self.identities[identity_key]
                if not np.array_equal(arrays["labels"], ref_labels) or not np.array_equal(arrays["sample_ids"], ref_ids):
                    raise RuntimeError(f"Sample order/labels differ for {model_key}, seed {seed}, split {split}")
            else:
                self.identities[identity_key] = (arrays["labels"].copy(), arrays["sample_ids"].copy())
            if split not in self.labels:
                self.labels[split] = arrays["labels"].astype(np.int64, copy=False)
            self.arrays[key] = arrays
        return self.arrays[key]


def resolve_saved_predictions(root: Path, config_id: str, seed: int) -> Path | None:
    candidates = (
        root / "selected_test" / config_id / f"seed{seed}" / "test_predictions.npz",
        root / "no_densebus_concat_candidates" / "selected_test" / config_id / f"seed{seed}" / "test_predictions.npz",
    )
    return next((path for path in candidates if path.is_file()), None)


def config_predictions(root: Path, cache: Cache, config: dict[str, Any], seed: int) -> tuple[np.ndarray, np.ndarray, bool]:
    config_id = str(config["config_id"])
    saved = resolve_saved_predictions(root, config_id, seed)
    if saved is not None:
        arrays = load_npz(saved)
        return arrays["labels"].astype(np.int64), arrays["predictions"].astype(np.int64), True

    members = [int(index) for index in parse_list(config["member_indices"])]
    test_members = [cache.get("test", seed, index) for index in members]
    val_members = [cache.get("validation", seed, index) for index in members]
    y_test = test_members[0]["labels"].astype(np.int64, copy=False)
    y_val = val_members[0]["labels"].astype(np.int64, copy=False)
    for arrays in test_members[1:]:
        if not np.array_equal(arrays["labels"], y_test) or not np.array_equal(arrays["sample_ids"], test_members[0]["sample_ids"]):
            raise RuntimeError(f"Test member order differs for config {config_id}, seed {seed}")
    for arrays in val_members[1:]:
        if not np.array_equal(arrays["labels"], y_val) or not np.array_equal(arrays["sample_ids"], val_members[0]["sample_ids"]):
            raise RuntimeError(f"Validation member order differs for config {config_id}, seed {seed}")
    p_test = np.stack([entry["probs"] for entry in test_members], axis=1).astype(np.float64)
    p_val = np.stack([entry["probs"] for entry in val_members], axis=1).astype(np.float64)
    recipe = make_recipe(str(config["method"]), p_val, y_val)
    prediction = apply_recipe(str(config["method"]), recipe, p_test).argmax(axis=1).astype(np.int64)
    return y_test, prediction, False


def make_figure(config: dict[str, Any], cm_by_seed: dict[int, np.ndarray], path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.8))
    axes_flat = list(axes.flat)
    cm_max = max(int(cm.max()) for cm in cm_by_seed.values())
    supports = next(iter(cm_by_seed.values())).sum(axis=1)
    for axis, seed in zip(axes_flat[:5], SEEDS):
        cm = cm_by_seed[seed]
        image = axis.imshow(cm, cmap="Blues", vmin=0, vmax=cm_max)
        axis.set_title(f"Seed {seed} · test counts")
        axis.set_xticks(range(5), KL_LABELS)
        axis.set_yticks(range(5), [f"{label} (n={int(supports[i])})" for i, label in enumerate(KL_LABELS)])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        threshold = cm_max * 0.55
        for row in range(5):
            for col in range(5):
                axis.text(col, row, str(int(cm[row, col])), ha="center", va="center", color="white" if cm[row, col] > threshold else "black", fontsize=8)
    axes_flat[4].set_ylabel("True")

    mean_rows = np.stack([
        cm.astype(np.float64) / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
        for cm in cm_by_seed.values()
    ]).mean(axis=0)
    axis = axes_flat[5]
    axis.imshow(mean_rows * 100.0, cmap="Blues", vmin=0, vmax=100)
    axis.set_title("Mean across seeds · row %")
    axis.set_xticks(range(5), KL_LABELS)
    axis.set_yticks(range(5), KL_LABELS)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    for row in range(5):
        for col in range(5):
            value = mean_rows[row, col] * 100.0
            axis.text(col, row, f"{value:.1f}%", ha="center", va="center", color="white" if value > 55 else "black", fontsize=8)
    fig.suptitle(f"{config['config_id']} · {config['method']}\n{config['members']}", fontsize=11, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("output/local_ensemble_full_12_candidate_reduced_cpu_20261111"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    out = (args.out or (root / "confusion_matrix_gallery_20261113")).resolve()
    out.mkdir(parents=True, exist_ok=True)

    run_manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    candidate_keys = list(run_manifest["candidate_models"])
    cache = Cache(root, candidate_keys)
    tables = selection_tables(root)
    appearances: dict[str, dict[str, Any]] = {}
    configs: dict[str, dict[str, Any]] = {}
    table_entries: list[dict[str, Any]] = []

    for table in tables:
        selection_path = root / table["path"]
        payload = json.loads(selection_path.read_text(encoding="utf-8"))
        config_by_id = {str(config["config_id"]): config for config in payload["configs"]}
        acc_ids = payload.get("accuracy_top10_ids", [])
        qwk_ids = payload.get("qwk_top10_ids", payload.get("kappa_top10_ids", []))
        selected = payload.get("deduplicated_config_ids", payload.get("selected_union_ids", []))
        if not selected:
            selected = list(dict.fromkeys([*acc_ids, *qwk_ids]))
        if set(selected) != set(config_by_id):
            raise RuntimeError(f"Selected ID list/config records mismatch: {selection_path}")
        table_key = f"{table['family']}::{table['label']}"
        config_rows = []
        for cid in selected:
            config = config_by_id[cid]
            configs[cid] = config
            appearances.setdefault(cid, {"tables": []})["tables"].append({
                "family": table["family"],
                "label": table["label"],
                "accuracy_rank": acc_ids.index(cid) + 1 if cid in acc_ids else None,
                "qwk_rank": qwk_ids.index(cid) + 1 if cid in qwk_ids else None,
                "selection_file": table["path"],
            })
            config_rows.append(cid)
        table_entries.append({**table, "table_key": table_key, "config_ids": config_rows})

    all_cm: dict[str, dict[int, np.ndarray]] = {}
    long_rows: list[dict[str, Any]] = []
    reused_predictions = 0
    fitted_on_validation = 0
    for cid, config in configs.items():
        cm_by_seed: dict[int, np.ndarray] = {}
        for seed in SEEDS:
            y_true, y_pred, reused = config_predictions(root, cache, config, seed)
            reused_predictions += int(reused)
            fitted_on_validation += int(not reused and config["method"] not in {"single_model", "hard_vote", "soft_mean", "soft_median"})
            cm = confusion_matrix(y_true, y_pred, labels=np.arange(5)).astype(np.int64)
            cm_by_seed[seed] = cm
        all_cm[cid] = cm_by_seed
        image_path = out / "by_config" / f"{cid}.png"
        make_figure(config, cm_by_seed, image_path)

        mean_counts = np.stack(list(cm_by_seed.values())).mean(axis=0)
        mean_row_percent = np.stack([
            cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None) * 100.0
            for cm in cm_by_seed.values()
        ]).mean(axis=0)
        for seed, cm in cm_by_seed.items():
            for true_kl in range(5):
                for pred_kl in range(5):
                    long_rows.append({
                        "config_id": cid,
                        "method": config["method"],
                        "seed": seed,
                        "true_kl": true_kl,
                        "predicted_kl": pred_kl,
                        "count": int(cm[true_kl, pred_kl]),
                        "mean_count_across_seeds": float(mean_counts[true_kl, pred_kl]),
                        "mean_row_percent_across_seeds": float(mean_row_percent[true_kl, pred_kl]),
                    })

    csv_path = out / "confusion_matrices_long.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(long_rows[0]))
        writer.writeheader()
        writer.writerows(long_rows)

    sections = []
    html_sections = []
    for family in ("01_fitted_ensemble", "02_nonfitting_methods", "03_exclude_weighted_soft_per_class"):
        family_tables = [entry for entry in table_entries if entry["family"] == family]
        family_title = {
            "01_fitted_ensemble": "Experiment 1 · Fitted ensemble methods",
            "02_nonfitting_methods": "Experiment 2 · Methods without fitting",
            "03_exclude_weighted_soft_per_class": "Experiment 3 · Excluding weighted soft per class",
        }[family]
        sections.append(f"## {family_title}\n")
        html_sections.append(f"<h2>{family_title}</h2>")
        for table in family_tables:
            sections.append(f"### {table['label']}\n\n")
            html_sections.append(f"<h3>{table['label']}</h3><div class='grid'>")
            for cid in table["config_ids"]:
                config = configs[cid]
                ranks = next(item for item in appearances[cid]["tables"] if item["family"] == family and item["label"] == table["label"])
                acc = f"Acc #{ranks['accuracy_rank']}" if ranks["accuracy_rank"] else ""
                qwk = f"QWK #{ranks['qwk_rank']}" if ranks["qwk_rank"] else ""
                rank_text = " · ".join(x for x in (acc, qwk) if x)
                rel_image = f"by_config/{cid}.png"
                sections.append(f"- [{cid} · {config['method']} · {rank_text}]({rel_image}) — `{config['members']}`\n")
                html_sections.append(
                    f"<figure><a href='{rel_image}'><img loading='lazy' src='{rel_image}' alt='Confusion matrices for {cid}'></a>"
                    f"<figcaption><b>{cid}</b> · {config['method']} · {rank_text}<br><small>{config['members']}</small></figcaption></figure>"
                )
            html_sections.append("</div>")

    sections.insert(0,
        "# Test confusion matrices for the three ensemble experiment families\n\n"
        "Each figure shows the five seed-specific test confusion matrices (raw counts) and the mean row-normalized matrix across seeds. "
        "The first family also includes the corrected restricted ranking that excludes both `3dino_densebus_concat` and `3dino_densebus_concat_davpt`. "
        "Configurations repeated across tables share one image. Test metrics were not used to select configurations.\n\n"
        f"Unique configurations: **{len(configs)}**. Seeds: **42–46**. Test cases per seed: **{int(next(iter(all_cm.values()))[42].sum())}**.\n\n"
        "Candidate inference: **0 new model runs**; cached probabilities and saved ensemble predictions were reused. "
        f"Validation recipe fits performed only for configurations without saved test predictions: **{fitted_on_validation} seed-config fits**.\n\n"
        "Numeric matrices: [`confusion_matrices_long.csv`](confusion_matrices_long.csv) · "
        "Metric check: [`metrics_reproduction_audit.json`](metrics_reproduction_audit.json) · "
        "Gallery: [`gallery.html`](gallery.html)\n\n"
    )
    (out / "INDEX.md").write_text("".join(sections), encoding="utf-8")
    html = "<!doctype html><html><head><meta charset='utf-8'><title>Ensemble confusion matrices</title>" \
        "<style>body{font:15px system-ui;margin:24px;background:#f7f8fa;color:#182230}" \
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(440px,1fr));gap:16px;margin-bottom:28px}" \
        "figure{margin:0;padding:10px;background:white;border:1px solid #d8dee8;border-radius:8px}" \
        "img{width:100%;height:auto}figcaption{line-height:1.45;overflow-wrap:anywhere}" \
        "small{color:#596579}</style></head><body><h1>Test confusion matrices</h1>" \
        "<p>Each card contains seed 42–46 count matrices and their mean row-normalized matrix.</p>" \
        + "\n".join(html_sections) + "</body></html>"
    (out / "gallery.html").write_text(html, encoding="utf-8")

    manifest = {
        "status": "complete",
        "created_from": str(root),
        "output_dir": str(out),
        "experiment_families": 3,
        "selection_tables": [{"family": entry["family"], "label": entry["label"], "selection_file": entry["path"], "n_selected": len(entry["config_ids"])} for entry in table_entries],
        "unique_configurations": len(configs),
        "seeds": list(SEEDS),
        "test_cases_per_seed": int(next(iter(all_cm.values()))[42].sum()),
        "new_candidate_checkpoint_inferences": 0,
        "saved_ensemble_prediction_seed_pairs_reused": reused_predictions,
        "ensemble_recipe_fits_on_validation_for_missing_saved_predictions": fitted_on_validation,
        "matrix_convention": "rows=true KL, columns=predicted KL; first five panels are raw test counts by seed; last panel is the mean row-normalized percentage across seeds",
        "configurations": [
            {"config_id": cid, "method": configs[cid]["method"], "members": configs[cid]["members"], "tables": appearances[cid]["tables"], "image": f"by_config/{cid}.png"}
            for cid in sorted(configs)
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "output_dir": str(out), "unique_configurations": len(configs), "new_model_inferences": 0, "saved_predictions_reused": reused_predictions, "validation_recipe_fits": fitted_on_validation}, ensure_ascii=False))


if __name__ == "__main__":
    main()

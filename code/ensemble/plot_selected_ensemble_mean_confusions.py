"""Plot mean test confusion matrices for the top EViKO-containing ensembles.

The script reuses saved per-candidate test probabilities. It performs no model
inference and computes the element-wise arithmetic mean of the five count
matrices for seeds 42--46. Cell color shows row-normalized percentages; text
shows mean count and percentage, with no uncertainty bars.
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


SEEDS = (42, 43, 44, 45, 46)
KL_LABELS = tuple(f"KL{i}" for i in range(5))
TARGETS = {
    "hybrid_with_ours": {
        "config_id": "adb4472b9a57b1bb",
        "method": "soft_mean",
        "members": [
            "densenet_moco_full",
            "resnet18_moco_full",
            "3dino_adaptformer",
            "3dino_densebus_weighted_sum_davpt",
        ],
        "title": "Hybrid w/ EViKO · soft voting (mean)",
        "filename": "hybrid_with_eviko_soft_mean",
    },
    "peft_with_ours": {
        "config_id": "212bcf613dbcba7a",
        "method": "hard_vote",
        "members": [
            "3dino_adaptformer",
            "3dino_convpass",
            "3dino_densebus_weighted_sum_davpt",
        ],
        "title": "PEFT w/ EViKO · hard voting",
        "filename": "peft_with_eviko_hard_vote",
    },
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return np.bincount(y_true * 5 + y_pred, minlength=25).reshape(5, 5)


def quadratic_kappa(matrix: np.ndarray) -> float:
    n = float(matrix.sum())
    if n == 0:
        raise ValueError("Cannot calculate QWK for an empty confusion matrix")
    row_marginals = matrix.sum(axis=1).astype(np.float64)
    col_marginals = matrix.sum(axis=0).astype(np.float64)
    expected = np.outer(row_marginals, col_marginals) / n
    indices = np.arange(5, dtype=np.float64)
    weights = (indices[:, None] - indices[None, :]) ** 2 / 16.0
    denominator = float(np.sum(weights * expected))
    return 1.0 - float(np.sum(weights * matrix) / denominator)


def ensemble_predictions(method: str, member_probs: np.ndarray) -> np.ndarray:
    if method == "soft_mean":
        scores = member_probs.mean(axis=1)
    elif method == "hard_vote":
        per_member = member_probs.argmax(axis=2)
        votes = np.eye(5, dtype=np.float64)[per_member].sum(axis=1)
        # Match the project's tie-breaking rule for hard voting.
        scores = votes + 1e-12 * member_probs.mean(axis=1)
    else:
        raise ValueError(f"Unexpected method for requested table winners: {method}")
    return scores.argmax(axis=1).astype(np.int64)


def load_selected_configs(report_dir: Path) -> dict[str, dict[str, Any]]:
    rows = read_csv(report_dir / "displayed_test_top5_by_group.csv")
    selected: dict[str, dict[str, Any]] = {}
    for group, target in TARGETS.items():
        matches = [
            row for row in rows
            if row["group_key"] == group and row["config_id"] == target["config_id"]
        ]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one displayed row for {group}/{target['config_id']}, found {len(matches)}")
        row = matches[0]
        actual_members = list(ast.literal_eval(row["members"]))
        if row["method"] != target["method"] or actual_members != target["members"]:
            raise RuntimeError(f"Configuration metadata changed for {target['config_id']}: {row}")
        selected[group] = {**row, **target, "members": actual_members}
    return selected


def build_matrices(root: Path, selected: dict[str, dict[str, Any]]) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    metrics_rows = read_csv(root / "group_top80_single_report_20261113" / "test_metrics_by_config_seed.csv")
    metric_by_config_seed = {
        (row["config_id"], int(row["candidate_seed"])): row
        for row in metrics_rows
    }
    matrices: dict[str, np.ndarray] = {}
    summary: dict[str, dict[str, float]] = {}

    for group, config in selected.items():
        seed_matrices: list[np.ndarray] = []
        seed_metrics: list[dict[str, float]] = []
        reference_ids: np.ndarray | None = None
        reference_labels: np.ndarray | None = None
        members_by_seed: dict[int, list[dict[str, np.ndarray]]] = {}

        for seed in SEEDS:
            arrays_by_member: list[dict[str, np.ndarray]] = []
            for member in config["members"]:
                prediction_path = root / "candidate_predictions" / "test" / f"{member}_seed{seed}.npz"
                manifest_path = prediction_path.with_suffix(".manifest.json")
                if not prediction_path.is_file() or not manifest_path.is_file():
                    raise FileNotFoundError(f"Missing cached predictions or manifest: {prediction_path}")
                provenance = json.loads(manifest_path.read_text(encoding="utf-8"))
                if provenance.get("candidate") != member or int(provenance.get("seed", -1)) != seed or provenance.get("split") != "test":
                    raise RuntimeError(f"Prediction provenance mismatch in {manifest_path}")
                arrays_by_member.append(load_npz(prediction_path))

            labels = arrays_by_member[0]["labels"].astype(np.int64, copy=False)
            sample_ids = arrays_by_member[0]["sample_ids"]
            if reference_labels is None:
                reference_labels = labels.copy()
                reference_ids = sample_ids.copy()
            elif not np.array_equal(labels, reference_labels) or not np.array_equal(sample_ids, reference_ids):
                raise RuntimeError(f"Test split identity/order changed for {group}, seed {seed}")

            for member, arrays in zip(config["members"], arrays_by_member):
                if not np.array_equal(arrays["labels"], labels) or not np.array_equal(arrays["sample_ids"], sample_ids):
                    raise RuntimeError(f"Candidate test ordering differs: {member}, seed {seed}")

            member_probs = np.stack([arrays["probs"] for arrays in arrays_by_member], axis=1).astype(np.float64)
            predictions = ensemble_predictions(config["method"], member_probs)
            matrix = confusion_matrix(labels, predictions)
            seed_matrices.append(matrix)

            observed = metric_by_config_seed.get((config["config_id"], seed))
            if observed is None:
                raise KeyError(f"Missing test metrics for {config['config_id']} seed {seed}")
            acc = float(np.mean(labels == predictions))
            qwk = quadratic_kappa(matrix)
            if not np.isclose(acc, float(observed["accuracy"]), atol=1e-12):
                raise RuntimeError(f"Accuracy audit mismatch for {config['config_id']} seed {seed}: {acc} != {observed['accuracy']}")
            if not np.isclose(qwk, float(observed["kappa"]), atol=1e-10):
                raise RuntimeError(f"QWK audit mismatch for {config['config_id']} seed {seed}: {qwk} != {observed['kappa']}")
            seed_metrics.append({"accuracy": acc, "qwk": qwk, "auc_macro": float(observed["auc_macro"])})

        matrix_stack = np.stack(seed_matrices)
        supports = matrix_stack.sum(axis=2)
        if not np.all(supports == supports[0]):
            raise RuntimeError(f"Per-class test support differs across seeds for {group}")
        if int(matrix_stack[0].sum()) != 1636:
            raise RuntimeError(f"Unexpected test-set size for {group}: {matrix_stack[0].sum()}")
        matrices[group] = matrix_stack.mean(axis=0, dtype=np.float64)
        summary[group] = {
            "accuracy_mean": float(np.mean([m["accuracy"] for m in seed_metrics])),
            "qwk_mean": float(np.mean([m["qwk"] for m in seed_metrics])),
            "auc_macro_mean": float(np.mean([m["auc_macro"] for m in seed_metrics])),
        }

        for field, metric_key in (("test_accuracy_mean", "accuracy_mean"), ("test_kappa_mean", "qwk_mean"), ("test_auc_macro_mean", "auc_macro_mean")):
            if not np.isclose(summary[group][metric_key], float(config[field]), atol=1e-12):
                raise RuntimeError(f"Five-seed summary audit mismatch for {config['config_id']} field {field}")

    return matrices, summary


def plot_matrix(ax: Any, matrix: np.ndarray, title: str, summary: dict[str, float]) -> Any:
    supports = matrix.sum(axis=1)
    rates = matrix / supports[:, None] * 100.0
    image = ax.imshow(rates, cmap="Blues", vmin=0, vmax=100, aspect="equal")
    ax.set_title(
        f"{title}\nAccuracy {summary['accuracy_mean'] * 100:.2f}% · QWK {summary['qwk_mean'] * 100:.2f}%",
        fontsize=11,
    )
    ax.set_xticks(range(5), KL_LABELS)
    ax.set_yticks(range(5), [f"{label}\n(n={int(supports[i])})" for i, label in enumerate(KL_LABELS)])
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    for row in range(5):
        for col in range(5):
            rate = rates[row, col]
            color = "white" if rate >= 52 else "#172033"
            ax.text(col, row, f"{matrix[row, col]:.1f}\n{rate:.1f}%", ha="center", va="center", color=color, fontsize=9)
    return image


def save_outputs(out_dir: Path, selected: dict[str, dict[str, Any]], matrices: dict[str, np.ndarray], summary: dict[str, dict[str, float]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for group, config in selected.items():
        matrix = matrices[group]
        row_supports = matrix.sum(axis=1)
        row_rates = matrix / row_supports[:, None] * 100.0
        for true_kl in range(5):
            for predicted_kl in range(5):
                rows.append({
                    "group": group,
                    "config_id": config["config_id"],
                    "method": config["method"],
                    "members": "+".join(config["members"]),
                    "true_kl": true_kl,
                    "predicted_kl": predicted_kl,
                    "mean_count_over_seeds_42_46": f"{matrix[true_kl, predicted_kl]:.6f}",
                    "mean_percent_within_true_kl": f"{row_rates[true_kl, predicted_kl]:.6f}",
                })
    csv_path = out_dir / "mean_confusion_matrices_seed42_46.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "seeds": list(SEEDS),
        "test_samples_per_seed": 1636,
        "aggregation": "element-wise arithmetic mean of five raw-count confusion matrices; no SD/error bars",
        "plot_color": "row-normalized mean percentages; cell annotation is mean count and percent for each true KL row",
        "new_model_inference": 0,
        "sources": "saved test probability caches in candidate_predictions/test and test metrics in test_metrics_by_config_seed.csv",
        "groups": [
            {"group": group, "config_id": config["config_id"], "method": config["method"], "members": config["members"], **summary[group]}
            for group, config in selected.items()
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 6.8), constrained_layout=True)
    images = []
    for ax, group in zip(axes, TARGETS):
        config = selected[group]
        images.append(plot_matrix(ax, matrices[group], config["title"], summary[group]))
    fig.suptitle("Ma trận nhầm lẫn trung bình trên 5 seed · test n=1.636\nÔ: số ca trung bình / tỷ lệ trong lớp thật", fontsize=13)
    fig.colorbar(images[-1], ax=axes, fraction=0.035, pad=0.025, label="Tỷ lệ trong lớp thật (%)")
    combined = out_dir / "comparison_mean_confusion_hybrid_peft_seed42_46.png"
    fig.savefig(combined, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    for group, config in selected.items():
        fig, ax = plt.subplots(figsize=(7.5, 6.8), constrained_layout=True)
        image = plot_matrix(ax, matrices[group], config["title"], summary[group])
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Tỷ lệ trong lớp thật (%)")
        fig.suptitle("Ma trận nhầm lẫn trung bình trên 5 seed · test n=1.636", fontsize=12)
        fig.savefig(out_dir / f"{config['filename']}_mean_confusion_seed42_46.png", dpi=260, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("output/local_ensemble_full_12_candidate_reduced_cpu_20261111"))
    parser.add_argument("--report-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    report_dir = (args.report_dir or (root / "group_top80_single_report_20261113")).resolve()
    out_dir = (args.out or (report_dir / "confusion_matrix_gallery" / "mean_seed42_46")).resolve()

    selected = load_selected_configs(report_dir)
    matrices, summary = build_matrices(root, selected)
    save_outputs(out_dir, selected, matrices, summary)
    print(json.dumps({
        "status": "complete",
        "output_dir": str(out_dir),
        "configurations": {
            group: {"config_id": selected[group]["config_id"], **summary[group]}
            for group in selected
        },
        "new_model_inference": 0,
    }, indent=2))


if __name__ == "__main__":
    main()

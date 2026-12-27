"""Create Figure 2.1 Grad-CAM overlays and the five-seed DenseNet mean CM.

The Grad-CAM visualization uses the validation cases from DACN Figure 2.1 and
the seed-42 validation-selected checkpoint. The mean test confusion matrix is
aggregated from saved test_evaluation/test_metrics.json files for seeds 42--46;
test inference is not rerun.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
sys.path.insert(0, str(CODE / "baselines"))
sys.path.insert(0, str(CODE))

from common.config import Config  # noqa: E402
from densenet_MoCo.src.backbones import DenseNetFeatureEncoder  # noqa: E402
from ijepa.data import build_transforms  # noqa: E402
from confusion_matrix_plot import add_percent_colorbar, plot_mean_confusion  # noqa: E402


RUNS_ROOT = Path(r"I:\EViKO_TEMP\checkpoints_usable\checkpoints")
RUN_FOLDER = "1. DenseNet121 MoCo full fine-tuning"
CSV_PATH = ROOT / "data" / "unified_xray_mri_label.csv"
DATA_ROOT = Path(r"I:\EViKO_TEMP\data\SAG_3D_DESS_v2_full\MRI_Numpy")
OUTPUT_DIR = ROOT / "output" / "interpretability" / "densenet_moco_figure21"
RESULTS_DIR = ROOT / "output" / "paper_figures"
EXPECTED_CSV_SHA256 = "b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a"
EXPECTED_VOLUME_SHAPE = (120, 160, 160)
SEEDS = (42, 43, 44, 45, 46)
FIGURE21_CASES = (
    "9488360_10056612_RIGHT.npz",
    "9487409_10421625_LEFT.npz",
    "9534106_10093916_RIGHT.npz",
    "9466320_10425312_RIGHT.npz",
    "9549818_10408313_RIGHT.npz",
)


class DenseNetFullFineTuneForInference(torch.nn.Module):
    """DenseNet121 MoCo transfer model with checkpoint-compatible module names."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = DenseNetFeatureEncoder(num_classes=5)
        self.classifier = torch.nn.Linear(self.encoder.feature_dim, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder.forward_features(x))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_cases(csv_path: Path, data_root: Path, transform, device: torch.device):
    rows = {}
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            rows[row["mri_path"]] = row
    cases = []
    for grade, sample_id in enumerate(FIGURE21_CASES):
        row = rows.get(sample_id)
        if row is None or int(row["kl_grade"]) != grade:
            raise ValueError(f"Expected Figure 2.1 KL{grade} case, got {sample_id}")
        with np.load(data_root / sample_id) as archive:
            volume = archive["data"]
        if tuple(volume.shape) != EXPECTED_VOLUME_SHAPE:
            raise ValueError(f"Unexpected volume shape {volume.shape} for {sample_id}")
        transformed = transform(np.expand_dims(volume, axis=0))
        if not isinstance(transformed, torch.Tensor):
            transformed = torch.as_tensor(transformed, dtype=torch.float32)
        inputs = transformed.unsqueeze(0).to(device=device, dtype=torch.float32)
        cases.append({"grade": grade, "sample_id": sample_id, "volume": volume, "inputs": inputs})
    return cases


def load_seed42_model(run_dir: Path, device: torch.device):
    meta_path = run_dir / "meta.json"
    checkpoint_path = run_dir / "best.pt"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("model_name") != "densenet_moco_full":
        raise ValueError(f"Unexpected model in {meta_path}: {meta.get('model_name')}")
    config = meta.get("config", {})
    if int(config.get("seed", -1)) != 42:
        raise ValueError(f"Checkpoint is not seed 42: {meta_path}")
    if config.get("data_pipeline") != "ijepa_r1" or config.get("mode") != "ordinal":
        raise ValueError(f"Checkpoint does not match the expected R1 five-class protocol: {meta_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if bool(checkpoint.get("partial_model_state", False)):
        raise RuntimeError("Expected a full fine-tuning checkpoint, got a partial model state")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict) or not state:
        raise RuntimeError(f"{checkpoint_path} does not contain model_state_dict")
    model = DenseNetFullFineTuneForInference()
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, checkpoint, meta, checkpoint_path


def denseblock4_activation(model: DenseNetFullFineTuneForInference, inputs: torch.Tensor):
    """Run the feature prefix without autograd and return DenseBlock4 output."""
    feature_modules = model.encoder.backbone.features
    x = inputs
    with torch.no_grad():
        for name, module in feature_modules.named_children():
            if name == "norm5":
                break
            x = module(x)
    if x.ndim != 5:
        raise ValueError(f"Expected a 3D DenseBlock4 activation, got {tuple(x.shape)}")
    return x.detach().requires_grad_(True)


def gradcam_for_case(model: DenseNetFullFineTuneForInference, inputs: torch.Tensor):
    """Compute 3D Grad-CAM for the predicted class at DenseNet DenseBlock4."""
    activation = denseblock4_activation(model, inputs)
    normalized = model.encoder.backbone.features.norm5(activation)
    normalized = F.relu(normalized, inplace=False)
    pooled = F.adaptive_avg_pool3d(normalized, (1, 1, 1)).flatten(1)
    logits = model.classifier(pooled)
    target_class = int(logits[0].argmax().item())
    gradient, = torch.autograd.grad(logits[0, target_class], activation)
    weights = gradient.mean(dim=(2, 3, 4), keepdim=True)
    cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=EXPECTED_VOLUME_SHAPE, mode="trilinear", align_corners=False)
    cam = cam[0, 0].detach().float().cpu().numpy()
    if not np.isfinite(cam).all() or float(cam.max()) <= 0:
        raise RuntimeError("Grad-CAM is empty or non-finite")
    probs = logits.detach().float().softmax(dim=-1)[0].cpu().numpy()
    return cam.astype(np.float32), probs, target_class


def display_slice(volume: np.ndarray, gamma: float = 1.35) -> np.ndarray:
    image = volume[volume.shape[0] // 2].astype(np.float32)
    low, high = np.percentile(image, (2, 99))
    image = np.clip((image - low) / max(float(high - low), 1e-12), 0, 1)
    return np.power(image, gamma)


def render_gradcam_figure(cases: list[dict], maps: list[np.ndarray], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    images = [display_slice(case["volume"]) for case in cases]
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.0), constrained_layout=False)
    fig.subplots_adjust(left=0.018, right=0.925, top=0.92, bottom=0.035,
                        wspace=0.025, hspace=0.10)
    cmap = plt.get_cmap("turbo")
    depth_index = EXPECTED_VOLUME_SHAPE[0] // 2
    for grade, (image, cam) in enumerate(zip(images, maps)):
        axes[0, grade].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[0, grade].set_title(f"KL{grade}", fontsize=11, fontweight="bold")
        center_map = cam[depth_index]
        scale = float(np.percentile(center_map, 99.5))
        relative = np.clip(center_map / max(scale, 1e-12), 0.0, 1.0)
        alpha = 0.48 * np.power(relative, 0.8)
        heat_rgb = cmap(relative)[..., :3]
        gray_rgb = np.repeat(image[..., None], 3, axis=-1)
        overlay = gray_rgb * (1.0 - alpha[..., None]) + heat_rgb * alpha[..., None]
        axes[1, grade].imshow(np.clip(overlay, 0.0, 1.0), interpolation="nearest")
        for row in range(2):
            axes[row, grade].axis("off")
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_gradcam(cases: list[dict], run_dir: Path, device: torch.device,
                output_dir: Path, results_dir: Path) -> dict:
    model, checkpoint, meta, checkpoint_path = load_seed42_model(run_dir, device)
    maps, rows = [], []
    for case in cases:
        with torch.enable_grad():
            cam, probs, predicted_class = gradcam_for_case(model, case["inputs"])
        maps.append(cam)
        rows.append({
            "sample_id": case["sample_id"],
            "true_kl": case["grade"],
            "gradcam_target_kl": predicted_class,
            **{f"prob_kl{i}": float(probs[i]) for i in range(5)},
        })
        print(
            f"DenseNet121 {case['sample_id']}: true KL{case['grade']}, "
            f"Grad-CAM target/prediction KL{predicted_class}", flush=True,
        )

    model_output = output_dir / "gradcam_seed42"
    model_output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        model_output / "denseblock4_gradcam_seed42.npz",
        **{f"kl{i}": cam[EXPECTED_VOLUME_SHAPE[0] // 2] for i, cam in enumerate(maps)},
    )
    with (model_output / "figure21_predictions.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    figure_path = results_dir / "densenet121_moco_figure21_gradcam.png"
    render_gradcam_figure(cases, maps, figure_path)
    info = {
        "model": "DenseNet121 MoCo full fine-tuning",
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "validation_selection": "best.pt from seed 42; selected by the run's validation rule",
        "cases": list(FIGURE21_CASES),
        "split_for_figure_cases": "same validation cases as DACN Figure 2.1",
        "method": "3D Grad-CAM for each case's predicted class at encoder.backbone.features.denseblock4",
        "displayed_slice": "central depth slice (index 60)",
        "figure": str(figure_path.resolve()),
        "predictions_csv": str((model_output / "figure21_predictions.csv").resolve()),
    }
    (model_output / "run_metadata.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    del model, checkpoint, meta
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return info


def make_mean_confusion(run_root: Path, output_dir: Path, results_dir: Path) -> dict:
    matrices, metric_rows = [], []
    for seed in SEEDS:
        metrics_path = run_root / f"seed{seed}" / "test_evaluation" / "test_metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        matrix = np.asarray(metrics["confusion_matrix"], dtype=np.float64)
        if matrix.shape != (5, 5):
            raise ValueError(f"Expected 5x5 confusion matrix in {metrics_path}")
        matrices.append(matrix)
        metric_rows.append({
            "seed": seed,
            "accuracy": float(metrics["accuracy"]),
            "qwk": float(metrics["kappa"]),
            "test_metrics": str(metrics_path.resolve()),
        })
    stacked = np.stack(matrices)
    supports = stacked.sum(axis=2)
    if not np.all(supports == supports[0]):
        raise ValueError("Test class supports differ across DenseNet seeds")
    mean_matrix = stacked.mean(axis=0)

    model_output = output_dir / "confusion_seed42_46"
    model_output.mkdir(parents=True, exist_ok=True)
    matrix_csv = model_output / "test_confusion_mean_seed42_46.csv"
    with matrix_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_label/predicted_label", *(f"KL{i}" for i in range(5))])
        for index, row in enumerate(mean_matrix):
            writer.writerow([f"KL{index}", *(f"{value:.2f}" for value in row)])

    figure_path = results_dir / "densenet121_moco_confusion_mean_seed42_46.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.6, 6.6), constrained_layout=True)
    image = plot_mean_confusion(
        ax, mean_matrix, title="DenseNet121 MoCo", title_fontsize=15, cell_fontsize=12
    )
    add_percent_colorbar(fig, image, ax=ax)
    fig.savefig(figure_path, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    summary = {
        "model": "DenseNet121 MoCo full fine-tuning",
        "seeds": list(SEEDS),
        "matrix_definition": "element-wise mean of the five saved test confusion matrices; color is row-normalized percentage",
        "mean_accuracy": float(np.mean([row["accuracy"] for row in metric_rows])),
        "std_accuracy_sample": float(np.std([row["accuracy"] for row in metric_rows], ddof=1)),
        "mean_qwk": float(np.mean([row["qwk"] for row in metric_rows])),
        "std_qwk_sample": float(np.std([row["qwk"] for row in metric_rows], ddof=1)),
        "mean_confusion_matrix": mean_matrix.tolist(),
        "class_support": supports[0].astype(int).tolist(),
        "seed_metrics": metric_rows,
        "matrix_csv": str(matrix_csv.resolve()),
        "figure": str(figure_path.resolve()),
        "test_inference_rerun": False,
    }
    (model_output / "test_confusion_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"DenseNet121 test mean: Acc={summary['mean_accuracy']:.4f} "
        f"+/-{summary['std_accuracy_sample']:.4f}, "
        f"QWK={summary['mean_qwk']:.4f} +/-{summary['std_qwk_sample']:.4f}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--skip-gradcam", action="store_true", help="only aggregate saved test metrics")
    parser.add_argument("--skip-confusion", action="store_true", help="only compute seed-42 Grad-CAM")
    args = parser.parse_args()

    for required in (args.csv, args.data_root):
        if not required.exists():
            raise FileNotFoundError(required)
    csv_hash = sha256(args.csv)
    if csv_hash != EXPECTED_CSV_SHA256:
        raise RuntimeError(f"CSV hash differs from the audited dataset: {csv_hash}")

    run_root = args.runs_root / RUN_FOLDER
    run_dir = run_root / "seed42"
    if not (run_dir / "meta.json").is_file() or not (run_dir / "best.pt").is_file():
        raise FileNotFoundError(f"Missing seed-42 DenseNet checkpoint files under {run_dir}")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    confusion = None
    if not args.skip_confusion:
        confusion = make_mean_confusion(run_root, args.output_dir, args.results_dir)
    gradcam_info = None
    if not args.skip_gradcam:
        _, eval_transform = build_transforms()
        cases = load_cases(args.csv, args.data_root, eval_transform, device)
        gradcam_info = run_gradcam(cases, run_dir, device, args.output_dir, args.results_dir)

    manifest = {
        "csv_sha256": csv_hash,
        "attention_or_explanation_seed": 42,
        "confusion_seeds": list(SEEDS),
        "cases": list(FIGURE21_CASES),
        "device": str(device),
        "gradcam": gradcam_info,
        "confusion": confusion,
        "test_inference_rerun": False,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Artifacts: {args.output_dir}")


if __name__ == "__main__":
    main()

"""Create correct-prediction validation examples and SHAP overlays for EViKO.

The script selects one correctly classified validation volume per KL grade,
then writes (1) a row of five darkened center slices and (2) the same slices
above their class-logit SHAP overlays. It is intended to run in the project's
training environment on the server; it does not alter checkpoints or data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
sys.path.insert(0, str(CODE / "baselines"))
sys.path.insert(0, str(CODE))

from common.config import Config  # noqa: E402
from densetransformer_3dino.src.model import build_model  # noqa: E402
from ijepa.data import build_transforms  # noqa: E402


DEFAULT_RUN = ROOT / "checkpoints" / "13. 3DINO + DenseBus Weighted Sum + DA-VPT" / "seed42"
DEFAULT_CSV = ROOT / "data" / "unified_xray_mri_label.csv"
DEFAULT_DATA_ROOT = ROOT / "data" / "SAG_3D_DESS_v2_full" / "MRI_Numpy"
DEFAULT_PRETRAINED = ROOT / "pretrained" / "3dino_vit_weights.pth"
DEFAULT_OUTPUT = ROOT / "output" / "interpretability" / "eviko_correct_val_shap"
DEFAULT_ORIGINAL_FIGURE = ROOT / "latex_dacn" / "graphics" / "results" / "eviko_correct_validation_originals.png"
DEFAULT_SHAP_FIGURE = ROOT / "latex_dacn" / "graphics" / "results" / "eviko_correct_validation_shap.png"
EXPECTED_CSV_SHA256 = "b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a"
EXPECTED_PRETRAINED_SHA256 = "b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695c"
SELECTION_SEED = 20261207
EXPECTED_VOLUME_SHAPE = (120, 160, 160)
PATCH_SHAPE = (12, 16, 16)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def make_config(meta: dict, csv_path: Path, data_root: Path, pretrained: Path,
                output_dir: Path) -> Config:
    run_cfg = meta["config"]
    return Config(
        csv_path=str(csv_path),
        data_root=str(data_root),
        data_pipeline="ijepa_r1",
        pretrained_path=str(pretrained),
        out_dir=str(output_dir),
        mode="ordinal",
        seed=int(run_cfg.get("seed", 42)),
        model_kwargs=meta["model_kwargs"],
    )


def load_volume(data_root: Path, row: dict[str, str]) -> np.ndarray:
    volume_path = data_root / row["mri_path"]
    with np.load(volume_path) as archive:
        volume = archive["data"]
    if tuple(volume.shape) != EXPECTED_VOLUME_SHAPE:
        raise ValueError(
            f"Expected R1 volume {EXPECTED_VOLUME_SHAPE}, got {volume.shape} at {volume_path}"
        )
    return volume


def to_model_tensor(volume: np.ndarray, transform, device: torch.device) -> torch.Tensor:
    transformed = transform(np.expand_dims(volume, axis=0))
    if not isinstance(transformed, torch.Tensor):
        transformed = torch.as_tensor(transformed, dtype=torch.float32)
    return transformed.unsqueeze(0).to(device=device, dtype=torch.float32)


def infer(model: nn.Module, inputs: torch.Tensor, device: torch.device,
          use_amp: bool) -> torch.Tensor:
    with torch.inference_mode():
        if device.type == "cuda" and use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return model(inputs)
        return model(inputs)


def choose_correct_cases(model: nn.Module, rows: list[dict[str, str]],
                         data_root: Path, transform, device: torch.device,
                         use_amp: bool, batch_size: int) -> list[dict]:
    validation = [
        row for row in rows
        if row.get("subset", "").strip().lower() in {"val", "validation"}
    ]
    chosen: list[dict] = []
    for grade in range(5):
        candidates = [row for row in validation if int(row["kl_grade"]) == grade]
        candidates.sort(key=lambda row: row["mri_path"])
        random.Random(SELECTION_SEED + grade).shuffle(candidates)
        found = None
        for start in range(0, len(candidates), batch_size):
            batch_rows = candidates[start:start + batch_size]
            volumes = [load_volume(data_root, row) for row in batch_rows]
            inputs = torch.cat([to_model_tensor(v, transform, device) for v in volumes], dim=0)
            logits = infer(model, inputs, device, use_amp).float()
            probs = logits.softmax(dim=-1)
            predictions = probs.argmax(dim=-1).cpu().tolist()
            for i, (row, volume, prediction) in enumerate(zip(batch_rows, volumes, predictions)):
                if int(prediction) == grade:
                    found = {
                        "row": row,
                        "volume": volume,
                        "model_input": inputs[i:i + 1].detach(),
                        "logits": logits[i].detach(),
                        "probabilities": probs[i].detach().cpu().numpy(),
                        "true_grade": grade,
                        "prediction": int(prediction),
                    }
                    break
            if found is not None:
                break
        if found is None:
            raise RuntimeError(
                f"No correctly classified validation volume found for KL{grade}; "
                "the script will not substitute a misclassified case."
            )
        chosen.append(found)
        print(
            f"Selected {found['row']['mri_path']}: true=KL{grade}, "
            f"predicted=KL{found['prediction']}"
        )
    return chosen


def load_selected_cases(model: nn.Module, rows: list[dict[str, str]], sample_ids: list[str],
                        data_root: Path, transform, device: torch.device,
                        use_amp: bool) -> list[dict]:
    """Reload a previously selected KL0..KL4 list and verify it still predicts correctly."""
    if len(sample_ids) != 5:
        raise ValueError("--sample-ids must list exactly five MRI paths in KL0, KL1, KL2, KL3, KL4 order")
    validation = {
        row["mri_path"]: row for row in rows
        if row.get("subset", "").strip().lower() in {"val", "validation"}
    }
    cases = []
    for grade, sample_id in enumerate(sample_ids):
        row = validation.get(sample_id)
        if row is None:
            raise ValueError(f"Sample {sample_id!r} is not in the validation split")
        true_grade = int(row["kl_grade"])
        if true_grade != grade:
            raise ValueError(f"Sample {sample_id!r} has KL{true_grade}, expected KL{grade}")
        volume = load_volume(data_root, row)
        model_input = to_model_tensor(volume, transform, device)
        logits = infer(model, model_input, device, use_amp).float()[0]
        probabilities = logits.softmax(dim=-1)
        prediction = int(probabilities.argmax().item())
        if prediction != grade:
            raise RuntimeError(
                f"Saved case {sample_id!r} now predicts KL{prediction}, expected KL{grade}; "
                "the checkpoint or evaluation preprocessing may differ."
            )
        cases.append({
            "row": row,
            "volume": volume,
            "model_input": model_input.detach(),
            "logits": logits.detach(),
            "probabilities": probabilities.detach().cpu().numpy(),
            "true_grade": grade,
            "prediction": prediction,
        })
        print(f"Verified {sample_id}: true=KL{grade}, predicted=KL{prediction}", flush=True)
    return cases


def save_selected_cases(cases: list[dict], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "selected_cases.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        fields = ["split", "sample_id", "true_kl", "predicted_kl", "probabilities"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            writer.writerow({
                "split": "validation",
                "sample_id": case["row"]["mri_path"],
                "true_kl": case["true_grade"],
                "predicted_kl": case["prediction"],
                "probabilities": json.dumps(case["probabilities"].tolist()),
            })
    return path


def choose_backgrounds(rows: list[dict[str, str]], data_root: Path,
                       transform, device: torch.device,
                       selected_paths: set[str]) -> tuple[torch.Tensor, list[str]]:
    """Choose one deterministic training reference volume from each KL grade."""
    training = [
        row for row in rows
        if row.get("subset", "").strip().lower() == "train"
        and row.get("mri_path") not in selected_paths
    ]
    background_tensors = []
    background_paths = []
    for grade in range(5):
        candidates = [row for row in training if int(row["kl_grade"]) == grade]
        candidates.sort(key=lambda row: row["mri_path"])
        if not candidates:
            raise RuntimeError(f"No training background volume found for KL{grade}")
        row = random.Random(SELECTION_SEED + 100 + grade).choice(candidates)
        background_tensors.append(to_model_tensor(load_volume(data_root, row), transform, device))
        background_paths.append(row["mri_path"])
    return torch.cat(background_tensors, dim=0), background_paths


class TargetLogit(nn.Module):
    def __init__(self, model: nn.Module, target_class: int, device: torch.device,
                 use_amp: bool):
        super().__init__()
        self.model = model
        self.target_class = target_class
        self.device = device
        self.use_amp = use_amp

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.device.type == "cuda" and self.use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = self.model(inputs)
        else:
            logits = self.model(inputs)
        return logits[:, self.target_class:self.target_class + 1]


def normalize_shap_array(values, expected_shape: tuple[int, ...]) -> np.ndarray:
    if isinstance(values, list):
        if len(values) != 1:
            raise ValueError(f"Expected one SHAP output, received {len(values)}")
        values = values[0]
    result = np.asarray(values, dtype=np.float32)
    result = np.squeeze(result)
    if result.shape != expected_shape:
        raise ValueError(
            f"Unexpected SHAP array shape {result.shape}; expected {expected_shape}. "
            "Check the installed SHAP version and output dimensions."
        )
    return result


def shap_center_map(shap_volume: np.ndarray, depth_index: int) -> np.ndarray:
    """Sum voxel SHAP values inside each patch on the center-depth patch plane."""
    values = torch.from_numpy(shap_volume)[None, None]
    patch_values = F.avg_pool3d(
        values, kernel_size=PATCH_SHAPE, stride=PATCH_SHAPE,
        divisor_override=1,
    )
    patch_depth = depth_index // PATCH_SHAPE[0]
    return patch_values[0, 0, patch_depth].numpy()


def display_slice(volume: np.ndarray, gamma: float) -> np.ndarray:
    center = volume[volume.shape[0] // 2].astype(np.float32)
    low, high = np.percentile(center, (1, 99))
    image = np.clip((center - low) / max(float(high - low), 1e-12), 0, 1)
    return np.power(image, gamma)


def save_figures(cases: list[dict], shap_maps: list[np.ndarray],
                 originals_path: Path, shap_path: Path, gamma: float) -> tuple[Path, Path]:
    originals_path.parent.mkdir(parents=True, exist_ok=True)
    shap_path.parent.mkdir(parents=True, exist_ok=True)
    originals = [display_slice(case["volume"], gamma) for case in cases]
    absolute_values = np.concatenate([np.abs(m).ravel() for m in shap_maps])
    color_limit = float(np.percentile(absolute_values, 99.5))
    color_limit = max(color_limit, 1e-12)

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.5), constrained_layout=True)
    for grade, (axis, image) in enumerate(zip(axes, originals)):
        axis.imshow(image, cmap="gray", vmin=0, vmax=1)
        axis.set_title(f"KL{grade}", fontsize=12, fontweight="bold")
        axis.axis("off")
    fig.savefig(originals_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    absolute_values = np.concatenate([np.abs(m).ravel() for m in shap_maps])
    color_limit = max(float(np.percentile(absolute_values, 99.5)), 1e-12)
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.0), constrained_layout=False)
    fig.subplots_adjust(left=0.018, right=0.925, top=0.92, bottom=0.035,
                        wspace=0.025, hspace=0.10)
    overlay_cmap = plt.get_cmap("coolwarm")
    overlay_norm = Normalize(vmin=-color_limit, vmax=color_limit)
    for grade, case in enumerate(cases):
        axes[0, grade].imshow(originals[grade], cmap="gray", vmin=0, vmax=1)
        axes[0, grade].set_title(f"MRI · KL{grade}", fontsize=10, fontweight="bold")
        upsampled_map = F.interpolate(
            torch.from_numpy(shap_maps[grade])[None, None].float(),
            size=originals[grade].shape, mode="bilinear", align_corners=False,
        )[0, 0].numpy()
        importance = np.abs(upsampled_map) / color_limit
        alpha = np.clip((importance - 0.035) * 1.15, 0.0, 0.62)
        gray_rgb = np.repeat(originals[grade][..., None], 3, axis=-1)
        heat_rgb = overlay_cmap(overlay_norm(upsampled_map))[..., :3]
        composite = gray_rgb * (1.0 - alpha[..., None]) + heat_rgb * alpha[..., None]
        axes[1, grade].imshow(np.clip(composite, 0.0, 1.0), interpolation="nearest")
        axes[1, grade].set_title(f"MRI + SHAP · KL{grade}", fontsize=10, fontweight="bold")
        for row_index in range(2):
            axes[row_index, grade].axis("off")
    scalar = plt.cm.ScalarMappable(
        cmap=overlay_cmap, norm=overlay_norm
    )
    scalar.set_array([])
    color_axis = fig.add_axes([0.95, 0.16, 0.014, 0.68])
    colorbar = fig.colorbar(scalar, cax=color_axis)
    colorbar.set_label("SHAP contribution to true-class logit", fontsize=8)
    colorbar.ax.tick_params(labelsize=7)
    fig.savefig(shap_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return originals_path, shap_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--pretrained", type=Path, default=DEFAULT_PRETRAINED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--figure-original", type=Path, default=DEFAULT_ORIGINAL_FIGURE)
    parser.add_argument("--figure-shap", type=Path, default=DEFAULT_SHAP_FIGURE)
    parser.add_argument(
        "--sample-ids", nargs=5, metavar=("KL0", "KL1", "KL2", "KL3", "KL4"),
        help="Reuse five validation MRI paths in KL0-to-KL4 order and recheck predictions.",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--selection-batch-size", type=int, default=4)
    parser.add_argument("--nsamples", type=int, default=8)
    parser.add_argument("--darken-gamma", type=float, default=1.3)
    args = parser.parse_args()
    if args.selection_batch_size < 1 or args.nsamples < 1 or args.darken_gamma <= 0:
        raise ValueError("Batch size and nsamples must be positive; gamma must be > 0")

    try:
        import shap
    except ImportError as exc:
        raise RuntimeError(
            "The selected server Python environment must have the 'shap' package installed."
        ) from exc

    checkpoint_path = args.run_dir / "best.pt"
    meta_path = args.run_dir / "meta.json"
    for required in (checkpoint_path, meta_path, args.csv, args.data_root, args.pretrained):
        if not required.exists():
            raise FileNotFoundError(required)

    csv_sha = sha256(args.csv)
    pretrained_sha = sha256(args.pretrained)
    if csv_sha != EXPECTED_CSV_SHA256:
        raise RuntimeError(f"CSV hash differs from recorded provenance: {csv_sha}")
    if pretrained_sha != EXPECTED_PRETRAINED_SHA256:
        raise RuntimeError(f"3DINO pretrained hash differs from recorded provenance: {pretrained_sha}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict) or not state:
        raise RuntimeError("best.pt does not contain a model_state_dict")
    cfg = make_config(meta, args.csv, args.data_root, args.pretrained, args.output_dir)
    model = build_model(cfg)
    missing, unexpected = model.load_state_dict(state, strict=False)
    trainable_names = {name for name, param in model.named_parameters() if param.requires_grad}
    missing_trainable = sorted(trainable_names.intersection(missing))
    if missing_trainable or unexpected:
        raise RuntimeError(
            f"Checkpoint/model mismatch: missing trainable={missing_trainable[:8]}, "
            f"unexpected={unexpected[:8]}"
        )
    model.eval()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    model.to(device)

    _, eval_transform = build_transforms()
    rows = read_rows(args.csv)
    use_amp = bool(meta["config"].get("amp", False)) and device.type == "cuda"
    if args.sample_ids:
        cases = load_selected_cases(
            model, rows, args.sample_ids, args.data_root, eval_transform, device, use_amp
        )
        selection_method = "previously selected cases, reverified as correct predictions"
    else:
        cases = choose_correct_cases(
            model, rows, args.data_root, eval_transform, device, use_amp,
            args.selection_batch_size,
        )
        selection_method = "first correct prediction per KL after deterministic seeded shuffle"
    selection_table = save_selected_cases(cases, args.output_dir)
    background, background_paths = choose_backgrounds(
        rows, args.data_root, eval_transform, device,
        {case["row"]["mri_path"] for case in cases},
    )

    shap_maps = []
    if device.type == "cuda":
        torch.cuda.empty_cache()
    for case in cases:
        grade = case["true_grade"]
        target_model = TargetLogit(model, grade, device, use_amp)
        explainer = shap.GradientExplainer(target_model, background)
        # SHAP defaults to a large gradient batch; one interpolation point per
        # forward/backward pass keeps the 3D ViT-L within an 8 GB GPU budget.
        explainer.explainer.batch_size = 1
        try:
            values = explainer.shap_values(
                case["model_input"], nsamples=args.nsamples, rseed=SELECTION_SEED + grade
            )
        finally:
            del explainer, target_model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        attribution = normalize_shap_array(values, EXPECTED_VOLUME_SHAPE)
        depth_index = EXPECTED_VOLUME_SHAPE[0] // 2
        shap_maps.append(shap_center_map(attribution, depth_index))
        print(
            f"Computed SHAP for KL{grade}: selected true-class logit; "
            f"|attribution| max={np.abs(attribution).max():.6g}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "shap_patch_maps.npz",
        **{f"kl{grade}": values for grade, values in enumerate(shap_maps)},
    )
    original_path, shap_path = save_figures(
        cases, shap_maps, args.figure_original, args.figure_shap, args.darken_gamma
    )
    metadata = {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256(checkpoint_path),
        "pretrained_sha256": pretrained_sha,
        "csv_sha256": csv_sha,
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "split": "validation",
        "selection_seed": SELECTION_SEED,
        "selection": selection_method,
        "selection_batch_size": args.selection_batch_size,
        "attribution": "SHAP GradientExplainer on the true-class logit",
        "background": "five class-balanced training volumes, one per KL grade",
        "background_sample_ids": background_paths,
        "nsamples": args.nsamples,
        "central_slice_index": EXPECTED_VOLUME_SHAPE[0] // 2,
        "patch_grid": [10, 10, 10],
        "patch_shap": "sum voxel SHAP values within each patch; retain the 10x10 center-depth patch plane",
        "heatmap_display": "signed SHAP values overlaid on the center MRI slice; shared coolwarm scale, opacity proportional to absolute contribution",
        "original_display_gamma": args.darken_gamma,
        "device": str(device),
        "amp": use_amp,
        "shap_version": getattr(shap, "__version__", "unknown"),
        "selected_cases": [case["row"]["mri_path"] for case in cases],
        "selected_cases_csv": str(selection_table.resolve()),
        "figures": [str(original_path.resolve()), str(shap_path.resolve())],
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Originals: {original_path}")
    print(f"SHAP overlays: {shap_path}")
    print(f"Selection and provenance: {args.output_dir}")


if __name__ == "__main__":
    main()

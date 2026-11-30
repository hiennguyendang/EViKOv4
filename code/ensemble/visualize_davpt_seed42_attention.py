"""Run seed-42 DA-VPT inference on fixed validation cases and plot attention.

For each KL grade, one validation volume is selected deterministically from
the CSV ordering using a fixed RNG seed. The visualization extracts the final
block's mean-head CLS-to-patch attention and displays the center depth slice.
These weights are descriptive attention maps, not causal explanations.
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
import numpy as np
import torch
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
DEFAULT_FIGURE = ROOT / "latex_dacn" / "graphics" / "results" / "eviko_attention_seed42_val.png"
DEFAULT_OUTPUT = ROOT / "output" / "interpretability" / "eviko_davpt_seed42_val"
EXPECTED_CSV_SHA256 = "b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a"
EXPECTED_PRETRAINED_SHA256 = "b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695c"
PROMPT_COUNT = 5
SELECTION_SEED = 42


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def choose_validation_cases(csv_path: Path, grades: list[int]) -> list[dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    validation = [
        row for row in rows
        if row.get("subset", "").strip().lower() in {"val", "validation"}
    ]
    selected = []
    for grade in grades:
        candidates = sorted(
            (row for row in validation if int(row["kl_grade"]) == grade),
            key=lambda row: row["mri_path"],
        )
        if not candidates:
            raise RuntimeError(f"No validation cases found for KL{grade} in {csv_path}")
        rng = random.Random(SELECTION_SEED + grade)
        selected.append(candidates[rng.randrange(len(candidates))])
    return selected


def make_config(meta: dict, csv_path: Path, data_root: Path, pretrained: Path) -> Config:
    run_cfg = meta["config"]
    return Config(
        csv_path=str(csv_path),
        data_root=str(data_root),
        data_pipeline="ijepa_r1",
        pretrained_path=str(pretrained),
        out_dir=str(DEFAULT_OUTPUT),
        mode="ordinal",
        seed=int(run_cfg.get("seed", 42)),
        model_kwargs=meta["model_kwargs"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--pretrained", type=Path, default=DEFAULT_PRETRAINED)
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--split", choices=["val"], default="val")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()

    checkpoint_path = args.run_dir / "best.pt"
    meta_path = args.run_dir / "meta.json"
    for required in (checkpoint_path, meta_path, args.csv, args.data_root, args.pretrained):
        if not required.exists():
            raise FileNotFoundError(required)

    csv_sha = sha256(args.csv)
    pretrained_sha = sha256(args.pretrained)
    if csv_sha != EXPECTED_CSV_SHA256:
        raise RuntimeError(f"CSV hash differs from run provenance: {csv_sha}")
    if pretrained_sha != EXPECTED_PRETRAINED_SHA256:
        raise RuntimeError(f"3DINO pretrained hash differs from run provenance: {pretrained_sha}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict) or not state:
        raise RuntimeError("best.pt does not contain a model_state_dict")

    cfg = make_config(meta, args.csv, args.data_root, args.pretrained)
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
    cases = choose_validation_cases(args.csv, list(range(5)))
    attention_module = model.backbone.blocks[-1].attn
    qkv_cache: dict[str, torch.Tensor] = {}

    def capture_qkv(module, inputs, output):
        tokens = inputs[0]
        # At the final DA-VPT block, sequence = 5 base prompts + CLS + 1000 patches.
        if tokens.ndim == 3 and tokens.shape[1] > 1000:
            qkv_cache["qkv"] = output.detach()

    hook = attention_module.qkv.register_forward_hook(capture_qkv)
    grid_shape = (10, 10, 10)
    figure_data = []
    attention_grids: dict[str, np.ndarray] = {}
    case_rows = []

    try:
        for row in cases:
            qkv_cache.clear()
            mri_path = args.data_root / row["mri_path"]
            volume = np.load(mri_path)["data"]
            if volume.shape != (120, 160, 160):
                raise ValueError(f"Expected an R1 volume of shape (120,160,160), got {volume.shape} at {mri_path}")

            model_input = eval_transform(np.expand_dims(volume, axis=0))
            if not isinstance(model_input, torch.Tensor):
                model_input = torch.as_tensor(model_input, dtype=torch.float32)
            model_input = model_input.unsqueeze(0).to(device=device, dtype=torch.float32)

            with torch.inference_mode():
                if device.type == "cuda" and bool(meta["config"].get("amp", False)):
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        logits = model(model_input)
                else:
                    logits = model(model_input)

            if "qkv" not in qkv_cache:
                raise RuntimeError("The final transformer block did not expose its QKV projection")
            qkv = qkv_cache["qkv"].float()
            batch, token_count, _ = qkv.shape
            heads = int(attention_module.heads)
            head_dim = int(attention_module.head_dim)
            qkv = qkv.reshape(batch, token_count, 3, heads, head_dim).permute(2, 0, 3, 1, 4)
            query, key = qkv[0], qkv[1]
            scores = torch.matmul(query, key.transpose(-2, -1)) * (head_dim ** -0.5)
            probabilities = scores.softmax(dim=-1)

            cls_index = PROMPT_COUNT
            patch_start = PROMPT_COUNT + 1
            patch_values = probabilities[0, :, cls_index, patch_start:].mean(dim=0)
            if patch_values.numel() != int(np.prod(grid_shape)):
                raise ValueError(f"Expected 1000 patch attention values, got {patch_values.numel()}")
            patch_values = patch_values / patch_values.sum().clamp_min(1e-12)
            patch_grid = patch_values.reshape(grid_shape).cpu().numpy()
            attention_grids[f"kl{row['kl_grade']}"] = patch_grid

            center_depth_index = volume.shape[0] // 2
            patch_depth_index = center_depth_index // 12
            slice_grid = patch_grid[patch_depth_index]
            upsampled = F.interpolate(
                torch.from_numpy(slice_grid)[None, None].float(),
                size=volume.shape[1:],
                mode="bilinear",
                align_corners=False,
            )[0, 0].numpy()
            low, high = float(upsampled.min()), float(upsampled.max())
            display_attention = (upsampled - low) / max(high - low, 1e-12)

            mri_slice = volume[center_depth_index].astype(np.float32)
            image_low, image_high = np.percentile(mri_slice, (1, 99))
            display_mri = np.clip((mri_slice - image_low) / max(image_high - image_low, 1e-12), 0, 1)

            probs = logits.float().softmax(dim=-1)[0].cpu().numpy()
            prediction = int(probs.argmax())
            true_grade = int(row["kl_grade"])
            figure_data.append((true_grade, prediction, display_mri, slice_grid, display_attention))
            case_rows.append({
                "split": args.split,
                "sample_id": row["mri_path"],
                "true_kl": true_grade,
                "predicted_kl": prediction,
                **{f"prob_kl{i}": float(probs[i]) for i in range(5)},
            })
            print(
                f"{row['mri_path']}: true=KL{true_grade}, predicted=KL{prediction}, "
                f"probabilities={np.round(probs, 4).tolist()}"
            )
    finally:
        hook.remove()

    fig, axes = plt.subplots(5, 3, figsize=(8.8, 9.2), constrained_layout=True)
    column_titles = ("Lát cắt MRI giữa", "Attention CLS→patch (10×10)", "Chồng attention lên MRI")
    for column, title in enumerate(column_titles):
        axes[0, column].set_title(title, fontsize=11, pad=9)
    for row_index, (true_grade, prediction, mri, grid, overlay) in enumerate(figure_data):
        axes[row_index, 0].imshow(mri, cmap="gray", vmin=0, vmax=1)
        axes[row_index, 1].imshow(grid, cmap="magma", interpolation="nearest")
        axes[row_index, 2].imshow(mri, cmap="gray", vmin=0, vmax=1)
        axes[row_index, 2].imshow(overlay, cmap="turbo", alpha=0.48, vmin=0, vmax=1)
        axes[row_index, 0].set_ylabel(f"Thật KL{true_grade}\nDự đoán KL{prediction}", fontsize=9)
        for column in range(3):
            axes[row_index, column].set_xticks([])
            axes[row_index, column].set_yticks([])
            for spine in axes[row_index, column].spines.values():
                spine.set_visible(False)

    args.figure.parent.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    np.savez_compressed(args.output_dir / "cls_to_patch_attention_seed42_val.npz", **attention_grids)
    with (args.output_dir / "case_predictions.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(case_rows[0]))
        writer.writeheader()
        writer.writerows(case_rows)

    run_info = {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256(checkpoint_path),
        "pretrained_sha256": pretrained_sha,
        "csv_sha256": csv_sha,
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "split": args.split,
        "selection_seed": SELECTION_SEED,
        "selection": "one deterministically sampled validation volume per KL grade",
        "attention": "mean-head final-block CLS-to-patch softmax, renormalized over patch keys",
        "central_slice": "depth index 60; patch-depth token slice 5 of a 10x10x10 grid",
        "device": str(device),
        "amp": bool(meta["config"].get("amp", False) and device.type == "cuda"),
        "figure": str(args.figure.resolve()),
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(run_info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Figure: {args.figure}")
    print(f"Raw patch maps and metadata: {args.output_dir}")
    print(f"Device: {device}; checkpoint epoch: {run_info['checkpoint_epoch']}")


if __name__ == "__main__":
    main()

"""Overlay final-block CLS-to-patch attention on the five MRI examples in DACN Fig. 2.1."""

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
from densetransformer_3dino.src.model import build_model  # noqa: E402
from ijepa.data import build_transforms  # noqa: E402


DEFAULT_RUN = Path(r"I:\EViKO_TEMP\checkpoints\13. 3DINO + DenseBus Weighted Sum + DA-VPT\seed42")
DEFAULT_CSV = ROOT / "data" / "unified_xray_mri_label.csv"
DEFAULT_DATA_ROOT = Path(r"I:\EViKO_TEMP\data\SAG_3D_DESS_v2_full\MRI_Numpy")
DEFAULT_PRETRAINED = Path(r"I:\EViKO_TEMP\pretrained\3dino_vit_weights.pth")
DEFAULT_OUTPUT = ROOT / "output" / "interpretability" / "eviko_figure21_attention"
DEFAULT_ORIGINAL_FIGURE = ROOT / "output" / "paper_figures" / "eviko_figure21_originals.png"
DEFAULT_ATTENTION_FIGURE = ROOT / "output" / "paper_figures" / "eviko_figure21_attention_overlay.png"
EXPECTED_CSV_SHA256 = "b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a"
EXPECTED_PRETRAINED_SHA256 = "b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695c"
EXPECTED_VOLUME_SHAPE = (120, 160, 160)
PATCH_GRID = (10, 10, 10)
PATCH_SHAPE = (12, 16, 16)
FIGURE21_CASES = [
    "9488360_10056612_RIGHT.npz",
    "9487409_10421625_LEFT.npz",
    "9534106_10093916_RIGHT.npz",
    "9466320_10425312_RIGHT.npz",
    "9549818_10408313_RIGHT.npz",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_slice(volume: np.ndarray, gamma: float = 1.35) -> np.ndarray:
    image = volume[volume.shape[0] // 2].astype(np.float32)
    low, high = np.percentile(image, (2, 99))
    image = np.clip((image - low) / max(float(high - low), 1e-12), 0, 1)
    return np.power(image, gamma)


def render_figures(cases: list[dict], maps: list[np.ndarray], originals_path: Path,
                   attention_path: Path) -> None:
    originals_path.parent.mkdir(parents=True, exist_ok=True)
    attention_path.parent.mkdir(parents=True, exist_ok=True)
    images = [display_slice(case["volume"]) for case in cases]

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4), constrained_layout=True)
    for grade, (axis, image) in enumerate(zip(axes, images)):
        axis.imshow(image, cmap="gray", vmin=0, vmax=1)
        axis.set_title(f"KL{grade}", fontsize=11, fontweight="bold")
        axis.axis("off")
    fig.savefig(originals_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Figure 5 contains only the attention overlays.  The original MRI row is
    # already shown separately in Figure 3, so repeating it here wastes space.
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4), constrained_layout=False)
    fig.subplots_adjust(left=0.018, right=0.985, top=0.84, bottom=0.035,
                        wspace=0.025)
    cmap = plt.get_cmap("turbo")
    for grade, (case, image, patch_map) in enumerate(zip(cases, images, maps)):
        center_plane = patch_map[EXPECTED_VOLUME_SHAPE[0] // 2 // PATCH_SHAPE[0]]
        upsampled = F.interpolate(
            torch.from_numpy(center_plane)[None, None].float(),
            size=image.shape,
            mode="bilinear",
            align_corners=False,
        )[0, 0].numpy()
        scale = float(np.percentile(upsampled, 99.5))
        relative = np.clip(upsampled / max(scale, 1e-12), 0.0, 1.0)
        alpha = 0.48 * np.power(relative, 0.8)
        heat_rgb = cmap(relative)[..., :3]
        gray_rgb = np.repeat(image[..., None], 3, axis=-1)
        overlay = gray_rgb * (1.0 - alpha[..., None]) + heat_rgb * alpha[..., None]
        axes[grade].imshow(np.clip(overlay, 0.0, 1.0), interpolation="nearest")
        axes[grade].set_title(f"KL{grade}", fontsize=11, fontweight="bold")
        axes[grade].axis("off")

    fig.savefig(attention_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--pretrained", type=Path, default=DEFAULT_PRETRAINED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--figure-original", type=Path, default=DEFAULT_ORIGINAL_FIGURE)
    parser.add_argument("--figure-attention", type=Path, default=DEFAULT_ATTENTION_FIGURE)
    parser.add_argument(
        "--sample-ids", nargs=5, metavar=("KL0", "KL1", "KL2", "KL3", "KL4"),
        default=FIGURE21_CASES,
        help="MRI file names matching the five examples in DACN Figure 2.1, in KL order.",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()

    checkpoint_path = args.run_dir / "best.pt"
    meta_path = args.run_dir / "meta.json"
    for required in (checkpoint_path, meta_path, args.csv, args.data_root, args.pretrained):
        if not required.exists():
            raise FileNotFoundError(required)
    csv_hash = sha256(args.csv)
    pretrained_hash = sha256(args.pretrained)
    if csv_hash != EXPECTED_CSV_SHA256:
        raise RuntimeError(f"CSV hash differs from recorded provenance: {csv_hash}")
    if pretrained_hash != EXPECTED_PRETRAINED_SHA256:
        raise RuntimeError(f"3DINO pretrained hash differs from recorded provenance: {pretrained_hash}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict) or not state:
        raise RuntimeError("best.pt does not contain a model_state_dict")
    config = Config(
        csv_path=str(args.csv), data_root=str(args.data_root), data_pipeline="ijepa_r1",
        pretrained_path=str(args.pretrained), out_dir=str(args.output_dir), mode="ordinal",
        seed=int(meta["config"].get("seed", 42)), model_kwargs=meta["model_kwargs"],
    )
    model = build_model(config)
    missing, unexpected = model.load_state_dict(state, strict=False)
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    missing_trainable = sorted(trainable.intersection(missing))
    if missing_trainable or unexpected:
        raise RuntimeError(
            f"Checkpoint/model mismatch: missing trainable={missing_trainable[:8]}, "
            f"unexpected={unexpected[:8]}"
        )
    model.eval()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    model.to(device)
    attention_module = model.backbone.blocks[-1].attn
    prompt_count = int(model.num_prompts)
    if prompt_count != 5 or model.prompt_mode != "davpt":
        raise RuntimeError(f"Expected five DA-VPT prompts, got {model.prompt_mode=} {prompt_count=}")

    rows_by_path = {}
    with args.csv.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            rows_by_path[row["mri_path"]] = row
    _, transform = build_transforms()
    use_amp = bool(meta["config"].get("amp", False)) and device.type == "cuda"
    cache: dict[str, torch.Tensor] = {}

    def capture_qkv(_module, inputs, output):
        tokens = inputs[0]
        if tokens.ndim == 3 and tokens.shape[1] > 1000:
            cache["qkv"] = output.detach()

    hook = attention_module.qkv.register_forward_hook(capture_qkv)
    cases, attention_maps, case_rows = [], [], []
    try:
        for grade, sample_id in enumerate(args.sample_ids):
            row = rows_by_path.get(sample_id)
            if row is None or int(row["kl_grade"]) != grade:
                raise ValueError(f"Expected Figure 2.1 KL{grade} sample, got {sample_id}")
            with np.load(args.data_root / sample_id) as archive:
                volume = archive["data"]
            if tuple(volume.shape) != EXPECTED_VOLUME_SHAPE:
                raise ValueError(f"Unexpected R1 MRI shape {volume.shape} for {sample_id}")
            transformed = transform(np.expand_dims(volume, axis=0))
            if not isinstance(transformed, torch.Tensor):
                transformed = torch.as_tensor(transformed, dtype=torch.float32)
            model_input = transformed.unsqueeze(0).to(device=device, dtype=torch.float32)
            cache.clear()
            with torch.inference_mode():
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        logits = model(model_input)
                else:
                    logits = model(model_input)
            if "qkv" not in cache:
                raise RuntimeError(f"No final-block QKV captured for {sample_id}")

            qkv = cache["qkv"].float()
            batch, token_count, _ = qkv.shape
            heads, head_dim = int(attention_module.heads), int(attention_module.head_dim)
            qkv = qkv.reshape(batch, token_count, 3, heads, head_dim).permute(2, 0, 3, 1, 4)
            query, key = qkv[0], qkv[1]
            scores = (query @ key.transpose(-2, -1)) * (head_dim ** -0.5)
            probabilities = scores.softmax(dim=-1)
            cls_index = prompt_count
            patch_start = prompt_count + 1
            patch_attention = probabilities[0, :, cls_index, patch_start:].mean(dim=0)
            if patch_attention.numel() != int(np.prod(PATCH_GRID)):
                raise ValueError(f"Expected 1000 patch weights, got {patch_attention.numel()}")
            patch_mass = float(patch_attention.sum().cpu())
            patch_attention = patch_attention / max(patch_mass, 1e-12)
            attention_map = patch_attention.reshape(PATCH_GRID).cpu().numpy()

            probs = logits.float().softmax(dim=-1)[0].cpu().numpy()
            prediction = int(probs.argmax())
            cases.append({"volume": volume, "true_grade": grade, "prediction": prediction})
            attention_maps.append(attention_map)
            case_rows.append({
                "split": "validation", "sample_id": sample_id, "true_kl": grade,
                "predicted_kl": prediction,
                "cls_attention_mass_on_patches": patch_mass,
                **{f"prob_kl{i}": float(probs[i]) for i in range(5)},
            })
            print(f"{sample_id}: true=KL{grade}, predicted=KL{prediction}", flush=True)
    finally:
        hook.remove()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "cls_to_patch_attention_maps.npz",
        **{f"kl{i}": attention_maps[i] for i in range(5)},
    )
    with (args.output_dir / "selected_cases.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(case_rows[0]))
        writer.writeheader()
        writer.writerows(case_rows)
    render_figures(cases, attention_maps, args.figure_original, args.figure_attention)

    metadata = {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256(checkpoint_path),
        "pretrained_sha256": pretrained_hash,
        "csv_sha256": csv_hash,
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "cases": args.sample_ids,
        "selection_source": "the five embedded MRI examples in latex_dacn Figure 2.1",
        "attention": "mean-head final-block CLS-to-patch softmax, conditioned on patch keys",
        "token_order": "five DA-VPT prompts, CLS, then 1000 image patches",
        "center_slice": "depth index 60; patch-depth index 5 of a 10x10x10 grid",
        "overlay": "relative center-slice attention over the original MRI slice",
        "device": str(device),
        "amp": use_amp,
        "figures": [str(args.figure_original.resolve()), str(args.figure_attention.resolve())],
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Original MRI figure: {args.figure_original}")
    print(f"Attention overlay figure: {args.figure_attention}")
    print(f"Attention maps and provenance: {args.output_dir}")


if __name__ == "__main__":
    main()

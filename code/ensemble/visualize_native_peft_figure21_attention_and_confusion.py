"""Build comparable Figure 2.1 attention overlays and five-seed mean CMs.

Attention overlays use seed 42 and the same five MRI volumes as DACN Fig. 2.1.
Confusion matrices are read from the already saved test_evaluation artifacts for
seeds 42--46; this script does not rerun test inference.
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
from densetransformer_3dino.src.model import build_model as build_davpt_model  # noqa: E402
from densetransformer_3dino.src.native_peft import (  # noqa: E402
    build_dvpt_model,
    build_vpt_model,
)
from ijepa.data import build_transforms  # noqa: E402
from confusion_matrix_plot import add_percent_colorbar, plot_mean_confusion  # noqa: E402


RUNS_ROOT = Path(r"I:\EViKO_TEMP\checkpoints_usable\checkpoints")
CSV_PATH = ROOT / "data" / "unified_xray_mri_label.csv"
DATA_ROOT = Path(r"I:\EViKO_TEMP\data\SAG_3D_DESS_v2_full\MRI_Numpy")
PRETRAINED_PATH = Path(r"I:\EViKO_TEMP\pretrained\3dino_vit_weights.pth")
OUTPUT_DIR = ROOT / "output" / "interpretability" / "native_peft_figure21"
RESULTS_DIR = ROOT / "output" / "paper_figures"
EXPECTED_CSV_SHA256 = "b7ee25a9e3535ec407d04302427abfb8535dd2ef7e8630c7f0c6e5a8310e557a"
EXPECTED_PRETRAINED_SHA256 = "b68dde2e435648bdf72edae70f970b07e4a903a8122c5be9e360bdb076cf695c"
EXPECTED_VOLUME_SHAPE = (120, 160, 160)
PATCH_GRID = (10, 10, 10)
PATCH_SHAPE = (12, 16, 16)
SEEDS = (42, 43, 44, 45, 46)
FIGURE21_CASES = (
    "9488360_10056612_RIGHT.npz",
    "9487409_10421625_LEFT.npz",
    "9534106_10093916_RIGHT.npz",
    "9466320_10425312_RIGHT.npz",
    "9549818_10408313_RIGHT.npz",
)
MODEL_SPECS = {
    "vpt_deep": {
        "display": "VPT-Deep",
        "folder": "14. 3DINO + VPT-Deep",
        "builder": "vpt",
        "query": "CLS query to patch keys; patch-key distribution renormalized",
        "cls_index": 0,
        "patch_start": 9,
        "query_indices": (0,),
    },
    "dvpt": {
        "display": "DVPT",
        "folder": "8. 3DINO + DVPT",
        "builder": "dvpt",
        "query": "mean of the final 50 prompts and CLS queries to patch keys; each query conditioned on patch keys before averaging",
        "cls_index": 50,
        "patch_start": 51,
        "query_indices": tuple(range(51)),
    },
    "davpt": {
        "display": "DA-VPT",
        "folder": "9. 3DINO + DA-VPT",
        "builder": "davpt",
        "query": "CLS query to patch keys; patch-key distribution renormalized",
        "cls_index": 5,
        "patch_start": 6,
        "query_indices": (5,),
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_model_for_spec(builder_name: str, cfg: Config):
    if builder_name == "vpt":
        return build_vpt_model(cfg)
    if builder_name == "dvpt":
        return build_dvpt_model(cfg)
    if builder_name == "davpt":
        return build_davpt_model(cfg)
    raise ValueError(f"Unknown model builder {builder_name}")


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


def extract_final_patch_attention(model, attention_module, inputs: torch.Tensor,
                                  spec: dict) -> tuple[np.ndarray, np.ndarray, float]:
    cache: dict[str, torch.Tensor] = {}

    def capture_qkv(_module, module_inputs, output):
        tokens = module_inputs[0]
        # DA-VPT makes an additional QKV call for metric proxies using only
        # the five prompt vectors. Keep the full image-sequence projection.
        if tokens.ndim == 3 and tokens.shape[1] > 1000:
            cache["tokens"] = tokens.detach()
            cache["qkv"] = output.detach()

    hook = attention_module.qkv.register_forward_hook(capture_qkv)
    try:
        with torch.inference_mode():
            logits = model(inputs)
    finally:
        hook.remove()
    if "qkv" not in cache:
        raise RuntimeError("Final attention block did not expose QKV")

    qkv = cache["qkv"].float()
    token_count = qkv.shape[1]
    heads = int(attention_module.heads)
    head_dim = int(attention_module.head_dim)
    if qkv.shape[-1] != 3 * heads * head_dim:
        raise ValueError(f"Unexpected QKV width: {tuple(qkv.shape)}")
    qkv = qkv.reshape(1, token_count, 3, heads, head_dim).permute(2, 0, 3, 1, 4)
    query, key = qkv[0], qkv[1]
    scores = (query @ key.transpose(-2, -1)) * (head_dim ** -0.5)
    probabilities = scores.softmax(dim=-1)[0]  # heads x tokens x tokens

    query_indices = torch.as_tensor(spec["query_indices"], device=probabilities.device)
    patch_start = int(spec["patch_start"])
    patch_attention = probabilities.index_select(1, query_indices)[:, :, patch_start:]
    if patch_attention.shape[-1] != int(np.prod(PATCH_GRID)):
        raise ValueError(
            f"Expected 1000 patch keys for {spec['display']}, "
            f"captured {patch_attention.shape[-1]} from {token_count} tokens"
        )
    # Condition each query's weights on image patches, then average queries and heads.
    patch_mass_per_query = patch_attention.sum(dim=-1)
    conditional = patch_attention / patch_mass_per_query.unsqueeze(-1).clamp_min(1e-12)
    mean_patch_mass = float(patch_mass_per_query.mean().cpu())
    patch_map = conditional.mean(dim=(0, 1)).reshape(PATCH_GRID).cpu().numpy()
    probs = logits.float().softmax(dim=-1)[0].cpu().numpy()
    return patch_map.astype(np.float32), probs, mean_patch_mass


def display_slice(volume: np.ndarray, gamma: float = 1.35) -> np.ndarray:
    image = volume[volume.shape[0] // 2].astype(np.float32)
    low, high = np.percentile(image, (2, 99))
    image = np.clip((image - low) / max(float(high - low), 1e-12), 0, 1)
    return np.power(image, gamma)


def render_attention_figure(cases: list[dict], maps: list[np.ndarray],
                            output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    images = [display_slice(case["volume"]) for case in cases]
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.0), constrained_layout=False)
    fig.subplots_adjust(left=0.018, right=0.925, top=0.92, bottom=0.035,
                        wspace=0.025, hspace=0.10)
    cmap = plt.get_cmap("turbo")
    for grade, (image, patch_map) in enumerate(zip(images, maps)):
        axes[0, grade].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[0, grade].set_title(f"KL{grade}", fontsize=11, fontweight="bold")
        center_map = patch_map[EXPECTED_VOLUME_SHAPE[0] // 2 // PATCH_SHAPE[0]]
        upsampled = F.interpolate(
            torch.from_numpy(center_map)[None, None].float(),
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
        axes[1, grade].imshow(np.clip(overlay, 0.0, 1.0), interpolation="nearest")
        for row in range(2):
            axes[row, grade].axis("off")
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_attention_for_model(slug: str, spec: dict, cases: list[dict],
                            pretrained: Path, device: torch.device,
                            use_amp: bool, output_dir: Path, results_dir: Path) -> dict:
    run_dir = RUNS_ROOT / spec["folder"] / "seed42"
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    checkpoint_path = run_dir / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict) or not state:
        raise RuntimeError(f"{checkpoint_path} does not contain model_state_dict")
    cfg = Config(
        csv_path=str(CSV_PATH),
        data_root=str(DATA_ROOT),
        data_pipeline="ijepa_r1",
        pretrained_path=str(pretrained),
        out_dir=str(output_dir / slug),
        mode="ordinal",
        seed=42,
        model_kwargs=meta["model_kwargs"],
    )
    model = build_model_for_spec(spec["builder"], cfg)
    missing, unexpected = model.load_state_dict(state, strict=False)
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    missing_trainable = sorted(trainable.intersection(missing))
    if missing_trainable or unexpected:
        raise RuntimeError(
            f"{spec['display']} checkpoint mismatch: missing trainable={missing_trainable[:8]}, "
            f"unexpected={unexpected[:8]}"
        )
    model.eval().to(device)
    attention_module = model.backbone.blocks[-1].attn
    maps, rows = [], []
    for case in cases:
        inputs = case["inputs"]
        if use_amp and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                patch_map, probs, patch_mass = extract_final_patch_attention(
                    model, attention_module, inputs, spec
                )
        else:
            patch_map, probs, patch_mass = extract_final_patch_attention(
                model, attention_module, inputs, spec
            )
        prediction = int(np.argmax(probs))
        maps.append(patch_map)
        rows.append({
            "sample_id": case["sample_id"],
            "true_kl": case["grade"],
            "predicted_kl": prediction,
            "mean_attention_mass_on_image_patches": patch_mass,
            **{f"prob_kl{i}": float(probs[i]) for i in range(5)},
        })
        print(
            f"{spec['display']} {case['sample_id']}: true KL{case['grade']}, "
            f"predicted KL{prediction}", flush=True,
        )

    model_output = output_dir / slug
    model_output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        model_output / "final_patch_attention_seed42.npz",
        **{f"kl{i}": patch_map for i, patch_map in enumerate(maps)},
    )
    with (model_output / "figure21_predictions.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure_path = results_dir / f"3dino_{slug}_figure21_attention.png"
    render_attention_figure(cases, maps, figure_path)
    info = {
        "model": spec["display"],
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "split_for_figure_cases": "as defined in the shared dataset CSV; same five cases as DACN Figure 2.1",
        "cases": FIGURE21_CASES,
        "attention": f"mean-head final-block {spec['query']}",
        "token_indices": {
            "queries": list(spec["query_indices"]),
            "patch_key_start": int(spec["patch_start"]),
            "patch_key_count": int(np.prod(PATCH_GRID)),
        },
        "center_slice": "depth index 60; patch-depth index 5 of a 10x10x10 grid",
        "figure": str(figure_path.resolve()),
    }
    (model_output / "run_metadata.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    del model, checkpoint, state
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return info


def make_mean_confusion(slug: str, spec: dict, output_dir: Path,
                        results_dir: Path) -> dict:
    matrices, metric_rows = [], []
    for seed in SEEDS:
        metrics_path = RUNS_ROOT / spec["folder"] / f"seed{seed}" / "test_evaluation" / "test_metrics.json"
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
        raise ValueError(f"Test class supports differ across seeds for {spec['display']}")
    mean_matrix = stacked.mean(axis=0)
    model_output = output_dir / slug
    model_output.mkdir(parents=True, exist_ok=True)
    matrix_csv = model_output / "test_confusion_mean_seed42_46.csv"
    with matrix_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_label/predicted_label", *(f"KL{i}" for i in range(5))])
        for index, row in enumerate(mean_matrix):
            writer.writerow([f"KL{index}", *(f"{value:.2f}" for value in row)])
    figure_path = results_dir / f"3dino_{slug}_confusion_mean_seed42_46.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.6, 6.6), constrained_layout=True)
    image = plot_mean_confusion(
        ax, mean_matrix, title=spec["display"], title_fontsize=15, cell_fontsize=12
    )
    add_percent_colorbar(fig, image, ax=ax)
    fig.savefig(figure_path, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    summary = {
        "model": spec["display"],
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
        f"{spec['display']} test mean: Acc={summary['mean_accuracy']:.4f} "
        f"±{summary['std_accuracy_sample']:.4f}, QWK={summary['mean_qwk']:.4f} "
        f"±{summary['std_qwk_sample']:.4f}", flush=True,
    )
    return summary


def main() -> None:
    global RUNS_ROOT, CSV_PATH, DATA_ROOT, PRETRAINED_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--pretrained", type=Path, default=PRETRAINED_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--skip-attention", action="store_true", help="only aggregate saved test metrics")
    parser.add_argument("--skip-confusion", action="store_true", help="only compute seed-42 attention maps")
    args = parser.parse_args()

    RUNS_ROOT, CSV_PATH = args.runs_root, args.csv
    DATA_ROOT, PRETRAINED_PATH = args.data_root, args.pretrained
    for required in (CSV_PATH, DATA_ROOT, PRETRAINED_PATH):
        if not required.exists():
            raise FileNotFoundError(required)
    csv_hash = sha256(CSV_PATH)
    pretrained_hash = sha256(PRETRAINED_PATH)
    if csv_hash != EXPECTED_CSV_SHA256:
        raise RuntimeError(f"CSV hash differs from audited runs: {csv_hash}")
    if pretrained_hash != EXPECTED_PRETRAINED_SHA256:
        raise RuntimeError(f"3DINO pretrained hash differs from audited runs: {pretrained_hash}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    summaries = {}
    if not args.skip_confusion:
        for slug, spec in MODEL_SPECS.items():
            summaries[slug] = make_mean_confusion(slug, spec, args.output_dir, args.results_dir)

    attention_info = {}
    if not args.skip_attention:
        _, transform = build_transforms()
        cases = load_cases(CSV_PATH, DATA_ROOT, transform, device)
        for slug, spec in MODEL_SPECS.items():
            meta_path = RUNS_ROOT / spec["folder"] / "seed42" / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            use_amp = bool(meta["config"].get("amp", False)) and device.type == "cuda"
            # The autocast context is inside the inference function to keep QKV and softmax in fp32.
            attention_info[slug] = run_attention_for_model(
                slug, spec, cases, PRETRAINED_PATH, device, use_amp,
                args.output_dir, args.results_dir,
            )
    manifest = {
        "csv_sha256": csv_hash,
        "pretrained_sha256": pretrained_hash,
        "attention_seed": 42,
        "confusion_seeds": list(SEEDS),
        "attention_cases": list(FIGURE21_CASES),
        "device": str(device),
        "attention": attention_info,
        "confusion": summaries,
        "test_inference_rerun": False,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Artifacts: {args.output_dir}")


if __name__ == "__main__":
    main()

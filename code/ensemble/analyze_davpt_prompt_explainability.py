"""Paired DA-VPT prompt ablation, embedding retrieval, and prompt attention maps.

This is an inference-only analysis for native 3DINO + raw DA-VPT checkpoints.
It never updates model weights. Prompt ablation masks selected prompt key/value
columns from MHSA; because standard DA-VPT prompt outputs are discarded and the
CLS-only head is used, this is functionally equivalent to deleting those
prompt tokens for all retained queries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader


# The checkpoint loader emits Vietnamese status messages. Windows consoles may
# default to cp1252, which raises UnicodeEncodeError before inference starts.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="backslashreplace")


ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
sys.path.insert(0, str(CODE / "baselines"))
sys.path.insert(0, str(CODE))

from common.checkpoint import load_checkpoint  # noqa: E402
from common.config import Config  # noqa: E402
from common.data import CustomDataset  # noqa: E402
from common.metrics import compute_comprehensive_metrics  # noqa: E402
from densetransformer_3dino.src.model import build_model  # noqa: E402
from ijepa.data import build_transforms  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def choose_split_frame(
    csv_path: Path, split: str, max_per_class: int, seed: int
) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    if not {"mri_path", "kl_grade", "subset"}.issubset(frame.columns):
        raise ValueError("CSV must contain mri_path, kl_grade, and subset columns")
    subset = frame["subset"].astype(str).str.strip().str.lower()
    split_values = {"validation": {"val", "validation"}, "test": {"test"}}
    if split not in split_values:
        raise ValueError(f"unsupported analysis split: {split}")
    frame = frame.loc[subset.isin(split_values[split])].copy()
    frame["kl_grade"] = frame["kl_grade"].astype(int)
    selected = []
    for grade in range(5):
        candidates = frame.loc[frame["kl_grade"] == grade].copy()
        if candidates.empty:
            raise ValueError(f"Validation split has no KL{grade} cases")
        if max_per_class > 0 and len(candidates) > max_per_class:
            candidates["_stable_key"] = candidates["mri_path"].map(
                lambda value: hashlib.sha256(
                    f"{seed}|{grade}|{value}".encode("utf-8")
                ).hexdigest()
            )
            # pandas.DataFrame.nsmallest only supports numeric dtypes; the
            # SHA256 key is intentionally a string so selection is stable
            # across processes and pandas versions.
            candidates = candidates.sort_values(
                "_stable_key", kind="stable"
            ).head(max_per_class)
        selected.append(candidates.drop(columns=["_stable_key"], errors="ignore"))
    return pd.concat(selected, ignore_index=True).sort_values(
        ["kl_grade", "mri_path"], kind="stable"
    ).reset_index(drop=True)


def bootstrap_difference(
    positive: np.ndarray, negative: np.ndarray, seed: int, iterations: int = 2000
) -> dict[str, float | None]:
    if positive.size == 0 or negative.size == 0:
        return {"mean": None, "ci95_low": None, "ci95_high": None}
    rng = np.random.default_rng(seed)
    pos_idx = rng.integers(0, len(positive), size=(iterations, len(positive)))
    neg_idx = rng.integers(0, len(negative), size=(iterations, len(negative)))
    differences = positive[pos_idx].mean(axis=1) - negative[neg_idx].mean(axis=1)
    return {
        "mean": float(positive.mean() - negative.mean()),
        "ci95_low": float(np.quantile(differences, 0.025)),
        "ci95_high": float(np.quantile(differences, 0.975)),
    }


def cosine_matrix(values: torch.Tensor) -> torch.Tensor:
    values = torch.nn.functional.normalize(values.float(), dim=-1)
    return values @ values.transpose(-1, -2)


def make_interventions(model) -> tuple[list[dict[str, Any]], list[list[int]], torch.Tensor]:
    prompts = model.raw_prompts.prompt.detach().float().cpu()  # (layers, M, D)
    count = int(model.num_prompts)
    if prompts.ndim != 3 or prompts.shape[1] != count:
        raise RuntimeError(f"unexpected raw prompt tensor shape: {tuple(prompts.shape)}")
    # Average layer-wise cosine similarity. Select one pair before looking at
    # labels or predictions, then freeze it for the paired validation analysis.
    pairwise = cosine_matrix(prompts).mean(dim=0)
    pairwise.fill_diagonal_(-2.0)
    pair = torch.nonzero(pairwise == pairwise.max(), as_tuple=False)[0].tolist()
    cases = [{"name": "baseline", "removed": []}]
    cases.extend({"name": f"remove_prompt_{idx}", "removed": [idx]} for idx in range(count))
    cases.append({"name": f"remove_similar_pair_{pair[0]}_{pair[1]}", "removed": pair})
    cases.append({"name": "remove_all_prompts", "removed": list(range(count))})
    return cases, pair, cosine_matrix(prompts).mean(dim=0)


def install_key_value_ablation(model) -> dict[str, Any]:
    """Install a runtime-only SDPA key mask controlled by mutable state."""
    if model.use_instance_system:
        raise ValueError("this analysis currently supports standard DA-VPT without instance prompts")
    if model.prompt_mode != "davpt" or model.last_prompt_to_head:
        raise ValueError("expected raw DA-VPT with the CLS-only classification head")
    original = model._run_attention
    state: dict[str, Any] = {"removed": []}

    def run_attention(self, block, tokens, attn_mask=None):
        removed = state["removed"]
        if not removed:
            return original(block, tokens, attn_mask)
        if attn_mask is not None:
            raise RuntimeError("unexpected pre-existing attention mask in standard DA-VPT")
        prompt_count = int(self.num_prompts)
        token_count = int(tokens.shape[1])
        if min(removed) < 0 or max(removed) >= prompt_count:
            raise ValueError("only prompt-prefix key/value positions can be ablated")
        allowed = torch.ones(
            (1, 1, token_count, token_count), device=tokens.device, dtype=torch.bool
        )
        indices = torch.as_tensor(removed, device=tokens.device, dtype=torch.long)
        allowed[..., indices] = False
        # SDPA's boolean mask uses True for keys that are allowed to contribute.
        # Prompt-query rows may still be computed, but their outputs are unused
        # in the B2 CLS-only path; masking their key/value slots makes all
        # retained token outputs equal to physically deleting those tokens.
        return block.attn(tokens, attn_mask=allowed)

    model._run_attention = MethodType(run_attention, model)
    return state


def capture_attention(model, layers: list[int]):
    cache: dict[int, torch.Tensor] = {}
    hooks = []
    for layer_idx in layers:
        module = model.backbone.blocks[layer_idx].attn.qkv

        def save_qkv(_module, inputs, output, idx=layer_idx):
            # DA-VPT also projects its metric proxy prompts through this same
            # qkv layer as a 2-D tensor after MHSA. Capture the joint prompt +
            # image sequence from the attention call, not that later proxy
            # projection (which would overwrite the cache at guided layers).
            if inputs and inputs[0].ndim == 3:
                cache[idx] = output.detach().float().cpu()

        hooks.append(module.register_forward_hook(save_qkv))
    return cache, hooks


def prompt_patch_maps(model, qkv_cache: dict[int, torch.Tensor], layers: list[int]):
    maps = []
    patch_mass = []
    entropy_rows = []
    prompt_count = int(model.num_prompts)
    heads = int(model.backbone.blocks[0].attn.heads)
    head_dim = int(model.backbone.blocks[0].attn.head_dim)
    patch_count = int(model.backbone.pos_embed.shape[1] - 1)
    for layer_idx in layers:
        if layer_idx not in qkv_cache:
            raise RuntimeError(f"attention QKV was not captured at layer {layer_idx}")
        qkv = qkv_cache[layer_idx]
        batch, tokens, _ = qkv.shape
        if tokens != prompt_count + patch_count + 1:
            raise RuntimeError(
                f"unexpected attention sequence at layer {layer_idx}: "
                f"batch={batch}, tokens={tokens}"
            )
        qkv = qkv.reshape(batch, tokens, 3, heads, head_dim).permute(2, 0, 3, 1, 4)
        query, key = qkv[0], qkv[1]  # (batch, heads, tokens, head_dim)
        scores = torch.einsum(
            "bhmd,bhnd->bhmn", query[:, :, :prompt_count], key
        ) * (head_dim ** -0.5)
        probabilities = scores.softmax(dim=-1)
        patch_attention = probabilities[:, :, :, prompt_count + 1:]
        mass = patch_attention.sum(dim=-1).mean(dim=1)
        conditional = patch_attention / patch_attention.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        mean_heads = conditional.mean(dim=1)
        maps.append(mean_heads.reshape(batch, prompt_count, 10, 10, 10).numpy().astype(np.float16))
        patch_mass.append(mass.numpy().astype(np.float32))
        entropy = -(conditional * conditional.clamp_min(1e-12).log()).sum(dim=-1)
        effective = entropy.exp().mean(dim=1)
        top_count = max(1, int(round(patch_count * 0.1)))
        top_mass = conditional.topk(top_count, dim=-1).values.sum(dim=-1).mean(dim=1)
        for batch_idx in range(batch):
            for prompt_idx in range(prompt_count):
                entropy_rows.append({
                    "batch_index": batch_idx,
                    "layer": layer_idx,
                    "prompt": prompt_idx,
                    "effective_patch_count": float(effective[batch_idx, prompt_idx]),
                    "top_10pct_conditional_attention_mass": float(top_mass[batch_idx, prompt_idx]),
                    "mean_attention_mass_on_patches": float(mass[batch_idx, prompt_idx]),
                })
    return np.stack(maps, axis=1), np.stack(patch_mass, axis=1), entropy_rows


def metrics_document(labels: np.ndarray, logits: np.ndarray) -> dict[str, Any]:
    probs = torch.as_tensor(logits).softmax(dim=-1).numpy()
    predictions = probs.argmax(axis=1)
    document = compute_comprehensive_metrics(
        predictions, labels, probs, test_loss=float("nan")
    )
    return {
        key: (value.tolist() if isinstance(value, np.ndarray) else value)
        for key, value in document.items()
    }


def bootstrap_delta(values: np.ndarray, seed: int, iterations: int = 2000):
    if values.size == 0:
        return {"mean": None, "ci95_low": None, "ci95_high": None}
    rng = np.random.default_rng(seed)
    n = len(values)
    sampled = rng.integers(0, n, size=(iterations, n))
    means = values[sampled].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
    }


def save_attention_figures(
    out_dir: Path,
    representative_cases: dict[int, dict[str, Any]],
    layers: list[int],
    split: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = out_dir / "prompt_attention_overlays"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for grade, case in representative_cases.items():
        volume = case["volume"]
        maps = case["maps"]  # (layers, prompts, 10, 10, 10), conditional mean-head maps
        d_mid, h_mid, w_mid = (size // 2 for size in volume.shape)
        patch_mid = (5, 5, 5)
        for layer_pos, layer_idx in enumerate(layers):
            fig, axes = plt.subplots(5, 3, figsize=(10, 14), constrained_layout=True)
            for col, title in enumerate(("Depth mid-plane", "Coronal mid-plane", "Sagittal mid-plane")):
                axes[0, col].set_title(title)
            for prompt_idx in range(5):
                grid = maps[layer_pos, prompt_idx].astype(np.float32)
                planes = [
                    (volume[d_mid], grid[patch_mid[0]], volume.shape[1:]),
                    (volume[:, h_mid, :], grid[:, patch_mid[1], :], (volume.shape[0], volume.shape[2])),
                    (volume[:, :, w_mid], grid[:, :, patch_mid[2]], (volume.shape[0], volume.shape[1])),
                ]
                for col, (mri_slice, map_slice, target_size) in enumerate(planes):
                    resized = F.interpolate(
                        torch.from_numpy(map_slice)[None, None],
                        size=target_size,
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0].numpy()
                    lo, hi = np.percentile(mri_slice, (1, 99))
                    display_mri = np.clip(
                        (mri_slice - lo) / max(float(hi - lo), 1e-8), 0, 1
                    )
                    axes[prompt_idx, col].imshow(display_mri, cmap="gray")
                    axes[prompt_idx, col].imshow(resized, cmap="turbo", alpha=0.48)
                    axes[prompt_idx, col].set_xticks([])
                    axes[prompt_idx, col].set_yticks([])
                    if col == 0:
                        axes[prompt_idx, col].set_ylabel(
                            f"Prompt {prompt_idx}\nassigned KL{prompt_idx}", fontsize=9
                        )
            fig.suptitle(
                f"True KL{grade} {split} case | block {layer_idx} | prompt-to-patch attention",
                fontsize=12,
            )
            fig.savefig(
                figure_dir / f"kl{grade}_block{layer_idx}_prompt_attention.png",
                dpi=180,
                bbox_inches="tight",
            )
            plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="defaults to run-dir/best_acc.pt; use the validation-selected checkpoint")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--max-per-class", type=int, default=20,
                        help="0 means all cases in split; test analysis requires 0")
    parser.add_argument(
        "--sampling-seed", type=int, default=42,
        help="fixed validation-patient sampling seed; keep identical across model seeds",
    )
    parser.add_argument("--attention-layers", default="0,6,12,18,23")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="evaluation workers; R1 evaluation transform is deterministic")
    parser.add_argument("--eval-batch-size", type=int, default=1,
                        help="evaluation batch size; batch 1 preserves the original analysis behavior")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    checkpoint_path = (args.checkpoint or (run_dir / "best_acc.pt")).resolve()
    meta_path = run_dir / "meta.json"
    for path in (meta_path, checkpoint_path, args.csv, args.data_root, args.pretrained):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.max_per_class < 0:
        raise ValueError("--max-per-class must be >= 0")
    if args.split == "test" and args.max_per_class != 0:
        raise ValueError("test-split analysis must use all cases: pass --max-per-class 0")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be >= 0")
    if args.eval_batch_size < 1:
        raise ValueError("--eval-batch-size must be >= 1")
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model_kwargs = dict(meta.get("model_kwargs", {}))
    if model_kwargs.get("prompt_mode") != "davpt" or int(model_kwargs.get("num_prompts", 0)) != 5:
        raise ValueError("expected a five-prompt DA-VPT checkpoint")
    if model_kwargs.get("prompt_head_mode", "cls") != "cls":
        raise ValueError("this analysis is scoped to the B2 CLS-only head")
    config = Config(
        csv_path=str(args.csv.resolve()),
        data_root=str(args.data_root.resolve()),
        data_pipeline="ijepa_r1",
        pretrained_path=str(args.pretrained.resolve()),
        out_dir=str(args.out_dir.resolve()),
        mode="ordinal",
        seed=int(meta.get("config", {}).get("seed", 42)),
        model_kwargs=model_kwargs,
    )
    model = build_model(config)
    model, checkpoint = load_checkpoint(model, str(checkpoint_path), device="cpu", strict=True, verbose=True)
    model.eval()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    model.to(device)

    layer_ids = sorted({int(value.strip()) for value in args.attention_layers.split(",") if value.strip()})
    if not layer_ids or any(idx < 0 or idx >= model.depth for idx in layer_ids):
        raise ValueError(f"attention layer ids must be in [0,{model.depth - 1}]")
    frame = choose_split_frame(
        args.csv, args.split, args.max_per_class, args.sampling_seed
    )
    _, eval_transform = build_transforms()
    dataset = CustomDataset(frame, str(args.data_root), eval_transform, mode="ordinal")
    loader = DataLoader(
        dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    interventions, similar_pair, prompt_similarity = make_interventions(model)
    if args.split == "test":
        # Full test includes the predeclared class-to-prompt comparison plus
        # the joint all-prompt ablation for a direct confusion-matrix view.
        interventions = [
            row for row in interventions
            if row["name"] == "baseline"
            or row["name"].startswith("remove_prompt_")
            or row["name"] == "remove_all_prompts"
        ]
    attention_state = install_key_value_ablation(model)

    labels = frame["kl_grade"].to_numpy(dtype=np.int64)
    case_ids = frame["mri_path"].astype(str).to_numpy()
    logits_by_condition: dict[str, list[np.ndarray]] = {
        row["name"]: [] for row in interventions
    }
    sample_features = []
    prompt_queries = None
    attention_maps = []
    attention_masses = []
    entropy_rows = []
    representative_cases: dict[int, dict[str, Any]] = {}
    baseline_hooks = []
    qkv_cache: dict[int, torch.Tensor] = {}

    case_offset = 0
    for batch_index, (images, _) in enumerate(loader):
        images = images.to(device=device, dtype=torch.float32, non_blocking=device.type == "cuda")
        batch_count = int(images.shape[0])
        batch_labels = labels[case_offset:case_offset + batch_count]
        batch_case_ids = case_ids[case_offset:case_offset + batch_count]
        amp = bool(meta.get("config", {}).get("amp", False) and device.type == "cuda")
        attention_state["removed"] = []
        qkv_cache, baseline_hooks = capture_attention(model, layer_ids)
        try:
            with torch.inference_mode():
                if amp:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        baseline_logits = model(images)
                else:
                    baseline_logits = model(images)
            logits_by_condition["baseline"].append(baseline_logits.float().cpu().numpy())
            maps, masses, rows = prompt_patch_maps(model, qkv_cache, layer_ids)
            attention_maps.append(maps)
            attention_masses.append(masses)
            for row in rows:
                local_idx = int(row.pop("batch_index"))
                global_idx = case_offset + local_idx
                entropy_rows.append({
                    "case_index": global_idx,
                    "sample_id": batch_case_ids[local_idx],
                    **row,
                })
            for local_idx, grade_value in enumerate(batch_labels):
                grade = int(grade_value)
                if grade not in representative_cases:
                    representative_cases[grade] = {
                        "volume": images[local_idx, 0].detach().float().cpu().numpy(),
                        "maps": maps[local_idx],
                        "sample_id": batch_case_ids[local_idx],
                    }
            if not model._ml_cache:
                raise RuntimeError(f"B2 ML feature cache was empty during {args.split} inference")
            query, token_features = model._ml_cache[-1]
            prompt_queries = query.detach().float().cpu() if prompt_queries is None else prompt_queries
            sample_features.extend(
                token_features[:, 1:].mean(dim=1).detach().float().cpu().unbind(dim=0)
            )
        finally:
            for hook in baseline_hooks:
                hook.remove()

        for condition in interventions[1:]:
            attention_state["removed"] = condition["removed"]
            with torch.inference_mode():
                if amp:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        condition_logits = model(images)
                else:
                    condition_logits = model(images)
            logits_by_condition[condition["name"]].append(
                condition_logits.float().cpu().numpy()
            )
        case_offset += batch_count
        if (batch_index + 1) % 10 == 0 or batch_index + 1 == len(loader):
            print(f"processed {args.split} cases {case_offset}/{len(frame)}", flush=True)

    if case_offset != len(frame):
        raise RuntimeError(f"processed {case_offset} cases but expected {len(frame)}")

    attention_state["removed"] = []
    logits_arrays = {name: np.concatenate(values, axis=0) for name, values in logits_by_condition.items()}
    base_logits = logits_arrays["baseline"]
    base_probs = torch.as_tensor(base_logits).softmax(dim=-1).numpy()
    base_pred = base_probs.argmax(axis=1)
    base_margin = np.array([
        row[label] - np.max(np.delete(row, label)) for row, label in zip(base_logits, labels)
    ])
    summary_rows = []
    sample_rows = []
    class_ablation_rows = []
    for intervention in interventions:
        name = intervention["name"]
        logits = logits_arrays[name]
        probabilities = torch.as_tensor(logits).softmax(dim=-1).numpy()
        predictions = probabilities.argmax(axis=1)
        metrics = metrics_document(labels, logits)
        margin = np.array([
            row[label] - np.max(np.delete(row, label)) for row, label in zip(logits, labels)
        ])
        delta_accuracy = (predictions == labels).astype(np.float32) - (base_pred == labels).astype(np.float32)
        delta_margin = margin - base_margin
        accuracy_ci = bootstrap_delta(delta_accuracy, config.seed)
        margin_ci = bootstrap_delta(delta_margin, config.seed + 2)
        if name.startswith("remove_prompt_"):
            removed_prompt = int(name.rsplit("_", 1)[-1])
            for grade in range(model.num_prompts):
                selected = labels == grade
                class_delta_accuracy = delta_accuracy[selected]
                class_delta_margin = delta_margin[selected]
                acc_ci = bootstrap_delta(class_delta_accuracy, config.seed + 10 + grade)
                margin_ci = bootstrap_delta(class_delta_margin, config.seed + 20 + grade)
                class_ablation_rows.append({
                    "removed_prompt_id": removed_prompt,
                    "assigned_kl": removed_prompt,
                    "true_kl": grade,
                    "n_cases": int(selected.sum()),
                    "baseline_accuracy": float((base_pred[selected] == labels[selected]).mean()),
                    "ablated_accuracy": float((predictions[selected] == labels[selected]).mean()),
                    "delta_accuracy": float(class_delta_accuracy.mean()),
                    "delta_accuracy_ci95_low": acc_ci["ci95_low"],
                    "delta_accuracy_ci95_high": acc_ci["ci95_high"],
                    "mean_true_margin_delta": float(class_delta_margin.mean()),
                    "margin_delta_ci95_low": margin_ci["ci95_low"],
                    "margin_delta_ci95_high": margin_ci["ci95_high"],
                    "prediction_flip_fraction": float(np.mean(predictions[selected] != base_pred[selected])),
                })
        summary_rows.append({
            "condition": name,
            "removed_prompt_ids": ",".join(map(str, intervention["removed"])),
            "accuracy": float(metrics["accuracy"]),
            "delta_accuracy_vs_baseline": float(delta_accuracy.mean()),
            "delta_accuracy_ci95_low": accuracy_ci["ci95_low"],
            "delta_accuracy_ci95_high": accuracy_ci["ci95_high"],
            "qwk": float(metrics["kappa"]),
            "macro_f1": float(metrics["f1_macro"]),
            "macro_auc": float(metrics.get("auc_macro", float("nan"))),
            "mean_true_class_margin": float(margin.mean()),
            "delta_margin_vs_baseline": float(delta_margin.mean()),
            "delta_margin_ci95_low": margin_ci["ci95_low"],
            "delta_margin_ci95_high": margin_ci["ci95_high"],
            "prediction_flip_fraction_vs_baseline": float(np.mean(predictions != base_pred)),
            "per_class_recall": json.dumps(metrics["per_class_metrics"], sort_keys=True),
            "confusion_matrix": json.dumps(metrics["confusion_matrix"]),
        })
        for idx, sample_id in enumerate(case_ids):
            sample_rows.append({
                "condition": name,
                "sample_id": sample_id,
                "true_kl": int(labels[idx]),
                "prediction": int(predictions[idx]),
                "correct": int(predictions[idx] == labels[idx]),
                "true_class_margin": float(margin[idx]),
                **{f"prob_kl{grade}": float(probabilities[idx, grade]) for grade in range(5)},
            })

    features = torch.stack(sample_features)
    queries = prompt_queries.float()
    normalized_queries = torch.nn.functional.normalize(queries, dim=-1)
    normalized_features = torch.nn.functional.normalize(features, dim=-1)
    similarities = normalized_queries @ normalized_features.T
    prompt_class_relation_rows = []
    for prompt_idx in range(model.num_prompts):
        prompt_score = similarities[prompt_idx].numpy()
        is_assigned_class = labels == prompt_idx
        positive_scores = prompt_score[is_assigned_class]
        negative_scores = prompt_score[~is_assigned_class]
        score_delta = bootstrap_difference(
            positive_scores, negative_scores, config.seed + 100 + prompt_idx
        )
        prompt_class_relation_rows.append({
            "prompt_id": prompt_idx,
            "assigned_kl": prompt_idx,
            "n_assigned_class": int(is_assigned_class.sum()),
            "n_other_classes": int((~is_assigned_class).sum()),
            "mean_cosine_assigned_class": float(positive_scores.mean()),
            "mean_cosine_other_classes": float(negative_scores.mean()),
            "assigned_minus_other_cosine": score_delta["mean"],
            "assigned_minus_other_ci95_low": score_delta["ci95_low"],
            "assigned_minus_other_ci95_high": score_delta["ci95_high"],
            "one_vs_rest_auroc": float(roc_auc_score(is_assigned_class, prompt_score)),
            "one_vs_rest_average_precision": float(average_precision_score(is_assigned_class, prompt_score)),
        })

    prompt_scores_by_case = similarities.T.numpy()
    prompt_score_prediction = prompt_scores_by_case.argmax(axis=1)
    assigned_prompt_score = prompt_scores_by_case[np.arange(len(labels)), labels]
    other_prompt_scores = prompt_scores_by_case.copy()
    other_prompt_scores[np.arange(len(labels)), labels] = -np.inf
    hardest_other_prompt = other_prompt_scores.argmax(axis=1)
    hardest_other_score = other_prompt_scores[np.arange(len(labels)), hardest_other_prompt]
    relation_cases = pd.DataFrame({
        "sample_id": case_ids,
        "true_kl": labels,
        "prompt_similarity_argmax": prompt_score_prediction,
        "prompt_similarity_correct": (prompt_score_prediction == labels).astype(np.int8),
        "assigned_prompt_cosine": assigned_prompt_score,
        "hardest_other_prompt_id": hardest_other_prompt,
        "hardest_other_prompt_cosine": hardest_other_score,
        "assigned_minus_hardest_other_cosine": assigned_prompt_score - hardest_other_score,
        **{f"prompt_{idx}_cosine": prompt_scores_by_case[:, idx] for idx in range(model.num_prompts)},
    })
    prompt_score_confusion = confusion_matrix(
        labels, prompt_score_prediction, labels=np.arange(model.num_prompts)
    )
    prompt_score_summary = {
        "split": args.split,
        "n_cases": int(len(labels)),
        "prompt_similarity_top1_accuracy": float(np.mean(prompt_score_prediction == labels)),
        "prompt_similarity_balanced_accuracy": float(balanced_accuracy_score(labels, prompt_score_prediction)),
        "prompt_similarity_confusion_matrix": json.dumps(prompt_score_confusion.tolist()),
    }
    relation_by_class_rows = []
    for grade in range(5):
        selected = labels == grade
        assigned_vs_other = relation_cases.loc[selected, "assigned_minus_hardest_other_cosine"].to_numpy()
        ci = bootstrap_delta(assigned_vs_other, config.seed + 200 + grade)
        relation_by_class_rows.append({
            "true_kl": grade,
            "n_cases": int(selected.sum()),
            "prompt_similarity_top1_recall": float(np.mean(prompt_score_prediction[selected] == grade)),
            "mean_assigned_minus_hardest_other_cosine": float(assigned_vs_other.mean()),
            "margin_ci95_low": ci["ci95_low"],
            "margin_ci95_high": ci["ci95_high"],
        })

    np.savez_compressed(
        args.out_dir / "prompt_embeddings_and_retrieval.npz",
        raw_prompts=model.raw_prompts.prompt.detach().float().cpu().numpy(),
        final_layer_proxy_queries=queries.numpy(),
        patient_patch_means=features.numpy(),
        prompt_to_patient_cosine=similarities.numpy(),
        prompt_pairwise_cosine=prompt_similarity.numpy(),
    )
    np.savez_compressed(
        args.out_dir / "prompt_patch_attention.npz",
        case_ids=case_ids.astype(str),
        layers=np.asarray(layer_ids, dtype=np.int64),
        conditional_mean_head=np.concatenate(attention_maps, axis=0),
        original_patch_attention_mass=np.concatenate(attention_masses, axis=0),
    )
    pd.DataFrame(summary_rows).to_csv(args.out_dir / "paired_prompt_ablation_summary.csv", index=False)
    pd.DataFrame(sample_rows).to_csv(args.out_dir / "paired_prompt_ablation_cases.csv", index=False)
    pd.DataFrame(class_ablation_rows).to_csv(args.out_dir / "prompt_ablation_by_true_class.csv", index=False)
    relation_cases.to_csv(args.out_dir / "prompt_class_relation_cases.csv", index=False)
    pd.DataFrame(prompt_class_relation_rows).to_csv(
        args.out_dir / "prompt_class_relation_by_prompt.csv", index=False
    )
    pd.DataFrame(relation_by_class_rows).to_csv(
        args.out_dir / "prompt_class_relation_by_true_class.csv", index=False
    )
    (args.out_dir / "prompt_similarity_classifier_summary.json").write_text(
        json.dumps(prompt_score_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(entropy_rows).to_csv(args.out_dir / "prompt_attention_concentration.csv", index=False)
    if args.split == "validation" or config.seed == 42:
        save_attention_figures(args.out_dir, representative_cases, layer_ids, args.split)
    metadata = {
        "analysis": "paired inference-only DA-VPT prompt explainability",
        "split": args.split,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "pretrained_sha256": sha256_file(args.pretrained),
        "csv_sha256": sha256_file(args.csv),
        "seed": int(config.seed),
        "sampling_seed": int(args.sampling_seed),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_partial_model_state": bool(checkpoint.get("partial_model_state", False)),
        "sample_count": int(len(frame)),
        "max_per_class": int(args.max_per_class),
        "evaluation_batch_size": int(args.eval_batch_size),
        "attention_layers": layer_ids,
        "prompt_count": int(model.num_prompts),
        "prompt_to_class_mapping": "identity for B2 (prompt index c assigned KL c)",
        "closest_prompt_pair_selected_from_layer_mean_raw_prompt_cosine": similar_pair,
        "ablation": "remove each prompt key/value column from every MHSA layer; no model retraining",
        "test_analysis_policy": "all test cases; validation-selected checkpoint fixed in advance; no threshold or checkpoint selection on test",
        "prompt_class_relation": "cosine similarities between each final-layer DA-VPT proxy query and each patient's mean patch feature; one-vs-rest AUROC/AP and argmax-prompt classification",
        "attention": "per-prompt query to image-patch softmax; saved maps are conditional over patch keys, with original patch mass saved separately",
        "interpretation_limit": "attention/retrieval are descriptive; inference ablation is conditional on this trained checkpoint and does not prove anatomical causality",
        "device": str(device),
        "num_workers": int(args.num_workers),
        "amp": bool(meta.get("config", {}).get("amp", False) and device.type == "cuda"),
    }
    (args.out_dir / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"analysis outputs: {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

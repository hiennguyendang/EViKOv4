"""Visualize + eval chi tiết cho 1 run EViKO-Conv (v4).

Đọc `meta.json` trong out_dir -> dựng lại đúng model -> nạp best.pt -> chạy test set ->
xuất artifact vào out_dir:
  - test_metrics.json      (acc/QWK/MAE/off1 + per-class report)      [ghi đè nếu đã có]
  - confusion_matrix.png   (ma trận nhầm lẫn 5 lớp)
  - reliability.png        (ECE / calibration, chỉ head softmax)
  - dense_W_pre.png / dense_W_post.png  (heatmap trọng số liên tầng W — DIỄN GIẢI cốt lõi)
  - predictions.csv        (mri_path,label,pred)

Chạy:  cd code && python -m eviko_conv.viz --out_dir /path/to/run [--csv ... --data_root ...]

KHÔNG train. Chỉ đọc weights có sẵn. Không phụ thuộc lõi dense (chỉ gọi API get_weight_matrix).
"""

import os
import json
import argparse
import numpy as np
import torch
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, classification_report

from .run_config import RunConfig
from .factory import build_eviko_model
from .data import build_loaders
from .engine import build_predict, compute_metrics
from .heads import corn_class_probs_from_logits


def _rebuild(meta, run_cfg):
    run_cfg.adapter_layers = meta.get("adapter_layers", "all")
    model, adapter_cfg = build_eviko_model(
        run_cfg, dp=meta["dp"], dense_mode=meta["dense_mode"], dense_mix=meta["dense_mix"],
        dense_W_init=meta.get("dense_W_init", "zeros"), use_adapter=meta.get("use_adapter", True),
        conv_mode=meta.get("conv_mode", "dilated"), conv_factorized=meta.get("conv_factorized", False),
        adapter_scale=meta.get("adapter_scale", 1.0),
        adapter_scale_learn=meta.get("adapter_scale_learn", False),
        adapter_in_ln=meta.get("adapter_in_ln", False),
        adapter_variant=meta.get("adapter_variant", "dense"), conv_extra=meta.get("conv_extra", "none"),
        use_vpt=meta.get("use_vpt", False), vpt_len=meta.get("vpt_len", 5),
        vpt_ctx=meta.get("vpt_ctx", "densebus"), vpt_pool=meta.get("vpt_pool", "attn"),
        vpt_dualbus_fusion=meta.get("vpt_dualbus_fusion", "concat_gated"),
        vpt_share_up=meta.get("vpt_share_up", True),
        vpt_mode=meta.get("vpt_mode", "context"),
        vpt_base_mode=meta.get("vpt_base_mode", "legacy"),
        prompt_head_mode=meta.get("prompt_head_mode", "cls"),
        vpt_generator=meta.get("vpt_generator", "pool"),
        vpt_update=meta.get("vpt_update", "base"),
        viapt_mode=meta.get("viapt_mode", "off"),
        viapt_generator_arch=meta.get("viapt_generator_arch", "conv3d"),
        viapt_memory=meta.get("viapt_memory", "none"),
        viapt_pca_dim=meta.get("viapt_pca_dim", 128),
        viapt_sample_mode=meta.get("viapt_sample_mode", "fixed"),
        viapt_kl_beta=meta.get("viapt_kl_beta", 0.0),
        viapt_instance_prompts=meta.get("viapt_instance_prompts", 3),
        viapt_update=meta.get("viapt_update", "base"),
        viapt_phase_schedule=meta.get("viapt_phase_schedule", "one_phase"),
        viapt_phase1_end=meta.get("viapt_phase1_end", 10),
        viapt_phase2_end=meta.get("viapt_phase2_end", 20),
        viapt_da_schedule=meta.get("viapt_da_schedule", "off"),
        viapt_da_warmup_end=meta.get("viapt_da_warmup_end", 10),
        use_ml=meta.get("use_ml", False), ml_beta=meta.get("ml_beta", 0.1),
        ml_lambda=meta.get("ml_lambda", 0.1), ml_layers=meta.get("ml_layers", "deep_quarter"),
        ml_margin=meta.get("ml_margin", 0.1), ml_alpha=meta.get("ml_alpha", 32.0),
        ml_feat=meta.get("ml_feat", "attn"), ml_proxy=meta.get("ml_proxy", "auto"),
        guided_prompts=meta.get("guided_prompts"), ml_pool=meta.get("ml_pool", "tokens"),
        use_lora=meta.get("use_lora", False), lora_rank=meta.get("lora_rank", 4),
        lora_alpha=meta.get("lora_alpha", 8.0),
        lora_targets=tuple(meta.get("lora_targets", "q,v").split(",")))
    return model, adapter_cfg


@torch.no_grad()
def _infer(model, loader, run_cfg, device):
    predict_fn = build_predict(run_cfg)
    model.eval()
    preds, labels, probs = [], [], []
    for x, y in loader:
        logits = model(x.to(device))
        preds.extend(predict_fn(logits).cpu().numpy())
        labels.extend(y.numpy())
        class_probs = (corn_class_probs_from_logits(logits.float())
                       if run_cfg.head_type == "corn"
                       else torch.softmax(logits.float(), dim=1))
        probs.extend(class_probs.cpu().numpy())
    return np.array(preds), np.array(labels), (np.array(probs) if probs else None)


def plot_confusion(cm, path, num_classes):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(num_classes)); ax.set_yticks(range(num_classes))
    ax.set_xlabel("Predicted KL"); ax.set_ylabel("True KL")
    ax.set_title("Confusion matrix (test)")
    thr = cm.max() / 2 if cm.max() > 0 else 0.5
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thr else "black", fontsize=9)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_reliability(probs, labels, path, n_bins=10):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    xs, ys, ece = [], [], 0.0
    for b in range(n_bins):
        m = (conf > bins[b]) & (conf <= bins[b + 1])
        if m.sum() == 0:
            continue
        acc_b, conf_b = correct[m].mean(), conf[m].mean()
        xs.append(conf_b); ys.append(acc_b)
        ece += (m.sum() / len(conf)) * abs(acc_b - conf_b)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect")
    ax.plot(xs, ys, "o-", label=f"model (ECE={ece:.3f})")
    ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
    ax.set_title("Reliability diagram"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return float(ece)


def plot_W(W, path, title):
    """W: tensor/ndarray (L,L) softmax theo hàng, NaN ở ô không hợp lệ (tam giác trên + hàng 0)."""
    W = np.asarray(W, dtype=float)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    masked = np.ma.masked_invalid(W)
    cmap = plt.cm.viridis.copy(); cmap.set_bad("lightgray")
    im = ax.imshow(masked, cmap=cmap, aspect="auto")
    ax.set_xlabel("source layer j"); ax.set_ylabel("target layer ℓ")
    ax.set_title(title)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser("EViKO-Conv v4 viz/eval")
    ap.add_argument("--out_dir", required=True, help="thư mục run (chứa meta.json + best.pt)")
    ap.add_argument("--csv_path", default=None)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--ckpt", default="best.pt")
    args = ap.parse_args()

    meta_path = os.path.join(args.out_dir, "meta.json")
    assert os.path.exists(meta_path), f"thiếu {meta_path} — chạy train trước"
    meta = json.load(open(meta_path))

    run_cfg = RunConfig(backbone=meta["backbone"], head_type=meta["head_type"],
                        loss_type=meta["loss_type"], pool=meta["pool"],
                        num_classes=meta["num_classes"], out_dir=args.out_dir)
    run_cfg.pretrained_path = meta.get("pretrained_path")
    run_cfg.use_adapter = meta.get("use_adapter", True)
    if args.csv_path: run_cfg.csv_path = args.csv_path
    if args.data_root: run_cfg.data_root = args.data_root
    run_cfg.validate()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = _rebuild(meta, run_cfg)
    ckpt = torch.load(os.path.join(args.out_dir, args.ckpt), map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)   # trainable-only hoặc full (cũ)
    model.load_viapt_state_dict(ckpt.get("viapt_state_dict"))
    if hasattr(model, "set_viapt_epoch"):
        model.set_viapt_epoch(int(ckpt.get("epoch", -1)) + 1)
    model = model.to(device)

    df = pd.read_csv(run_cfg.csv_path)
    _, _, test_loader, parts = build_loaders(df, run_cfg)

    preds, labels, probs = _infer(model, test_loader, run_cfg, device)
    m = compute_metrics(preds, labels, probs)
    nc = run_cfg.num_classes
    cm = confusion_matrix(labels, preds, labels=list(range(nc)))
    report = classification_report(labels, preds, labels=list(range(nc)),
                                   output_dict=True, zero_division=0)

    plot_confusion(cm, os.path.join(args.out_dir, "confusion_matrix.png"), nc)
    ece = None
    if probs is not None:
        ece = plot_reliability(probs, labels, os.path.join(args.out_dir, "reliability.png"))

    # W-heatmap — chỉ khi có adapter + weighted_sum full
    w_info = {}
    if run_cfg.use_adapter and meta["dense_mix"] == "weighted_sum" and meta["dense_mode"] == "full":
        for name, branch in [("pre", model.pre), ("post", model.post)]:
            W = branch.get_weight_matrix()
            if W is not None:
                plot_W(W, os.path.join(args.out_dir, f"dense_W_{name}.png"),
                       f"DenseBus W ({name}) — softmax row")
                w_info[name] = "saved"
    else:
        w_info["note"] = "W-heatmap bỏ qua (linear-probe hoặc dense!=full/weighted_sum)"

    # predictions.csv
    sub = df[df["subset"] == "test"].reset_index(drop=True)
    pred_df = pd.DataFrame({"mri_path": sub["mri_path"], "label": labels, "pred": preds})
    if probs is not None:
        for i in range(probs.shape[1]):
            pred_df[f"prob_{i}"] = probs[:, i]
    pred_df.to_csv(os.path.join(args.out_dir, "predictions.csv"), index=False)

    # GIỮ 2 best: eval riêng best_acc.pt + best_kappa.pt (nếu có) — không để viz ghi đè mất
    two_best = {}
    for tag, fn in [("test_best_acc", "best_acc.pt"), ("test_best_kappa", "best_kappa.pt")]:
        fp = os.path.join(args.out_dir, fn)
        if os.path.isfile(fp):
            ck2 = torch.load(fp, map_location=device)
            model.load_state_dict(ck2["model_state_dict"], strict=False)
            p2, l2, probs2 = _infer(model, test_loader, run_cfg, device)
            mm = compute_metrics(p2, l2, probs2)
            two_best[tag] = {k: float(v) for k, v in mm.items()}
            two_best[tag]["best_epoch"] = int(ck2.get("epoch", -1))

    out = {**{k: meta[k] for k in ("backbone", "head_type", "dense_mode", "use_adapter")},
           "test": {k: float(v) for k, v in m.items()}, **two_best,
           "ece": ece, "per_class": report, "W": w_info,
           "confusion_matrix": cm.tolist()}
    with open(os.path.join(args.out_dir, "test_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)

    print(f"[viz] acc {m['accuracy']*100:.2f}% | QWK {m['kappa']:.4f} | MAE {m['mae']:.3f} | "
          f"off1 {m['off_by_one']*100:.1f}%" + (f" | ECE {ece:.3f}" if ece is not None else ""))
    print(f"[viz] artifact -> {args.out_dir}: confusion_matrix.png, "
          f"{'reliability.png, ' if ece is not None else ''}"
          f"{'dense_W_*.png, ' if w_info.get('pre') else ''}predictions.csv, test_metrics.json")


if __name__ == "__main__":
    main()

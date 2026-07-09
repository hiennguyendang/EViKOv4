"""Entrypoint train EViKO-Conv (v4). Chạy:

    cd code && python -m eviko_conv.train --backbone vit_base --head softmax --loss focal

Giả định data trùng v3 (xem data.py). Flag ablation ánh xạ DenseAdapterCfg + RunConfig.

Sau train: nạp best.pt, eval test, và ghi 2 artifact vào out_dir:
  - meta.json          : mọi tham số run (để viz.py dựng lại model)
  - test_metrics.json  : metric test cuối (để run.sh gom bảng)
"""

import os
import json
import argparse
import torch
import pandas as pd

from .run_config import RunConfig
from .factory import build_eviko_model
from .data import build_loaders
from .engine import seed_everything, train, evaluate


def main():
    ap = argparse.ArgumentParser("EViKO-Conv v4 trainer")
    ap.add_argument("--backbone", default="vit_base",
                    help="vit_base|vit_small|vit_large|vit_3dino")
    ap.add_argument("--head", dest="head_type", default="softmax", choices=["softmax", "corn"])
    ap.add_argument("--loss", dest="loss_type", default="focal",
                    choices=["focal", "ce", "ordinal_ce", "corn"])
    ap.add_argument("--dense_mode", default="full", choices=["none", "adjacent", "full"])
    ap.add_argument("--dense_mix", default="weighted_sum", choices=["weighted_sum", "concat"])
    ap.add_argument("--dense_W_init", default="zeros", choices=["zeros", "favor_adjacent"])
    ap.add_argument("--dp", type=int, default=16)
    ap.add_argument("--pool", default="cls", choices=["cls", "mean"])
    ap.add_argument("--no_adapter", action="store_true",
                    help="LINEAR PROBE: bỏ DenseBranch, chỉ backbone frozen + head (baseline sàn)")
    # ---- Tier-1 adapter upgrades (mặc định = hành vi cũ) ----
    ap.add_argument("--conv_mode", default="dilated", choices=["dilated", "multikernel"],
                    help="E4: multikernel = depthwise 3/5/7 (Mona)")
    ap.add_argument("--conv_factorized", action="store_true",
                    help="E5: tách kxkxk -> 1xkxk + kx1x1 (hợp MRI anisotropic)")
    ap.add_argument("--adapter_scale", type=float, default=1.0, help="E1: scaling factor s (ConvPass)")
    ap.add_argument("--adapter_scale_learn", action="store_true", help="E1: s học được")
    ap.add_argument("--adapter_in_ln", action="store_true", help="E2: Mona scaled-LayerNorm input")
    ap.add_argument("--adapter_layers", default="all", choices=["all", "deep_half", "shallow_half"],
                    help="E6: đặt adapter ở tập layer nào")
    # ---- train hyperparams ----
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--train_bs", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max_lr", type=float, default=None)
    ap.add_argument("--weight_decay", type=float, default=None,
                    help=">0 -> AdamW (chống overfit, gợi ý 0.05)")
    ap.add_argument("--head_dropout", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--early_stop_metric", default=None, choices=["accuracy", "kappa"])
    # ---- paths ----
    ap.add_argument("--csv_path", default=None)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--pretrained_path", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--no_pretrained", action="store_true", help="bỏ nạp pretrained (smoke-test)")
    args = ap.parse_args()

    run_cfg = RunConfig(backbone=args.backbone, head_type=args.head_type, loss_type=args.loss_type,
                        epochs=args.epochs, train_bs=args.train_bs, num_workers=args.num_workers,
                        pool=args.pool)
    run_cfg.use_adapter = not args.no_adapter
    run_cfg.adapter_layers = args.adapter_layers
    if args.csv_path: run_cfg.csv_path = args.csv_path
    if args.data_root: run_cfg.data_root = args.data_root
    if args.pretrained_path: run_cfg.pretrained_path = args.pretrained_path
    if args.out_dir: run_cfg.out_dir = args.out_dir
    if args.no_pretrained: run_cfg.pretrained_path = None
    if args.lr is not None: run_cfg.lr = args.lr
    if args.max_lr is not None: run_cfg.max_lr = args.max_lr
    if args.weight_decay is not None: run_cfg.weight_decay = args.weight_decay
    if args.head_dropout is not None: run_cfg.head_dropout = args.head_dropout
    if args.seed is not None: run_cfg.seed = args.seed
    if args.early_stop_metric is not None: run_cfg.early_stop_metric = args.early_stop_metric
    run_cfg.validate()
    os.makedirs(run_cfg.out_dir, exist_ok=True)

    seed_everything(run_cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, adapter_cfg = build_eviko_model(run_cfg, dp=args.dp,
                                           dense_mode=args.dense_mode, dense_mix=args.dense_mix,
                                           dense_W_init=args.dense_W_init,
                                           use_adapter=run_cfg.use_adapter,
                                           conv_mode=args.conv_mode, conv_factorized=args.conv_factorized,
                                           adapter_scale=args.adapter_scale,
                                           adapter_scale_learn=args.adapter_scale_learn,
                                           adapter_in_ln=args.adapter_in_ln)
    model = model.to(device)
    mode_str = "LINEAR-PROBE" if not run_cfg.use_adapter else f"{adapter_cfg.dense_mode}/{adapter_cfg.dense_mix}"
    print(f"device={device} | backbone={run_cfg.backbone} | head={run_cfg.head_type} loss={run_cfg.loss_type} "
          f"| dense={mode_str} dp={adapter_cfg.dp} dim={adapter_cfg.dim} depth={adapter_cfg.depth} "
          f"| wd={run_cfg.weight_decay} drop={run_cfg.head_dropout} pool={run_cfg.pool} "
          f"es={run_cfg.early_stop_metric}")
    tr, tot = model.count_trainable()
    print(f"trainable {tr:,} / total {tot:,} ({100*tr/tot:.2f}%)")

    # meta để viz.py dựng lại đúng model
    meta = {
        "backbone": run_cfg.backbone, "head_type": run_cfg.head_type, "loss_type": run_cfg.loss_type,
        "pool": run_cfg.pool, "use_adapter": run_cfg.use_adapter,
        "dp": args.dp, "dense_mode": args.dense_mode, "dense_mix": args.dense_mix,
        "dense_W_init": args.dense_W_init, "dim": adapter_cfg.dim, "depth": adapter_cfg.depth,
        "pretrained_path": run_cfg.pretrained_path, "num_classes": run_cfg.num_classes,
        "trainable": tr, "total": tot, "seed": run_cfg.seed,
        "weight_decay": run_cfg.weight_decay, "head_dropout": run_cfg.head_dropout,
        "early_stop_metric": run_cfg.early_stop_metric,
        "conv_mode": args.conv_mode, "conv_factorized": args.conv_factorized,
        "adapter_scale": args.adapter_scale, "adapter_scale_learn": args.adapter_scale_learn,
        "adapter_in_ln": args.adapter_in_ln, "adapter_layers": args.adapter_layers,
    }
    with open(os.path.join(run_cfg.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    df = pd.read_csv(run_cfg.csv_path)
    train_loader, val_loader, test_loader, _ = build_loaders(df, run_cfg)

    best_path = train(model, train_loader, val_loader, run_cfg, device)
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_m = evaluate(model, test_loader, run_cfg, device)

    out = {**meta, "test": {k: float(v) for k, v in test_m.items()},
           "best_epoch": int(ckpt.get("epoch", -1))}
    with open(os.path.join(run_cfg.out_dir, "test_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"[artifact] test_metrics.json + meta.json -> {run_cfg.out_dir}")


if __name__ == "__main__":
    main()

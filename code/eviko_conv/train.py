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
from dense_weight_artifact import capture_dense_weight_scalars, write_dense_weight_scalars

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
    # ---- v4.x upgrades (Tier-2/3 + VPT) — mặc định = hành vi cũ ----
    ap.add_argument("--adapter_variant", default="dense", choices=["dense", "arc"],
                    help="v4.1/M1 ARC: chia sẻ down/up + coeff per-layer")
    ap.add_argument("--conv_extra", default="none", choices=["none", "triplane", "freqgate"],
                    help="v4.3 triplane / v4.4 freqgate: nhánh song song trong adapter")
    ap.add_argument("--use_vpt", action="store_true", help="v4.5 Context-Aware VPT")
    ap.add_argument("--vpt_len", type=int, default=5, help="số prompt-token M/layer")
    ap.add_argument(
        "--vpt_ctx",
        default="densebus",
        choices=["densebus", "prebus", "postbus", "dualbus_gated", "local", "both"],
        help=("densebus/prebus=pre-channel history; postbus=previous post-spatial history; "
              "dualbus_gated=gated pre/post histories; both=legacy pre-local+pre-bus"),
    )
    ap.add_argument("--vpt_pool", default="attn", choices=["attn", "mean"])
    ap.add_argument("--vpt_dualbus_fusion", default="concat_gated", choices=["concat_gated", "true_mix"],
                    help="dualbus only: legacy scaled concat or identifiable pre/post convex mixture")
    ap.add_argument("--vpt_base_mode", default="legacy", choices=["legacy", "no_base", "semantic"],
                    help="no_base: P=U(W_gen(context)); semantic: direct D-space DA-VPT base + delta")
    ap.add_argument("--prompt_head_mode", default="cls", choices=["cls", "concat"],
                    help="concat is [CLS; final prompts] -> classifier; G2 uses concat")
    ap.add_argument("--vpt_generator", default="pool", choices=["pool", "cross"])
    ap.add_argument("--vpt_update", default="base",
                    choices=["base", "scalar", "gru_no_replace", "gru_replace"])
    ap.add_argument("--no_vpt_share_up", action="store_true",
                    help="VPT dùng up-proj RIÊNG (không chia sẻ adapter)")
    ap.add_argument("--vpt_static", action="store_true",
                    help="đóng băng W_gen -> VPT tĩnh (ablation cô lập phần context-aware)")
    ap.add_argument("--viapt_mode", default="off",
                    choices=["off", "static", "c1", "c2", "c3", "c4", "c5", "c6", "current"],
                    help="ViaPT mode: faithful c1/c2/c3 or named EViKO hybrid c4/c5/c6")
    ap.add_argument("--viapt_generator_arch", default="conv3d", choices=["conv3d", "conv1d", "mlp"])
    ap.add_argument("--viapt_memory", default="none", choices=["none", "full_output", "generated_delta"])
    ap.add_argument("--viapt_pca_dim", type=int, default=128)
    ap.add_argument("--viapt_sample_mode", default="fixed", choices=["deterministic", "fixed", "random"])
    ap.add_argument("--viapt_kl_beta", type=float, default=0.0)
    ap.add_argument("--viapt_instance_prompts", type=int, default=3,
                    help="ViaPT lambda: image-conditioned prompts; total prompts remain --vpt_len")
    ap.add_argument("--viapt_update", default="base",
                    choices=["base", "scalar", "gru_no_replace", "gru_replace"])
    ap.add_argument("--viapt_phase_schedule", default="one_phase", choices=["one_phase", "e1", "e2"])
    ap.add_argument("--viapt_phase1_end", type=int, default=10)
    ap.add_argument("--viapt_phase2_end", type=int, default=20)
    ap.add_argument("--viapt_da_schedule", default="off", choices=["off", "always", "warmup"])
    ap.add_argument("--viapt_da_warmup_end", type=int, default=10)
    ap.add_argument("--viapt_max_pca_samples", type=int, default=2048)
    # ---- DA-VPT: raw VPT-Deep + metric loss (mặc định = hành vi cũ) ----
    ap.add_argument("--vpt_mode", default="context", choices=["context", "raw"],
                    help="context=generator từ bus (cũ); raw=VPT-Deep prompt học thẳng (DA-VPT)")
    ap.add_argument("--use_ml", action="store_true", help="bật metric loss L_ML (Proxy-Anchor)")
    ap.add_argument("--ml_proxy", default="auto", choices=["auto", "raw", "base"],
                    help="raw=raw prompt; base=U(P_base) của context-VPT; auto chọn theo vpt_mode")
    ap.add_argument("--ml_beta", type=float, default=0.1, help="Eq.5 β — trọng số L_ML(X,P)")
    ap.add_argument("--ml_lambda", type=float, default=0.1, help="Eq.5 λ — trọng số L_ML(P,x_cls)")
    ap.add_argument("--ml_layers", default="deep_quarter",
                    choices=["last1", "last3", "deep_quarter", "deep_third", "deep_half"])
    ap.add_argument("--guided_prompts", type=int, default=None,
                    help="số prompt được semantic ML-guided; tổng prompt vẫn là --vpt_len")
    ap.add_argument("--ml_pool", default="tokens", choices=["tokens", "mean"],
                    help="patch sample cho ML: toàn token hoặc mean post-attention")
    ap.add_argument("--ml_margin", type=float, default=0.1, help="δ Proxy-Anchor (default gốc 0.1)")
    ap.add_argument("--ml_alpha", type=float, default=32.0, help="α Proxy-Anchor (default gốc 32)")
    ap.add_argument("--ml_feat", default="attn", choices=["attn", "qk", "embed"],
                    help="attn=BẢN GỐC (Q(prompt) vs output sau MHSA); qk=Q vs K; embed=embed thô")
    ap.add_argument("--use_lora", action="store_true", help="v4.2/M4 LoRA trên Q/V MHSA frozen")
    ap.add_argument("--lora_rank", type=int, default=4)
    ap.add_argument("--lora_alpha", type=float, default=8.0)
    ap.add_argument("--lora_targets", default="q,v", help="csv trong {q,k,v}")
    ap.add_argument("--kshot", type=int, default=0, help="v4.x/A4 few-shot: K mẫu/lớp train (0=full)")
    # ---- train hyperparams ----
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--stop_after_epoch", type=int, default=0,
                    help="dừng sau E nhưng giữ horizon OneCycle theo --epochs")
    ap.add_argument("--train_bs", type=int, default=8, help="micro-batch thật nạp lên GPU")
    ap.add_argument("--eval_bs", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=1,
                    help="gradient accumulation; effective batch = train_bs * grad_accum")
    ap.add_argument("--amp", action="store_true",
                    help="mixed precision bfloat16 (H100). LƯU Ý: với 3dino AMP TỐN THÊM VRAM.")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--pct_start", type=float, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument(
        "--min_epochs_before_early_stop", type=int, default=None,
        help="do not early-stop before this one-based epoch, even if patience is exhausted",
    )
    ap.add_argument("--grad_clip", type=float, default=None)
    ap.add_argument("--focal_gamma", type=float, default=None)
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
    ap.add_argument("--resume", action="store_true",
                    help="tiếp tục từ last.pt trong out_dir nếu có (chống mất tiến độ khi bị kill)")
    ap.add_argument("--init_checkpoint", default="",
                    help="stage-2 init weights; does not restore optimizer/scheduler")
    ap.add_argument("--freeze_adapters_for_prompt", action="store_true",
                    help="train prompt+head only; requires --init_checkpoint")
    args = ap.parse_args()

    run_cfg = RunConfig(backbone=args.backbone, head_type=args.head_type, loss_type=args.loss_type,
                        epochs=args.epochs, train_bs=args.train_bs, eval_bs=args.eval_bs,
                        num_workers=args.num_workers,
                        pool=args.pool)
    run_cfg.use_adapter = not args.no_adapter
    run_cfg.adapter_layers = args.adapter_layers
    run_cfg.resume = args.resume
    run_cfg.stop_after_epoch = max(0, args.stop_after_epoch)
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
    run_cfg.kshot = args.kshot
    run_cfg.grad_accum = max(1, args.grad_accum)
    run_cfg.amp = args.amp
    if args.pct_start is not None: run_cfg.pct_start = args.pct_start
    if args.patience is not None: run_cfg.patience = args.patience
    if args.min_epochs_before_early_stop is not None:
        run_cfg.min_epochs_before_early_stop = args.min_epochs_before_early_stop
    if args.grad_clip is not None: run_cfg.grad_clip = args.grad_clip
    if args.focal_gamma is not None: run_cfg.focal_gamma = args.focal_gamma
    run_cfg.viapt_mode = args.viapt_mode
    run_cfg.viapt_generator_arch = args.viapt_generator_arch
    run_cfg.viapt_memory = args.viapt_memory
    run_cfg.viapt_pca_dim = args.viapt_pca_dim
    run_cfg.viapt_sample_mode = args.viapt_sample_mode
    run_cfg.viapt_kl_beta = args.viapt_kl_beta
    run_cfg.viapt_instance_prompts = args.viapt_instance_prompts
    run_cfg.viapt_update = args.viapt_update
    run_cfg.viapt_phase_schedule = args.viapt_phase_schedule
    run_cfg.viapt_phase1_end = args.viapt_phase1_end
    run_cfg.viapt_phase2_end = args.viapt_phase2_end
    run_cfg.viapt_da_schedule = args.viapt_da_schedule
    run_cfg.viapt_da_warmup_end = args.viapt_da_warmup_end
    run_cfg.viapt_max_pca_samples = args.viapt_max_pca_samples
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
                                           adapter_in_ln=args.adapter_in_ln,
                                           adapter_variant=args.adapter_variant, conv_extra=args.conv_extra,
                                           use_vpt=args.use_vpt, vpt_len=args.vpt_len, vpt_ctx=args.vpt_ctx,
                                           vpt_share_up=not args.no_vpt_share_up, vpt_pool=args.vpt_pool,
                                           vpt_dualbus_fusion=args.vpt_dualbus_fusion,
                                           vpt_mode=args.vpt_mode, vpt_base_mode=args.vpt_base_mode,
                                           prompt_head_mode=args.prompt_head_mode,
                                           vpt_generator=args.vpt_generator, vpt_update=args.vpt_update,
                                           viapt_mode=args.viapt_mode,
                                           viapt_generator_arch=args.viapt_generator_arch,
                                           viapt_memory=args.viapt_memory,
                                           viapt_pca_dim=args.viapt_pca_dim,
                                           viapt_sample_mode=args.viapt_sample_mode,
                                           viapt_kl_beta=args.viapt_kl_beta,
                                           viapt_instance_prompts=args.viapt_instance_prompts,
                                           viapt_update=args.viapt_update,
                                           viapt_phase_schedule=args.viapt_phase_schedule,
                                           viapt_phase1_end=args.viapt_phase1_end,
                                           viapt_phase2_end=args.viapt_phase2_end,
                                           viapt_da_schedule=args.viapt_da_schedule,
                                           viapt_da_warmup_end=args.viapt_da_warmup_end,
                                           use_ml=args.use_ml,
                                           ml_beta=args.ml_beta, ml_lambda=args.ml_lambda,
                                           ml_layers=args.ml_layers,
                                           ml_margin=args.ml_margin, ml_alpha=args.ml_alpha, ml_feat=args.ml_feat,
                                           ml_proxy=args.ml_proxy, guided_prompts=args.guided_prompts,
                                           ml_pool=args.ml_pool,
                                           use_lora=args.use_lora, lora_rank=args.lora_rank,
                                           lora_alpha=args.lora_alpha,
                                           lora_targets=tuple(args.lora_targets.split(",")))
    if args.use_vpt and args.vpt_static and args.vpt_mode == "context" and model.vpt_gen is not None:
        from .ext.vpt import freeze_context
        freeze_context(model.vpt_gen)   # đóng băng W_gen -> VPT tĩnh (chỉ P_base học)
    if args.vpt_base_mode == "no_base" and args.use_ml:
        raise ValueError("--vpt_base_mode no_base forbids --use_ml: no-base generator has no static proxy")
    if args.init_checkpoint:
        init_ckpt = torch.load(args.init_checkpoint, map_location="cpu")
        init_state = init_ckpt.get("model_state_dict", init_ckpt)
        missing, unexpected = model.load_state_dict(init_state, strict=False)
        model.load_viapt_state_dict(init_ckpt.get("viapt_state_dict"))
        print(f"stage-2 init={args.init_checkpoint} missing={len(missing)} unexpected={len(unexpected)}")
    if args.freeze_adapters_for_prompt:
        if not args.init_checkpoint:
            raise ValueError("--freeze_adapters_for_prompt requires --init_checkpoint")
        model.freeze_adapters_for_prompt_training()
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
        "train_bs": run_cfg.train_bs, "grad_accum": run_cfg.grad_accum,
        "eval_bs": run_cfg.eval_bs, "lr": run_cfg.lr, "max_lr": run_cfg.max_lr,
        "pct_start": run_cfg.pct_start, "patience": run_cfg.patience,
        "min_epochs_before_early_stop": run_cfg.min_epochs_before_early_stop,
        "grad_clip": run_cfg.grad_clip, "focal_gamma": run_cfg.focal_gamma,
        "epochs": run_cfg.epochs, "stop_after_epoch": run_cfg.stop_after_epoch,
        "effective_bs": run_cfg.train_bs * run_cfg.grad_accum,
        "amp": run_cfg.amp, "num_workers": run_cfg.num_workers,
        "weight_decay": run_cfg.weight_decay, "head_dropout": run_cfg.head_dropout,
        "early_stop_metric": run_cfg.early_stop_metric,
        "init_checkpoint": args.init_checkpoint,
        "freeze_adapters_for_prompt": args.freeze_adapters_for_prompt,
        "conv_mode": args.conv_mode, "conv_factorized": args.conv_factorized,
        "adapter_scale": args.adapter_scale, "adapter_scale_learn": args.adapter_scale_learn,
        "adapter_in_ln": args.adapter_in_ln, "adapter_layers": args.adapter_layers,
        # v4.x
        "adapter_variant": args.adapter_variant, "conv_extra": args.conv_extra,
        "use_vpt": args.use_vpt, "vpt_len": args.vpt_len, "vpt_ctx": args.vpt_ctx,
        "vpt_pool": args.vpt_pool, "vpt_share_up": not args.no_vpt_share_up,
        "vpt_dualbus_fusion": args.vpt_dualbus_fusion,
        "vpt_base_mode": args.vpt_base_mode, "prompt_head_mode": args.prompt_head_mode,
        "vpt_generator": args.vpt_generator, "vpt_update": args.vpt_update,
        "vpt_static": args.vpt_static, "vpt_mode": args.vpt_mode,
        "viapt_mode": args.viapt_mode, "viapt_generator_arch": args.viapt_generator_arch,
        "viapt_memory": args.viapt_memory, "viapt_pca_dim": args.viapt_pca_dim,
        "viapt_sample_mode": args.viapt_sample_mode, "viapt_kl_beta": args.viapt_kl_beta,
        "viapt_instance_prompts": args.viapt_instance_prompts,
        "viapt_pca_tail_init": "trunc_normal_std_0.02",
        "viapt_update": args.viapt_update, "viapt_phase_schedule": args.viapt_phase_schedule,
        "viapt_phase1_end": args.viapt_phase1_end, "viapt_phase2_end": args.viapt_phase2_end,
        "viapt_da_schedule": args.viapt_da_schedule, "viapt_da_warmup_end": args.viapt_da_warmup_end,
        "viapt_max_pca_samples": args.viapt_max_pca_samples,
        "use_ml": args.use_ml, "ml_beta": args.ml_beta, "ml_lambda": args.ml_lambda,
        "ml_layers": args.ml_layers, "ml_margin": args.ml_margin, "ml_alpha": args.ml_alpha,
        "ml_feat": args.ml_feat, "ml_proxy": model.ml_proxy,
        "guided_prompts": model.guided_prompts, "ml_pool": args.ml_pool,
        "use_lora": args.use_lora, "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha,
        "lora_targets": args.lora_targets, "kshot": args.kshot,
    }
    with open(os.path.join(run_cfg.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    df = pd.read_csv(run_cfg.csv_path)
    train_loader, val_loader, test_loader, _ = build_loaders(df, run_cfg)

    best_path = train(model, train_loader, val_loader, run_cfg, device)
    dense_weight_snapshots = {"last_train_state": capture_dense_weight_scalars(model)}

    def _eval_ckpt(fp, snapshot_name):
        ck = torch.load(fp, map_location=device)
        model.load_state_dict(ck["model_state_dict"], strict=False)   # trainable-only (backbone giữ pretrained)
        model.load_viapt_state_dict(ck.get("viapt_state_dict"))
        if hasattr(model, "set_viapt_epoch"):
            model.set_viapt_epoch(int(ck.get("epoch", -1)) + 1)
        dense_weight_snapshots[snapshot_name] = capture_dense_weight_scalars(model)
        m = evaluate(model, test_loader, run_cfg, device)
        return {k: float(v) for k, v in m.items()}, int(ck.get("epoch", -1))

    # best.pt = theo early_stop_metric -> "test" (giữ compat run.sh SUMMARY)
    test_m, best_ep = _eval_ckpt(best_path, "best")
    out = {**meta, "test": test_m, "best_epoch": best_ep}
    # GIỮ CẢ 2: eval riêng best_acc.pt + best_kappa.pt
    for tag, fname in [("test_best_acc", "best_acc.pt"), ("test_best_kappa", "best_kappa.pt")]:
        fp = os.path.join(run_cfg.out_dir, fname)
        if os.path.isfile(fp):
            tm, ep = _eval_ckpt(fp, tag.replace("test_", ""))
            tm["best_epoch"] = ep
            out[tag] = tm
            print(f"[{tag}] acc {tm['accuracy']*100:.2f}% | QWK {tm['kappa']:.4f} | "
                  f"MAE {tm['mae']:.3f} | off1 {tm['off_by_one']*100:.1f}% (E{ep+1})")
    write_dense_weight_scalars(
        os.path.join(run_cfg.out_dir, "dense_weight_scalars.json"), dense_weight_snapshots
    )
    # PGM — peak GPU memory của run (nvidia-smi bị MIG chặn quyền nên đo bằng torch).
    # reserved_gb = con số so được với cột "peak GPU memory" trong bảng paper.
    if torch.cuda.is_available():
        out["peak_vram"] = {
            "alloc_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
            "reserved_gb": torch.cuda.max_memory_reserved() / 1024 ** 3,
            "train_bs": run_cfg.train_bs, "grad_accum": run_cfg.grad_accum,
            "effective_bs": run_cfg.train_bs * run_cfg.grad_accum, "amp": run_cfg.amp,
        }
        print(f"[PGM] peak VRAM: {out['peak_vram']['reserved_gb']:.2f} GB reserved "
              f"({out['peak_vram']['alloc_gb']:.2f} alloc)")
    with open(os.path.join(run_cfg.out_dir, "test_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"[artifact] test_metrics.json (test/best_acc/best_kappa) + meta.json -> {run_cfg.out_dir}")


if __name__ == "__main__":
    main()

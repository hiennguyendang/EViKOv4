"""Train DenseTransformer baseline (ViT-B 3D + Unified Dense Adapter, PEFT).
Chạy từ thư mục baselines/:  python -m densetransformer.train ...

Ví dụ:
  python -m densetransformer.train --out_dir ../output/baselines/densetransformer --mode ordinal
"""

import os
import sys
import argparse

# cho phép import 'common' (baselines/) và 'src' (folder này)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # baselines/
sys.path.insert(0, _HERE)                     # densetransformer/

from common.config import add_common_args, config_from_args
from common.runner import run
from src.model import build_model


def main():
    p = argparse.ArgumentParser("densetransformer baseline")
    add_common_args(p)
    # ---- hyperparam riêng của DenseTransformer (default = giá trị thật notebook, ablation_id=11) ----
    p.add_argument("--adapter_mode", type=str, default="conv_only")
    p.add_argument("--pre_adapter_mode", type=str, default="conv_channel")
    p.add_argument("--post_adapter_mode", type=str, default="conv_spatial")
    p.add_argument("--conv_dim", type=int, default=16)
    p.add_argument("--window", type=int, default=12)
    p.add_argument("--dropout_adapter", type=float, default=0.3)
    p.add_argument("--dense_mix", default="concat", choices=["concat", "weighted_sum"])
    p.add_argument("--dense_token_scope", default="all", choices=["all", "patch"])
    p.add_argument("--down_style", default="legacy_two_stage",
                   choices=["legacy_two_stage", "single"])
    p.add_argument("--conv_style", default="single", choices=["single", "multiscale"])
    p.add_argument("--activation_style", default="legacy", choices=["legacy", "v4"])
    p.add_argument("--bus_tap", default="post_dropout",
                   choices=["post_dropout", "pre_dropout"])
    p.add_argument("--pos_embed_strategy", type=str, default="original",
                   choices=["original", "decomposed", "decomposed_adapted"])
    p.add_argument("--patch_embed_strategy", type=str, default="center_weighted",
                   choices=["replicate", "center_weighted", "adapted"])
    p.add_argument("--patch_rgb_reduce", default="sum", choices=["sum", "mean"])
    p.add_argument("--visual_prompt_strategy", type=str, default="none",
                   choices=["none", "depth", "full"])
    p.add_argument("--prompt_mode", default="none",
                   choices=["none", "davpt", "prebus_noshare"],
                   help="deep-prompt ablation added on the unchanged v3/DenseTransformer base")
    p.add_argument("--num_prompts", type=int, default=5)
    p.add_argument("--guided_prompts", type=int, default=None,
                   help="số prompt được semantic ML-guided; tổng prompt vẫn là --num_prompts")
    p.add_argument("--use_prompt_ml", action="store_true",
                   help="semantic Proxy-Anchor guidance trên các layer đã chọn")
    p.add_argument("--ml_beta", type=float, default=0.05)
    p.add_argument("--ml_lambda", type=float, default=0.05)
    p.add_argument("--ml_margin", type=float, default=0.1)
    p.add_argument("--ml_alpha", type=float, default=32.0)
    p.add_argument("--ml_pool", default="tokens", choices=["tokens", "mean"],
                   help="patch sample cho ML: toàn token hoặc mean post-attention")
    p.add_argument("--ml_layers", default="last1",
                   choices=["last1", "last3", "deep_quarter", "deep_third", "deep_half"],
                   help="các block áp dụng semantic ML")
    p.add_argument("--no_freeze_vit", action="store_true",
                   help="tắt freeze backbone ViT (mặc định freeze = PEFT)")
    p.add_argument("--measure_mem", action="store_true")
    p.add_argument("--head_type", default="softmax", choices=["softmax", "coral", "corn"])
    args = p.parse_args()

    cfg = config_from_args(
        args,
        adapter_mode=args.adapter_mode,
        pre_adapter_mode=args.pre_adapter_mode,
        post_adapter_mode=args.post_adapter_mode,
        conv_dim=args.conv_dim,
        window=args.window,
        dropout_adapter=args.dropout_adapter,
        dense_mix=args.dense_mix,
        dense_token_scope=args.dense_token_scope,
        down_style=args.down_style,
        conv_style=args.conv_style,
        activation_style=args.activation_style,
        bus_tap=args.bus_tap,
        pos_embed_strategy=args.pos_embed_strategy,
        patch_embed_strategy=args.patch_embed_strategy,
        patch_rgb_reduce=args.patch_rgb_reduce,
        visual_prompt_strategy=args.visual_prompt_strategy,
        prompt_mode=args.prompt_mode,
        num_prompts=args.num_prompts,
        guided_prompts=args.guided_prompts,
        use_prompt_ml=args.use_prompt_ml,
        ml_beta=args.ml_beta,
        ml_lambda=args.ml_lambda,
        ml_margin=args.ml_margin,
        ml_alpha=args.ml_alpha,
        ml_pool=args.ml_pool,
        ml_layers=args.ml_layers,
        freeze_vit=not args.no_freeze_vit,
        head_type=args.head_type,
    )
    if (args.head_type == "coral") != (args.loss_type == "coral"):
        p.error("--head_type coral must be paired with --loss coral")
    if (args.head_type == "corn") != (args.loss_type == "corn"):
        p.error("--head_type corn must be paired with --loss corn")
    if args.head_type == "softmax" and args.loss_type in {"coral", "corn"}:
        p.error("ordinal threshold losses require their matching head_type")
    run(build_model, cfg, "densetransformer", measure_mem=args.measure_mem)


if __name__ == "__main__":
    main()

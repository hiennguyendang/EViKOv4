"""Train the audited DenseTransformer-v3 adapter on native 3DINO ViT-L."""

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))

from common.config import add_common_args, config_from_args
from common.runner import run
from densetransformer_3dino.src.model import build_model


def main():
    parser = argparse.ArgumentParser("DenseTransformer-v3 native-3DINO backbone swap")
    add_common_args(parser)
    parser.add_argument("--conv_dim", type=int, default=16)
    parser.add_argument(
        "--window", type=int, default=0,
        help="0 preserves v3 full-history semantics by using the detected backbone depth",
    )
    parser.add_argument("--dropout_adapter", type=float, default=0.3)
    parser.add_argument("--dense_mix", choices=["concat", "weighted_sum"], default="concat")
    parser.add_argument("--prompt_mode", choices=["none", "davpt"], default="none")
    parser.add_argument("--num_prompts", type=int, default=5)
    parser.add_argument("--guided_prompts", type=int, default=None)
    parser.add_argument("--use_prompt_ml", action="store_true")
    parser.add_argument("--ml_beta", type=float, default=0.05)
    parser.add_argument("--ml_lambda", type=float, default=0.05)
    parser.add_argument("--ml_margin", type=float, default=0.1)
    parser.add_argument("--ml_alpha", type=float, default=32.0)
    parser.add_argument("--ml_pool", choices=["mean"], default="mean")
    parser.add_argument("--ml_last_n", type=int, default=1)
    parser.add_argument(
        "--task_grad_to_prompt", choices=["on", "off"], default="on",
        help="off removes focal gradients from raw prompts while preserving ML gradients",
    )
    parser.add_argument(
        "--last_prompt_to_head", choices=["on", "off"], default="off",
        help="mean [CLS; final prompt outputs] before the unchanged Linear(D,5) head",
    )
    args = parser.parse_args()
    cfg = config_from_args(
        args,
        conv_dim=args.conv_dim,
        window=args.window,
        dropout_adapter=args.dropout_adapter,
        adapter_core="v3_legacy_exact",
        dense_mix=args.dense_mix,
        dense_token_scope="all",
        down_style="legacy_two_stage",
        conv_style="single",
        activation_style="legacy",
        bus_tap="post_dropout",
        pre_adapter_mode="conv_channel",
        post_adapter_mode="conv_spatial",
        prompt_mode=args.prompt_mode,
        num_prompts=args.num_prompts,
        guided_prompts=args.guided_prompts,
        use_prompt_ml=args.use_prompt_ml,
        ml_beta=args.ml_beta,
        ml_lambda=args.ml_lambda,
        ml_margin=args.ml_margin,
        ml_alpha=args.ml_alpha,
        ml_pool=args.ml_pool,
        ml_last_n=args.ml_last_n,
        task_grad_to_prompt=args.task_grad_to_prompt == "on",
        last_prompt_to_head=args.last_prompt_to_head == "on",
    )
    if args.task_grad_to_prompt == "off" and not args.use_prompt_ml:
        parser.error("--task_grad_to_prompt off requires --use_prompt_ml")
    if args.last_prompt_to_head == "on" and args.prompt_mode == "none":
        parser.error("--last_prompt_to_head on requires --prompt_mode davpt")
    run(build_model, cfg, "densetransformer_3dino")


if __name__ == "__main__":
    main()

"""Train the agreed stage-level SuPreM Swin campaign model."""

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

from common.config import add_common_args, config_from_args
from common.runner import run
from denseswin2.src.stage_model import build_model


def main():
    parser = argparse.ArgumentParser("stage-level SuPreM Swin PEFT")
    add_common_args(parser)
    parser.add_argument("--dense_mix", choices=["concat", "weighted_sum"], default="concat")
    parser.add_argument("--conv_dim", type=int, default=8)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--dropout_adapter", type=float, default=0.3)
    parser.add_argument("--prompt_mode", choices=["none", "davpt", "dvpt"], default="none")
    parser.add_argument("--num_prompts", type=int, default=5)
    parser.add_argument("--guided_prompts", type=int, default=None)
    parser.add_argument("--use_prompt_ml", action="store_true")
    parser.add_argument("--ml_beta", type=float, default=0.05)
    parser.add_argument("--ml_lambda", type=float, default=0.05)
    parser.add_argument("--ml_margin", type=float, default=0.1)
    parser.add_argument("--ml_alpha", type=float, default=32.0)
    parser.add_argument("--task_grad_to_prompt", choices=["on", "off"], default="on")
    parser.add_argument("--validation_selected_only", action="store_true")
    args = parser.parse_args()
    if args.prompt_mode == "davpt" and not args.use_prompt_ml:
        parser.error("stage-level DA-VPT B2 requires --use_prompt_ml")
    if args.prompt_mode == "dvpt" and args.use_prompt_ml:
        parser.error("stage-level DVPT cannot use DA-VPT metric guidance")
    if args.prompt_mode == "davpt" and args.num_prompts != 5:
        parser.error("stage-level DA-VPT B2 uses five prompts")

    cfg = config_from_args(
        args,
        dense_mix=args.dense_mix,
        conv_dim=args.conv_dim,
        window=args.window,
        dropout_adapter=args.dropout_adapter,
        prompt_mode=args.prompt_mode,
        num_prompts=args.num_prompts,
        guided_prompts=args.guided_prompts,
        use_prompt_ml=args.use_prompt_ml,
        ml_beta=args.ml_beta,
        ml_lambda=args.ml_lambda,
        ml_margin=args.ml_margin,
        ml_alpha=args.ml_alpha,
        task_grad_to_prompt=args.task_grad_to_prompt == "on",
        validation_selected_only=True,
        stage_level=True,
    )
    run(build_model, cfg, "swin_stage_level", measure_mem=False)


if __name__ == "__main__":
    main()

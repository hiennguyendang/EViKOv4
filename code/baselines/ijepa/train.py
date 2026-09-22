"""Run one protocol-locked I-JEPA downstream queue entry."""

from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))

from common.config import add_common_args, config_from_args
from common.runner import run
from ijepa.src.model import build_model


def main() -> None:
    parser = argparse.ArgumentParser("I-JEPA target-encoder downstream classifier")
    add_common_args(parser)
    parser.set_defaults(
        data_pipeline="ijepa_r1",
        pretrained_path=os.environ.get(
            "EVK_IJEPA", "/network-volume/pretrained/mri_vit_base_R1_flip-3_ep300.pth.tar"
        )
    )
    parser.add_argument("--conv_dim", type=int, default=16)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--dropout_adapter", type=float, default=0.3)
    parser.add_argument(
        "--adapter_mode", choices=["densebus", "none"], default="densebus"
    )
    parser.add_argument(
        "--dense_mix", choices=["concat", "weighted_sum"], default="concat"
    )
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
        "--task_grad_to_prompt", choices=["on", "off"], default="on"
    )
    args = parser.parse_args()
    if args.use_prompt_ml and args.prompt_mode != "davpt":
        parser.error("--use_prompt_ml requires --prompt_mode davpt")
    if args.prompt_mode == "none" and args.guided_prompts is not None:
        parser.error("--guided_prompts requires --prompt_mode davpt")
    if args.dense_mix == "weighted_sum" and args.adapter_mode == "none":
        parser.error("--dense_mix weighted_sum requires --adapter_mode densebus")
    if args.task_grad_to_prompt == "off" and not args.use_prompt_ml:
        parser.error("--task_grad_to_prompt off requires --use_prompt_ml")

    cfg = config_from_args(
        args,
        conv_dim=args.conv_dim,
        window=args.window,
        dropout_adapter=args.dropout_adapter,
        adapter_mode=args.adapter_mode,
        dense_mix=args.dense_mix,
        # Keep the names explicit in every meta.json, even though I-JEPA's
        # architecture has no alternative checkpoint branch in this queue.
        ijepa_source_branch="target_encoder",
        ijepa_has_cls_token=False,
        ijepa_pool="mean_patch_tokens",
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
        davpt_cls_term="not_applicable_no_cls",
    )
    run(build_model, cfg, "ijepa")


if __name__ == "__main__":
    main()

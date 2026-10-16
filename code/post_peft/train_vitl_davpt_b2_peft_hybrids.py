"""Train ImageNet ViT-L feature PEFT + DA-VPT B2 hybrids under the R1 runner."""

from __future__ import annotations

import os
import sys
import argparse

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))

from common.config import add_common_args, config_from_args
from common.runner import run
from post_peft.vitl_davpt_b2_peft_hybrids import SUPPORTED_METHODS, build_model


def main():
    parser = argparse.ArgumentParser("ImageNet ViT-L PEFT + DA-VPT B2")
    add_common_args(parser)
    parser.add_argument("--hybrid_method", choices=SUPPORTED_METHODS, required=True)
    args = parser.parse_args()
    cfg = config_from_args(
        args,
        hybrid_method=args.hybrid_method,
        model_variant=f"vitl_{args.hybrid_method}_davpt_b2",
        prompt_mode="davpt",
        num_prompts=5,
        guided_prompts=5,
        use_prompt_ml=True,
        ml_beta=0.05,
        ml_lambda=0.05,
        ml_pool="mean",
        ml_last_n=1,
        task_grad_to_prompt=True,
        last_prompt_to_head=False,
    )
    run(build_model, cfg, f"vitl_{args.hybrid_method}_davpt_b2")


if __name__ == "__main__":
    main()

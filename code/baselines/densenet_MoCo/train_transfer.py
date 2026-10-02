"""Downstream transfer from a shared 3D CNN MoCo encoder."""

from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_BASELINES = os.path.dirname(_HERE)
sys.path.insert(0, _BASELINES)
sys.path.insert(0, _HERE)

from common.config import add_common_args, config_from_args
from common.runner import run
from densenet_MoCo.transfer import build_model


def main():
    parser = argparse.ArgumentParser("3D CNN MoCo transfer benchmark")
    add_common_args(parser)
    parser.add_argument(
        "--backbone",
        choices=("densenet121", "resnet18", "mobilenetv2", "efficientnet-b0", "efficientnet_b0"),
        default="densenet121",
    )
    parser.add_argument("--width_mult", type=float, default=1.0)
    parser.add_argument("--sample_size", type=int, default=224)
    parser.add_argument("--model_name", default="efficientnet-b0")
    args = parser.parse_args()
    backbone = args.backbone.replace("_", "-")
    if backbone == "densenet121":
        model_kwargs = {"backbone": backbone, "depth": 121}
    elif backbone == "resnet18":
        model_kwargs = {"backbone": backbone, "depth": 18}
    elif backbone == "mobilenetv2":
        model_kwargs = {
            "backbone": backbone,
            "width_mult": args.width_mult,
            "sample_size": args.sample_size,
        }
    else:
        model_kwargs = {"backbone": backbone, "model_name": args.model_name}
    cfg = config_from_args(args, **model_kwargs)
    run(build_model, cfg, f"{backbone}_moco_{cfg.transfer_mode}")


if __name__ == "__main__":
    main()

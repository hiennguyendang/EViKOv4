"""Train the PAdapter adaptation with the shared R1-compatible runner."""

from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_BASELINES = os.path.dirname(_HERE)
sys.path.insert(0, _BASELINES)
sys.path.insert(0, os.path.dirname(_BASELINES))

from common.config import add_common_args, config_from_args
from common.runner import run
from padapter.src.model import build_model


def main() -> None:
    parser = argparse.ArgumentParser("3DINO PAdapter PEFT")
    add_common_args(parser)
    parser.add_argument("--padapter_bottleneck", type=int, default=32)
    parser.add_argument("--padapter_dropout", type=float, default=0.0)
    args = parser.parse_args()

    cfg = config_from_args(
        args,
        padapter_bottleneck=args.padapter_bottleneck,
        padapter_dropout=args.padapter_dropout,
        validation_selected_only=True,
        padapter_cat_mode="x_p",
        padapter_learn_mode="add",
        padapter_location="p_a_m",
        padapter_sequence_length=1001,
        padapter_scalar="0.",
    )
    run(build_model, cfg, "3dino_padapter")


if __name__ == "__main__":
    main()

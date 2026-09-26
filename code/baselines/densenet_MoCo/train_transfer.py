"""Downstream transfer from a DenseNet MoCo encoder via the common runner."""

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
    parser = argparse.ArgumentParser("DenseNet MoCo transfer benchmark")
    add_common_args(parser)
    args = parser.parse_args()
    cfg = config_from_args(args, depth=121)
    run(build_model, cfg, f"densenet_moco_{cfg.transfer_mode}")


if __name__ == "__main__":
    main()

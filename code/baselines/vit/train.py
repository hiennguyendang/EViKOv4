"""Train ViT-B 3D baseline (full fine-tune). Chạy từ baselines/: python -m vit.train ..."""

import os
import sys
import argparse

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

from common.config import add_common_args, config_from_args
from common.runner import run
from src.model import build_model


def main():
    p = argparse.ArgumentParser("vit-b-3d baseline")
    add_common_args(p)
    p.add_argument("--dim", type=int, default=768)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--measure_mem", action="store_true")
    args = p.parse_args()
    cfg = config_from_args(args, dim=args.dim, depth=args.depth, heads=args.heads,
                           dropout=args.dropout, emb_dropout=args.dropout)
    run(build_model, cfg, "vit", measure_mem=args.measure_mem)


if __name__ == "__main__":
    main()

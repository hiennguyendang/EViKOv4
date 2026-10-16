"""Train DVPT 3D baseline (PEFT: freeze ViT, tune prompt + share_MLP + head).
Chạy từ thư mục baselines/:  python -m dvpt.train ...

Ví dụ:
  python -m dvpt.train --out_dir ../output/baselines/dvpt --mode ordinal --num_prompts 50
"""

import os
import sys
import argparse

# cho phép import 'common' (baselines/) và 'src' (folder này)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # baselines/
sys.path.insert(0, _HERE)                     # dvpt/

from common.config import add_common_args, config_from_args
from common.runner import run
from src.model import build_model


def main():
    p = argparse.ArgumentParser("dvpt-3d baseline")
    add_common_args(p)
    p.add_argument("--dim", type=int, default=768)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--mlp_dim", type=int, default=3072)
    p.add_argument("--num_prompts", type=int, default=50)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--measure_mem", action="store_true")
    args = p.parse_args()
    cfg = config_from_args(args, dim=args.dim, depth=args.depth, heads=args.heads,
                           mlp_dim=args.mlp_dim,
                           num_prompts=args.num_prompts,
                           dropout=args.dropout, emb_dropout=args.dropout)
    run(build_model, cfg, "dvpt", measure_mem=args.measure_mem)


if __name__ == "__main__":
    main()

"""Train SSF (Scaling & Shifting Features) 3D ViT-B PEFT baseline.
Chạy từ thư mục baselines/:  python -m ssf.train ...

Port từ code/ssf1.ipynb (bản hoàn chỉnh).

Ví dụ:
  python -m ssf.train --out_dir ../output/baselines/ssf --mode ordinal
"""

import os
import sys
import argparse

# cho phép import 'common' (baselines/) và 'src' (folder này)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # baselines/
sys.path.insert(0, _HERE)                     # ssf/

from common.config import add_common_args, config_from_args
from common.runner import run
from src.model import build_model


def main():
    p = argparse.ArgumentParser("ssf-3d-vit baseline")
    add_common_args(p)
    p.add_argument("--dim", type=int, default=768)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--mlp_dim", type=int, default=3072)
    p.add_argument("--measure_mem", action="store_true")
    args = p.parse_args()
    cfg = config_from_args(args, dim=args.dim, depth=args.depth, heads=args.heads,
                           mlp_dim=args.mlp_dim)
    run(build_model, cfg, "ssf", measure_mem=args.measure_mem)


if __name__ == "__main__":
    main()

"""Train EVP (Explicit Visual Prompting) 3D baseline. Chạy từ thư mục baselines/:  python -m evp.train ...

Ví dụ:
  python -m evp.train --out_dir ../output/baselines/evp --mode ordinal --scale_factor 4
"""

import os
import sys
import argparse

# cho phép import 'common' (baselines/) và 'src' (folder này)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # baselines/
sys.path.insert(0, _HERE)                     # evp/

from common.config import add_common_args, config_from_args
from common.runner import run
from src.model import build_model


def main():
    p = argparse.ArgumentParser("evp-3d baseline")
    add_common_args(p)
    p.add_argument("--dim", type=int, default=768)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--mlp_dim", type=int, default=3072)
    p.add_argument("--scale_factor", type=int, default=4)
    p.add_argument("--input_type", default="fft", choices=["fft", "laplacian", "all"])
    p.add_argument("--freq_nums", type=float, default=0.25)
    p.add_argument("--measure_mem", action="store_true")
    args = p.parse_args()
    cfg = config_from_args(args, dim=args.dim, depth=args.depth, heads=args.heads,
                           mlp_dim=args.mlp_dim, scale_factor=args.scale_factor,
                           input_type=args.input_type, freq_nums=args.freq_nums)
    run(build_model, cfg, "evp", measure_mem=args.measure_mem)


if __name__ == "__main__":
    main()

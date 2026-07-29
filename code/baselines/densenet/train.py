"""Train DenseNet-3D baseline. Chạy từ thư mục baselines/:  python -m densenet.train ...

Ví dụ:
  python -m densenet.train --out_dir ../output/baselines/densenet --mode ordinal --depth 121
"""

import os
import sys
import argparse

# cho phép import 'common' (baselines/) và 'src' (folder này)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # baselines/
sys.path.insert(0, _HERE)                     # densenet/

from common.config import add_common_args, config_from_args
from common.runner import run
from src.model import build_model


def main():
    p = argparse.ArgumentParser("densenet-3d baseline")
    add_common_args(p)
    p.add_argument("--depth", type=int, default=121, choices=[121, 169, 201, 264])
    p.add_argument("--measure_mem", action="store_true")
    args = p.parse_args()
    cfg = config_from_args(args, depth=args.depth)
    run(build_model, cfg, "densenet", measure_mem=args.measure_mem)


if __name__ == "__main__":
    main()

"""Train ResNet-3D baseline. Chạy từ thư mục baselines/:  python -m resnet18.train ...

Ví dụ:
  python -m resnet18.train --out_dir ../output/baselines/resnet18 --mode ordinal --depth 18
"""

import os
import sys
import argparse

# cho phép import 'common' (baselines/) và 'src' (folder này)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # baselines/
sys.path.insert(0, _HERE)                     # resnet18/

from common.config import add_common_args, config_from_args
from common.runner import run
from src.model import build_model


def main():
    p = argparse.ArgumentParser("resnet-3d baseline")
    add_common_args(p)
    p.add_argument("--depth", type=int, default=18, choices=[10, 18, 34, 50, 101, 152, 200])
    p.add_argument("--measure_mem", action="store_true")
    args = p.parse_args()
    cfg = config_from_args(args, depth=args.depth)
    run(build_model, cfg, "resnet18", measure_mem=args.measure_mem)


if __name__ == "__main__":
    main()

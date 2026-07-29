"""Train EfficientNet-3D baseline. Chạy từ thư mục baselines/:  python -m efficientnet.train ...

Ví dụ:
  python -m efficientnet.train --out_dir ../output/baselines/efficientnet --mode ordinal
"""

import os
import sys
import argparse

# cho phép import 'common' (baselines/) và 'src' (folder này)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # baselines/
sys.path.insert(0, _HERE)                     # efficientnet/

from common.config import add_common_args, config_from_args
from common.runner import run
from src.model import build_model


def main():
    p = argparse.ArgumentParser("efficientnet-3d baseline")
    add_common_args(p)
    p.add_argument("--model_name", type=str, default="efficientnet-b0")
    p.add_argument("--measure_mem", action="store_true")
    args = p.parse_args()
    cfg = config_from_args(args, model_name=args.model_name)
    run(build_model, cfg, "efficientnet", measure_mem=args.measure_mem)


if __name__ == "__main__":
    main()

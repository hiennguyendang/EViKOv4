"""Train MobileNetV2-3D baseline. Chạy từ thư mục baselines/:  python -m mobilenetv2.train ...

Ví dụ:
  python -m mobilenetv2.train --out_dir ../output/baselines/mobilenetv2 --mode ordinal
"""

import os
import sys
import argparse

# cho phép import 'common' (baselines/) và 'src' (folder này)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # baselines/
sys.path.insert(0, _HERE)                     # mobilenetv2/

from common.config import add_common_args, config_from_args
from common.runner import run
from src.model import build_model


def main():
    p = argparse.ArgumentParser("mobilenetv2-3d baseline")
    add_common_args(p)
    p.add_argument("--width_mult", type=float, default=1.0)
    p.add_argument("--sample_size", type=int, default=224)
    p.add_argument("--measure_mem", action="store_true")
    args = p.parse_args()
    cfg = config_from_args(args, width_mult=args.width_mult, sample_size=args.sample_size)
    run(build_model, cfg, "mobilenetv2", measure_mem=args.measure_mem)


if __name__ == "__main__":
    main()

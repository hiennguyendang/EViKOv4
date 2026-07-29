"""Train Swin Transformer 3D (SwinUNETR/SuPreM) baseline. Chạy từ baselines/:
  python -m swin.train ...

Ví dụ:
  python -m swin.train --out_dir ../output/baselines/swin --mode ordinal
"""

import os
import sys
import argparse

# cho phép import 'common' (baselines/) và 'src' (folder này)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # baselines/
sys.path.insert(0, _HERE)                     # swin/

from common.config import add_common_args, config_from_args
from common.runner import run
from src.model import build_model, DEFAULT_SUPREM_PATH


def main():
    p = argparse.ArgumentParser("swin-3d baseline")
    add_common_args(p)
    # path pretrained SuPreM swinViT (khác cfg.pretrained_path vốn là ViT của khung chung).
    p.add_argument("--swin_pretrained", default=DEFAULT_SUPREM_PATH,
                   help="path .pth SuPreM SwinUNETR; đặt 'none' để train from scratch")
    p.add_argument("--measure_mem", action="store_true")
    args = p.parse_args()
    swin_pre = None if str(args.swin_pretrained).lower() == "none" else args.swin_pretrained
    cfg = config_from_args(args, pretrained_path=swin_pre)
    run(build_model, cfg, "swin", measure_mem=args.measure_mem)


if __name__ == "__main__":
    main()

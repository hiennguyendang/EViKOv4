"""Train Convpass (convolutional bypass adapter) 3D baseline. Chạy từ baselines/: python -m convpass.train ...

Convpass đông cứng ViT-B 3D, chỉ train các adapter tích chập (pre/post mỗi block) + head.

Ví dụ:
  python -m convpass.train --out_dir ../output/baselines/convpass --mode ordinal \
      --pretrained_path /network-volume/hieupt-data/pretrained/vit_base_patch16_224_in21k.pth
"""

import os
import sys
import argparse

# cho phép import 'common' (baselines/) và 'src' (folder này)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # baselines/
sys.path.insert(0, _HERE)                     # convpass/

from common.config import add_common_args, config_from_args
from common.runner import run
from src.model import build_model


def main():
    p = argparse.ArgumentParser("convpass-3d baseline")
    add_common_args(p)
    p.add_argument("--dim", type=int, default=768)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--mlp_dim", type=int, default=3072)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--conv_dim", type=int, default=16, help="số kênh của adapter tích chập")
    p.add_argument("--measure_mem", action="store_true")
    args = p.parse_args()
    cfg = config_from_args(
        args, dim=args.dim, depth=args.depth, heads=args.heads, mlp_dim=args.mlp_dim,
        dropout=args.dropout, emb_dropout=args.dropout, conv_dim=args.conv_dim)
    run(build_model, cfg, "convpass", measure_mem=args.measure_mem)


if __name__ == "__main__":
    main()

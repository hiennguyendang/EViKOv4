"""Train EviKo V3 "Ours (Old)" — ViT-B 3D frozen + Unified Dense Conv Adapter (CONCAT window).
Chạy từ baselines/: python -m eviko_v3.train ...

Ví dụ:
  python -m eviko_v3.train --out_dir ../output/baselines/eviko_v3 --mode ordinal
"""

import os
import sys
import argparse

# cho phép import 'common' (baselines/) và 'src' (folder này)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # baselines/
sys.path.insert(0, _HERE)                     # eviko_v3/

from common.config import add_common_args, config_from_args
from common.runner import run
from src.model import build_model


def main():
    p = argparse.ArgumentParser("eviko_v3 (Ours Old) baseline")
    add_common_args(p)
    p.add_argument("--dim", type=int, default=768)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--conv_dim", type=int, default=16)
    p.add_argument("--window", type=int, default=12)
    p.add_argument("--dropout_adapter", type=float, default=0.3)
    p.add_argument("--adapter_mode", type=str, default="conv_only")
    p.add_argument("--pre_adapter_mode", type=str, default="conv_channel")
    p.add_argument("--post_adapter_mode", type=str, default="conv_spatial")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--measure_mem", action="store_true")
    args = p.parse_args()
    cfg = config_from_args(
        args, dim=args.dim, depth=args.depth, heads=args.heads,
        conv_dim=args.conv_dim, window=args.window,
        dropout_adapter=args.dropout_adapter, adapter_mode=args.adapter_mode,
        pre_adapter_mode=args.pre_adapter_mode, post_adapter_mode=args.post_adapter_mode,
        dropout=args.dropout, emb_dropout=args.dropout,
    )
    run(build_model, cfg, "eviko_v3", measure_mem=args.measure_mem)


if __name__ == "__main__":
    main()

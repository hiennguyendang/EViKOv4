"""Train DenseSwin2 baseline (Swin + Dense-Adapter). Chạy từ thư mục baselines/:
    python -m denseswin2.train ...

Ví dụ:
  python -m denseswin2.train --out_dir ../output/baselines/denseswin2 --mode ordinal \
      --pretrain_path /network-volume/hieupt-data/pretrained/supervised_suprem_swinunetr_2100.pth
"""

import os
import sys
import argparse

# cho phép import 'common' (baselines/) và 'src' (folder này)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # baselines/
sys.path.insert(0, _HERE)                     # denseswin2/

from common.config import add_common_args, config_from_args
from common.runner import run
from src.model import build_model


def main():
    p = argparse.ArgumentParser("denseswin2 baseline (Swin + Dense-Adapter)")
    add_common_args(p)
    # pretrained SwinUNETR SuPreM (KHÔNG phải vit in21k). Đặt 'none' để train from scratch.
    p.add_argument("--pretrain_path", type=str,
                   default="/network-volume/hieupt-data/pretrained/supervised_suprem_swinunetr_2100.pth")
    p.add_argument("--adapter_mode", type=str, default="conv_only")
    p.add_argument("--pre_adapter_mode", type=str, default="conv_channel")
    p.add_argument("--post_adapter_mode", type=str, default="conv_spatial")
    p.add_argument("--conv_dim", type=int, default=8)
    p.add_argument("--window", type=int, default=2)
    p.add_argument("--dropout_adapter", type=float, default=0.3)
    p.add_argument("--measure_mem", action="store_true")
    args = p.parse_args()

    pretrain_path = None if str(args.pretrain_path).lower() in ("none", "") else args.pretrain_path

    cfg = config_from_args(
        args,
        pretrain_path=pretrain_path,
        adapter_mode=args.adapter_mode,
        pre_adapter_mode=args.pre_adapter_mode,
        post_adapter_mode=args.post_adapter_mode,
        conv_dim=args.conv_dim,
        window=args.window,
        dropout_adapter=args.dropout_adapter,
    )
    run(build_model, cfg, "denseswin2", measure_mem=args.measure_mem)


if __name__ == "__main__":
    main()

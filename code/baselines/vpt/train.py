"""Train VPT (Visual Prompt Tuning) 3D baseline. Chạy từ baselines/: python -m vpt.train ...

VPT đông cứng ViT-B 3D, chỉ train deep prompt embeddings + prompt projector + head.

Ví dụ:
  python -m vpt.train --out_dir ../output/baselines/vpt --mode ordinal \
      --pretrained_path /network-volume/hieupt-data/pretrained/vit_base_patch16_224_in21k.pth
"""

import os
import sys
import argparse

# cho phép import 'common' (baselines/) và 'src' (folder này)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # baselines/
sys.path.insert(0, _HERE)                     # vpt/

from common.config import add_common_args, config_from_args
from common.runner import run
from src.model import build_model


def main():
    p = argparse.ArgumentParser("vpt-3d baseline")
    add_common_args(p)
    p.add_argument("--dim", type=int, default=768)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--mlp_dim", type=int, default=3072)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--num_prompts", type=int, default=8, help="số prompt token mỗi layer")
    p.add_argument("--prompt_dim", type=int, default=64)
    p.add_argument("--prompt_dropout", type=float, default=0.0)
    p.add_argument("--deep_prompt", action="store_true", default=True,
                   help="deep VPT (prompt ở mọi layer). Mặc định True như notebook.")
    p.add_argument("--shallow_prompt", dest="deep_prompt", action="store_false",
                   help="shallow VPT (prompt chỉ ở layer đầu).")
    p.add_argument("--measure_mem", action="store_true")
    args = p.parse_args()
    cfg = config_from_args(
        args, dim=args.dim, depth=args.depth, heads=args.heads, mlp_dim=args.mlp_dim,
        dropout=args.dropout, emb_dropout=args.dropout,
        num_prompts=args.num_prompts, prompt_dim=args.prompt_dim,
        prompt_dropout=args.prompt_dropout, deep_prompt=args.deep_prompt)
    run(build_model, cfg, "vpt", measure_mem=args.measure_mem)


if __name__ == "__main__":
    main()

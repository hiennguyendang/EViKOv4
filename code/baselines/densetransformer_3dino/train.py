"""Train the audited DenseTransformer-v3 adapter on native 3DINO ViT-L."""

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))

from common.config import add_common_args, config_from_args
from common.runner import run
from densetransformer_3dino.src.model import build_model


def main():
    parser = argparse.ArgumentParser("DenseTransformer-v3 native-3DINO backbone swap")
    add_common_args(parser)
    parser.add_argument("--conv_dim", type=int, default=16)
    parser.add_argument(
        "--window", type=int, default=0,
        help="0 preserves v3 full-history semantics by using the detected backbone depth",
    )
    parser.add_argument("--dropout_adapter", type=float, default=0.3)
    parser.add_argument("--dense_mix", choices=["concat", "weighted_sum"], default="concat")
    args = parser.parse_args()
    cfg = config_from_args(
        args,
        conv_dim=args.conv_dim,
        window=args.window,
        dropout_adapter=args.dropout_adapter,
        adapter_core="v3_legacy_exact",
        dense_mix=args.dense_mix,
        dense_token_scope="all",
        down_style="legacy_two_stage",
        conv_style="single",
        activation_style="legacy",
        bus_tap="post_dropout",
        pre_adapter_mode="conv_channel",
        post_adapter_mode="conv_spatial",
    )
    run(build_model, cfg, "densetransformer_3dino")


if __name__ == "__main__":
    main()

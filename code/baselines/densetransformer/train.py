"""Train DenseTransformer baseline (ViT-B 3D + Unified Dense Adapter, PEFT).
Chạy từ thư mục baselines/:  python -m densetransformer.train ...

Ví dụ:
  python -m densetransformer.train --out_dir ../output/baselines/densetransformer --mode ordinal
"""

import os
import sys
import argparse

# cho phép import 'common' (baselines/) và 'src' (folder này)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))   # baselines/
sys.path.insert(0, _HERE)                     # densetransformer/

from common.config import add_common_args, config_from_args
from common.runner import run
from src.model import build_model


def main():
    p = argparse.ArgumentParser("densetransformer baseline")
    add_common_args(p)
    # ---- hyperparam riêng của DenseTransformer (default = giá trị thật notebook, ablation_id=11) ----
    p.add_argument("--adapter_mode", type=str, default="conv_only")
    p.add_argument("--pre_adapter_mode", type=str, default="conv_channel")
    p.add_argument("--post_adapter_mode", type=str, default="conv_spatial")
    p.add_argument("--conv_dim", type=int, default=16)
    p.add_argument("--window", type=int, default=12)
    p.add_argument("--dropout_adapter", type=float, default=0.3)
    # Keep these explicit: ViT-L checkpoints cannot be loaded into the ViT-B
    # defaults below.  Every ViT-L launcher must pass all five values.
    p.add_argument("--dim", type=int, default=768)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--mlp_dim", type=int, default=3072)
    p.add_argument("--dim_head", type=int, default=64)
    p.add_argument("--image_size", type=int, default=160)
    p.add_argument("--image_patch_size", type=int, default=16)
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--frame_patch_size", type=int, default=12)
    p.add_argument("--pool", choices=["cls", "mean"], default="cls")
    p.add_argument("--dense_mix", default="concat", choices=["concat", "weighted_sum", "mean"])
    p.add_argument(
        "--dense_weight_init", default="legacy_uniform",
        choices=["legacy_uniform", "self_recency_softmax"],
        help="weighted-sum init; self_recency_softmax mixes local reduced feature with age-decayed history",
    )
    p.add_argument("--dense_history_init_mass", type=float, default=0.2)
    p.add_argument("--dense_history_decay", type=float, default=0.8)
    p.add_argument("--dense_token_scope", default="all", choices=["all", "patch"])
    p.add_argument("--down_style", default="legacy_two_stage",
                   choices=["legacy_two_stage", "single"])
    p.add_argument("--conv_style", default="single", choices=["single", "multiscale"])
    p.add_argument("--activation_style", default="legacy", choices=["legacy", "v4"])
    p.add_argument("--bus_tap", default="post_dropout",
                   choices=["post_dropout", "pre_dropout"])
    p.add_argument("--pos_embed_strategy", type=str, default="original",
                   choices=["original", "decomposed", "decomposed_adapted"])
    p.add_argument("--patch_embed_strategy", type=str, default="center_weighted",
                   choices=["replicate", "center_weighted", "adapted"])
    p.add_argument("--patch_rgb_reduce", default="sum", choices=["sum", "mean"])
    p.add_argument("--visual_prompt_strategy", type=str, default="none",
                   choices=["none", "depth", "full"])
    p.add_argument("--prompt_mode", default="none",
                   choices=["none", "davpt", "prebus_noshare", "dvpt"],
                   help="deep-prompt ablation added on the unchanged v3/DenseTransformer base")
    p.add_argument("--num_prompts", type=int, default=5)
    p.add_argument("--guided_prompts", type=int, default=None,
                   help="số prompt được semantic ML-guided; tổng prompt vẫn là --num_prompts")
    p.add_argument("--use_prompt_ml", action="store_true",
                   help="semantic Proxy-Anchor guidance trên các layer đã chọn")
    p.add_argument("--ml_beta", type=float, default=0.05)
    p.add_argument("--ml_lambda", type=float, default=0.05)
    p.add_argument("--ml_margin", type=float, default=0.1)
    p.add_argument("--ml_alpha", type=float, default=32.0)
    p.add_argument("--ml_pool", default="tokens", choices=["tokens", "mean"],
                   help="patch sample cho ML: toàn token hoặc mean post-attention")
    p.add_argument("--ml_layers", default="last1",
                   choices=["last1", "last3", "deep_quarter", "deep_third", "deep_half"],
                   help="các block áp dụng semantic ML")
    p.add_argument("--task_grad_to_prompt", choices=["on", "off"], default="on",
                   help="off removes task-loss gradients from raw prompts only")
    p.add_argument("--last_prompt_to_head", choices=["on", "off"], default="off",
                   help="on uses the required concat [CLS; P0; ...] Linear((M+1)D,5) head")
    p.add_argument("--dvpt_num_prompts", type=int, default=50)
    p.add_argument("--dvpt_latent_dim", type=int, default=20)
    p.add_argument(
        "--peft_mode", choices=["none", "adaptformer", "convpass"], default="none",
        help="standard PEFT branch ported to the ImageNet-inflated ViT-L path",
    )
    p.add_argument("--adaptformer_down_dim", type=int, default=64)
    p.add_argument("--convpass_dim", type=int, default=16)
    p.add_argument("--no_freeze_vit", action="store_true",
                   help="tắt freeze backbone ViT (mặc định freeze = PEFT)")
    p.add_argument(
        "--full_finetune", action="store_true",
        help="full fine-tuning chuẩn cho ImageNet ViT-L/24, bỏ toàn bộ DenseTransformer adapters",
    )
    p.add_argument(
        "--admission_then_continue", action="store_true",
        help="run the required one-epoch BF16/checkpoint-resume admission, then continue seed 42",
    )
    p.add_argument("--measure_mem", action="store_true")
    p.add_argument("--validation_selected_only", action="store_true")
    p.add_argument("--head_type", default="softmax", choices=["softmax", "coral", "corn"])
    args = p.parse_args()

    if args.peft_mode != "none":
        if (args.adapter_mode != "identity"
                or args.pre_adapter_mode != "identity"
                or args.post_adapter_mode != "identity"
                or args.window != 0):
            p.error(
                "--peft_mode requires --adapter_mode identity, identity pre/post "
                "adapters, and --window 0; this campaign isolates backbone PEFT"
            )
        if args.prompt_mode not in {"none", "davpt"}:
            p.error("AdaptFormer/ConvPass hybrids in this path only support DA-VPT prompts")
        if args.visual_prompt_strategy != "none" or args.full_finetune:
            p.error("--peft_mode cannot be combined with visual prompts or full fine-tuning")

    if args.full_finetune:
        expected = (1024, 24, 16, 4096, 64)
        actual = (args.dim, args.depth, args.heads, args.mlp_dim, args.dim_head)
        if actual != expected:
            p.error(f"--full_finetune requires ViT-L dimensions {expected}, got {actual}")
        if args.prompt_mode != "none" or args.visual_prompt_strategy != "none" or args.use_prompt_ml:
            p.error("--full_finetune does not allow visual prompts or metric guidance")
        if args.head_type != "softmax" or args.loss_type in {"coral", "corn"}:
            p.error("--full_finetune requires the five-class softmax head")
        if args.admission_then_continue and (args.seed != 42 or args.stop_after_epoch != 1):
            p.error("--admission_then_continue requires --seed 42 --stop_after_epoch 1")
    elif args.admission_then_continue:
        p.error("--admission_then_continue requires --full_finetune")

    cfg = config_from_args(
        args,
        adapter_mode="identity" if args.full_finetune else args.adapter_mode,
        pre_adapter_mode="identity" if args.full_finetune else args.pre_adapter_mode,
        post_adapter_mode="identity" if args.full_finetune else args.post_adapter_mode,
        conv_dim=args.conv_dim,
        window=0 if args.full_finetune else args.window,
        dropout_adapter=args.dropout_adapter,
        dim=args.dim,
        depth=args.depth,
        heads=args.heads,
        mlp_dim=args.mlp_dim,
        dim_head=args.dim_head,
        image_size=args.image_size,
        image_patch_size=args.image_patch_size,
        frames=args.frames,
        frame_patch_size=args.frame_patch_size,
        pool=args.pool,
        dense_mix=args.dense_mix,
        dense_weight_init=args.dense_weight_init,
        dense_history_init_mass=args.dense_history_init_mass,
        dense_history_decay=args.dense_history_decay,
        dense_token_scope=args.dense_token_scope,
        down_style=args.down_style,
        conv_style=args.conv_style,
        activation_style=args.activation_style,
        bus_tap=args.bus_tap,
        pos_embed_strategy=args.pos_embed_strategy,
        patch_embed_strategy=args.patch_embed_strategy,
        patch_rgb_reduce=args.patch_rgb_reduce,
        visual_prompt_strategy=args.visual_prompt_strategy,
        prompt_mode=args.prompt_mode,
        num_prompts=args.num_prompts,
        guided_prompts=args.guided_prompts,
        use_prompt_ml=args.use_prompt_ml,
        ml_beta=args.ml_beta,
        ml_lambda=args.ml_lambda,
        ml_margin=args.ml_margin,
        ml_alpha=args.ml_alpha,
        ml_pool=args.ml_pool,
        ml_layers=args.ml_layers,
        task_grad_to_prompt=args.task_grad_to_prompt == "on",
        last_prompt_to_head=args.last_prompt_to_head == "on",
        dvpt_num_prompts=args.dvpt_num_prompts,
        dvpt_latent_dim=args.dvpt_latent_dim,
        peft_mode=args.peft_mode,
        adaptformer_down_dim=args.adaptformer_down_dim,
        convpass_dim=args.convpass_dim,
        validation_selected_only=args.validation_selected_only,
        freeze_vit=False if args.full_finetune else not args.no_freeze_vit,
        full_finetune=args.full_finetune,
        head_type=args.head_type,
    )
    cfg.admission_then_continue = args.admission_then_continue
    if (args.head_type == "coral") != (args.loss_type == "coral"):
        p.error("--head_type coral must be paired with --loss coral")
    if (args.head_type == "corn") != (args.loss_type == "corn"):
        p.error("--head_type corn must be paired with --loss corn")
    if args.head_type == "softmax" and args.loss_type in {"coral", "corn"}:
        p.error("ordinal threshold losses require their matching head_type")
    if args.task_grad_to_prompt == "off" and not args.use_prompt_ml:
        p.error("--task_grad_to_prompt off requires --use_prompt_ml")
    if args.last_prompt_to_head == "on" and args.prompt_mode != "davpt":
        p.error("--last_prompt_to_head on requires --prompt_mode davpt")
    if args.prompt_mode == "dvpt" and (args.use_prompt_ml or args.last_prompt_to_head == "on"):
        p.error("--prompt_mode dvpt cannot use DA-VPT metric guidance or prompt-to-head")
    run(
        build_model, cfg,
        "vitl_imagenet21k_full_ft" if args.full_finetune else "densetransformer",
        measure_mem=args.measure_mem,
    )


if __name__ == "__main__":
    main()

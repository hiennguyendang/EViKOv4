"""Train native 3DINO controls and PEFT variants."""

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_BASELINES = os.path.abspath(os.path.join(_HERE, "..", "..", "baselines"))
sys.path.insert(0, _BASELINES)
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))

from common.config import add_common_args, config_from_args
from common.runner import run
from isolated_model import build_model
from densetransformer_3dino.src.generator import build_generator_model
from densetransformer_3dino.src.native_peft import (
    build_adaptformer_model,
    build_convpass_model,
    build_dvpt_model,
    build_evp_fft_model,
    build_lora_model,
    build_ssf_model,
    build_vpt_model,
)


NATIVE_PEFT_BUILDERS = {
    "vpt_3dino": build_vpt_model,
    "lora_3dino": build_lora_model,
    "adaptformer_3dino": build_adaptformer_model,
    "dvpt_3dino": build_dvpt_model,
    "evp_fft_3dino": build_evp_fft_model,
    "ssf_3dino": build_ssf_model,
    "convpass_3dino": build_convpass_model,
}


def main():
    parser = argparse.ArgumentParser("DenseTransformer-v3 native-3DINO backbone swap")
    add_common_args(parser)
    parser.add_argument("--conv_dim", type=int, default=16)
    parser.add_argument(
        "--structural_variant",
        choices=[
            "two_adapters_no_densebus",
            "pre_adapter_dvpt_no_densebus",
            "dual_pre_adapter_densebus_concat",
        ],
        required=True,
        help="isolated adapter/DenseBus topology for this ablation",
    )
    parser.add_argument("--peft_num_prompts", type=int, default=None)
    parser.add_argument("--vpt_prompt_dim", type=int, default=64)
    parser.add_argument("--vpt_prompt_dropout", type=float, default=0.0)
    parser.add_argument("--lora_r", type=int, default=4)
    parser.add_argument("--lora_alpha", type=int, default=4)
    parser.add_argument("--adaptformer_down_dim", type=int, default=64)
    parser.add_argument("--dvpt_latent_dim", type=int, default=20)
    parser.add_argument(
        "--instance_prompt_mode", choices=["off", "image_dominant"], default="off",
        help="enable the controlled block-0 image-conditioned instance branch",
    )
    parser.add_argument(
        "--instance_prompt_count", type=int, choices=[0, 45], default=0,
        help="0 bypasses the generator; 45 creates nine instance prompts per class",
    )
    parser.add_argument(
        "--instance_prompt_mask", choices=["on", "off"], default="on",
        help="class-group prompt mask for the image_dominant branch",
    )
    parser.add_argument(
        "--instance_prompt_head", choices=["cls", "shared"], default="cls",
        help="CLS-only head or the shared five-candidate prompt head",
    )
    parser.add_argument("--instance_generator_rank", type=int, default=128)
    parser.add_argument("--evp_scale_factor", type=int, default=4)
    parser.add_argument("--evp_freq_nums", type=float, default=0.25)
    parser.add_argument(
        "--window", type=int, default=0,
        help="0 preserves v3 full-history semantics by using the detected backbone depth",
    )
    parser.add_argument("--dropout_adapter", type=float, default=0.3)
    parser.add_argument("--dense_mix", choices=["concat", "weighted_sum", "mean"], default="concat")
    parser.add_argument(
        "--dense_weight_init", choices=["legacy_uniform", "self_recency_softmax"],
        default="legacy_uniform",
    )
    parser.add_argument("--dense_history_init_mass", type=float, default=0.2)
    parser.add_argument("--dense_history_decay", type=float, default=0.8)
    parser.add_argument("--dense_scalar_schedule", choices=["none", "explore_commit"], default="none",
                        help="opt-in 60/40 exploration -> 80/20 commit prior for self-recency DenseBus")
    parser.add_argument("--dense_scalar_lr_mult", type=float, default=1.0,
                        help="separate LR multiplier for DenseBus scalar offsets")
    parser.add_argument("--dense_schedule_warmup_epochs", type=int, default=10)
    parser.add_argument("--dense_temperature_start", type=float, default=1.0)
    parser.add_argument("--dense_temperature_end", type=float, default=1.0)
    parser.add_argument("--dense_schedule_history_start_mass", type=float, default=0.4,
                        help="history mass during the schedule's exploration plateau; remainder is local/self")
    parser.add_argument("--adapter_mode", choices=["v3_legacy_exact", "none"], default="v3_legacy_exact")
    parser.add_argument(
        "--full_finetune", action="store_true",
        help="unfreeze native 3DINO ViT-L/24 and train only its backbone plus CLS classifier",
    )
    parser.add_argument(
        "--admission_then_continue", action="store_true",
        help="run the required one-epoch BF16/checkpoint-resume admission, then continue seed 42",
    )
    parser.add_argument("--prompt_mode", choices=["none", "davpt", "dvpt"], default="none")
    parser.add_argument("--num_prompts", type=int, default=5)
    parser.add_argument("--guided_prompts", type=int, default=None)
    parser.add_argument("--use_prompt_ml", action="store_true")
    parser.add_argument("--ml_beta", type=float, default=0.05)
    parser.add_argument("--ml_lambda", type=float, default=0.05)
    parser.add_argument("--ml_margin", type=float, default=0.1)
    parser.add_argument("--ml_alpha", type=float, default=32.0)
    parser.add_argument("--ml_pool", choices=["mean"], default="mean")
    parser.add_argument("--ml_last_n", type=int, default=1)
    parser.add_argument(
        "--task_grad_to_prompt", choices=["on", "off"], default="on",
        help="off removes focal gradients from raw prompts while preserving ML gradients",
    )
    parser.add_argument(
        "--last_prompt_to_head", choices=["on", "off"], default="off",
        help="mean [CLS; final prompt outputs] before the unchanged Linear(D,5) head",
    )
    parser.add_argument("--prompt_head_mode", choices=["cls", "mean", "concat"], default="cls",
                        help="Phase 1/2 concat uses Linear((M+1)D,5); mean is legacy-only")
    parser.add_argument(
        "--model_variant",
        choices=[
            "adapter", "generator_litegru", "viapt_c3",
            *sorted(NATIVE_PEFT_BUILDERS),
        ],
        default="adapter",
        help="select the project model or a standard PEFT method on native 3DINO",
    )
    parser.add_argument("--generator_rank", type=int, default=128)
    parser.add_argument("--generator_pca_dim", type=int, default=128)
    parser.add_argument("--generator_pca_max_samples", type=int, default=2048)
    parser.add_argument("--viapt_instance_prompts", type=int, default=3)
    parser.add_argument("--viapt_pca_dim", type=int, default=128)
    parser.add_argument("--viapt_pca_max_samples", type=int, default=2048)
    parser.add_argument("--viapt_sample_mode", choices=["fixed"], default="fixed")
    parser.add_argument("--viapt_kl_beta", type=float, default=0.01)
    parser.add_argument(
        "--validation_selected_only", action="store_true",
        help="evaluate test data once using the checkpoint selected on validation",
    )
    args = parser.parse_args()
    if args.full_finetune:
        if args.model_variant != "adapter":
            parser.error("--full_finetune is supported only by the native 3DINO model")
        if (args.prompt_mode != "none" or args.use_prompt_ml
                or args.last_prompt_to_head == "on" or args.prompt_head_mode != "cls"):
            parser.error("--full_finetune does not allow prompts, metric guidance, or prompt heads")
        if args.admission_then_continue and (args.seed != 42 or args.stop_after_epoch != 1):
            parser.error("--admission_then_continue requires --seed 42 --stop_after_epoch 1")
    elif args.admission_then_continue:
        parser.error("--admission_then_continue requires --full_finetune")
    cfg = config_from_args(
        args,
        conv_dim=args.conv_dim,
        window=args.window,
        dropout_adapter=args.dropout_adapter,
        adapter_core="v3_legacy_exact",
        dense_mix=args.dense_mix,
        dense_weight_init=args.dense_weight_init,
        dense_history_init_mass=args.dense_history_init_mass,
        dense_history_decay=args.dense_history_decay,
        dense_scalar_schedule=args.dense_scalar_schedule,
        dense_scalar_lr_mult=args.dense_scalar_lr_mult,
        dense_schedule_warmup_epochs=args.dense_schedule_warmup_epochs,
        dense_temperature_start=args.dense_temperature_start,
        dense_temperature_end=args.dense_temperature_end,
        dense_schedule_history_start_mass=args.dense_schedule_history_start_mass,
        adapter_mode="none" if args.full_finetune else args.adapter_mode,
        full_finetune=args.full_finetune,
        dense_token_scope="all",
        down_style="legacy_two_stage",
        conv_style="single",
        activation_style="legacy",
        bus_tap="post_dropout",
        pre_adapter_mode="conv_channel",
        post_adapter_mode="conv_spatial",
        prompt_mode=args.prompt_mode,
        num_prompts=args.num_prompts,
        dvpt_latent_dim=args.dvpt_latent_dim,
        guided_prompts=args.guided_prompts,
        use_prompt_ml=args.use_prompt_ml,
        ml_beta=args.ml_beta,
        ml_lambda=args.ml_lambda,
        ml_margin=args.ml_margin,
        ml_alpha=args.ml_alpha,
        ml_pool=args.ml_pool,
        ml_last_n=args.ml_last_n,
        task_grad_to_prompt=args.task_grad_to_prompt == "on",
        last_prompt_to_head=args.last_prompt_to_head == "on",
        prompt_head_mode=args.prompt_head_mode,
        model_variant=args.model_variant,
        generator_prompt_count=args.num_prompts,
        generator_rank=args.generator_rank,
        generator_pca_dim=args.generator_pca_dim,
        generator_pca_max_samples=args.generator_pca_max_samples,
        viapt_mode="c3" if args.model_variant == "viapt_c3" else "off",
        viapt_instance_prompts=args.viapt_instance_prompts,
        viapt_pca_dim=args.viapt_pca_dim,
        viapt_pca_max_samples=args.viapt_pca_max_samples,
        viapt_sample_mode=args.viapt_sample_mode,
        viapt_kl_beta=args.viapt_kl_beta,
        instance_prompt_mode=args.instance_prompt_mode,
        instance_prompt_count=args.instance_prompt_count,
        instance_prompt_mask=args.instance_prompt_mask == "on",
        instance_prompt_head=args.instance_prompt_head,
        instance_generator_rank=args.instance_generator_rank,
        structural_variant=args.structural_variant,
        viapt_ml_layer_policy=(
            "first_block_static_domain_proxies" if args.model_variant == "viapt_c3" else "off"
        ),
    )
    cfg.admission_then_continue = args.admission_then_continue
    if args.validation_selected_only:
        cfg.model_kwargs["validation_selected_only"] = True
    if args.model_variant in NATIVE_PEFT_BUILDERS:
        if (
            args.adapter_mode != "none"
            or args.prompt_mode != "none"
            or args.use_prompt_ml
            or args.last_prompt_to_head == "on"
            or args.prompt_head_mode != "cls"
        ):
            parser.error(
                f"{args.model_variant} uses its native PEFT module; pass --adapter_mode none "
                "and do not enable DenseTransformer/DAVPT prompts or prompt heads"
            )
        method_kwargs = {"validation_selected_only": True}
        if args.model_variant == "vpt_3dino":
            method_kwargs.update({
                "num_prompts": args.peft_num_prompts or 8,
                "prompt_dim": args.vpt_prompt_dim,
                "prompt_dropout": args.vpt_prompt_dropout,
            })
        elif args.model_variant == "lora_3dino":
            method_kwargs.update({"lora_r": args.lora_r, "lora_alpha": args.lora_alpha})
        elif args.model_variant == "adaptformer_3dino":
            method_kwargs["adapter_down_dim"] = args.adaptformer_down_dim
        elif args.model_variant == "dvpt_3dino":
            method_kwargs.update({
                "num_prompts": args.peft_num_prompts or 50,
                "latent_dim": args.dvpt_latent_dim,
            })
        elif args.model_variant == "evp_fft_3dino":
            method_kwargs.update({
                "scale_factor": args.evp_scale_factor,
                "freq_nums": args.evp_freq_nums,
                "input_type": "fft",
            })
        elif args.model_variant == "convpass_3dino":
            method_kwargs["conv_dim"] = args.conv_dim
        cfg.model_kwargs.update(method_kwargs)
    if args.task_grad_to_prompt == "off" and not args.use_prompt_ml:
        parser.error("--task_grad_to_prompt off requires --use_prompt_ml")
    if (args.last_prompt_to_head == "on" or args.prompt_head_mode != "cls") and args.prompt_mode == "none":
        parser.error("prompt head requires --prompt_mode davpt")
    if args.prompt_mode == "dvpt" and (args.use_prompt_ml or args.last_prompt_to_head == "on"
                                         or args.prompt_head_mode != "cls"):
        parser.error("prompt_mode=dvpt uses its prompt mean head and cannot enable DA-VPT metric guidance")
    if args.instance_prompt_mode == "image_dominant":
        if (
            args.model_variant != "adapter"
            or args.prompt_mode != "davpt"
            or args.num_prompts != 5
            or (args.guided_prompts not in (None, 5))
            or not args.use_prompt_ml
            or args.last_prompt_to_head == "on"
            or args.prompt_head_mode != "cls"
        ):
            parser.error(
                "image_dominant instances require model_variant=adapter, five "
                "DA-VPT prompts, and --use_prompt_ml; DenseBus adapters may be enabled"
            )
    if args.model_variant == "generator_litegru":
        if args.adapter_mode != "none" or args.prompt_mode != "none" or args.use_prompt_ml:
            parser.error(
                "generator_litegru requires --adapter_mode none, --prompt_mode none, "
                "and no --use_prompt_ml"
            )
        model_builder = build_generator_model
    elif args.model_variant == "viapt_c3":
        if (args.adapter_mode != "none" or args.prompt_mode != "davpt"
                or not args.use_prompt_ml or args.num_prompts != 5
                or args.guided_prompts != 2 or args.task_grad_to_prompt != "on"
                or args.last_prompt_to_head != "off" or args.prompt_head_mode != "cls"
                or args.ml_pool != "mean" or args.viapt_instance_prompts != 3
                or args.viapt_pca_dim != 128 or args.viapt_sample_mode != "fixed"
                or args.viapt_kl_beta != 0.01):
            parser.error(
                "viapt_c3 requires no adapters, five prompts (three instance + two static), "
                "two guided static proxies, B2-style mean ML with task gradients, "
                "PCA=128, fixed sampling, and KL beta=.01"
            )
        from densetransformer_3dino.src.viapt_model import build_viapt_model
        model_builder = build_viapt_model
    elif args.model_variant == "ssf_3dino":
        if args.prompt_mode != "none" or args.use_prompt_ml:
            parser.error("ssf_3dino uses the native backbone directly; do not enable prompts")
        model_builder = build_ssf_model
    elif args.model_variant == "convpass_3dino":
        if args.prompt_mode != "none" or args.use_prompt_ml:
            parser.error("convpass_3dino uses the native backbone directly; do not enable prompts")
        model_builder = build_convpass_model
    elif args.model_variant in NATIVE_PEFT_BUILDERS:
        model_builder = NATIVE_PEFT_BUILDERS[args.model_variant]
    else:
        model_builder = build_model
    run_name = {
        "vpt_3dino": "3dino_vpt_deep",
        "lora_3dino": "3dino_lora",
        "adaptformer_3dino": "3dino_adaptformer",
        "dvpt_3dino": "3dino_dvpt",
        "evp_fft_3dino": "3dino_evp_fft",
        "ssf_3dino": "3dino_ssf",
        "convpass_3dino": "3dino_convpass",
    }.get(args.model_variant, "densetransformer_3dino")
    run(
        model_builder, cfg,
        "3dino_vitl_native_full_ft" if args.full_finetune else run_name,
    )


if __name__ == "__main__":
    main()

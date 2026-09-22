"""Factory dựng model đúng dim/depth cho MỌI backbone (kể cả vit_3dino tự dò).

Dùng thay cho việc tự tay tạo DenseAdapterCfg — vì với vit_3dino, dim/depth chỉ biết
SAU khi soi checkpoint. Factory soi trước rồi mới dựng adapter khớp.
"""

from .config import DenseAdapterCfg
from .backbone import VIT_CFG, inspect_3dino_ckpt
from .model import EvikoConvModel


def resolve_backbone_dims(run_cfg):
    """Trả (dim, depth) cho backbone của run_cfg. vit_3dino -> soi checkpoint."""
    if run_cfg.backbone == "vit_3dino":
        meta = inspect_3dino_ckpt(run_cfg.pretrained_path)
        return meta["dim"], meta["depth"]
    vc = VIT_CFG[run_cfg.backbone]
    return vc["dim"], vc["depth"]


def build_eviko_model(run_cfg, dp=16, dense_mode="full", dense_mix="weighted_sum",
                      dense_W_init="zeros", patch_grid=(10, 10, 10), use_adapter=True,
                      conv_mode="dilated", conv_factorized=False,
                      adapter_scale=1.0, adapter_scale_learn=False, adapter_in_ln=False,
                      adapter_variant="dense", conv_extra="none",
                      use_vpt=False, vpt_len=5, vpt_ctx="densebus", vpt_share_up=True, vpt_pool="attn",
                      vpt_dualbus_fusion="concat_gated",
                      vpt_mode="context", vpt_base_mode="legacy", prompt_head_mode="cls",
                      vpt_generator="pool", vpt_update="base",
                      viapt_mode="off", viapt_generator_arch="conv3d", viapt_memory="none",
                      viapt_pca_dim=128, viapt_sample_mode="fixed", viapt_kl_beta=0.0,
                      viapt_instance_prompts=3,
                      viapt_update="base", viapt_phase_schedule="one_phase",
                      viapt_phase1_end=10, viapt_phase2_end=20,
                      viapt_da_schedule="off", viapt_da_warmup_end=10,
                      use_ml=False, ml_beta=0.1, ml_lambda=0.1, ml_layers="deep_quarter",
                      ml_margin=0.1, ml_alpha=32.0, ml_feat="attn", ml_proxy="auto",
                      guided_prompts=None, ml_pool="tokens",
                      use_lora=False, lora_rank=4, lora_alpha=8.0, lora_targets=("q", "v")):
    """Dựng (model, adapter_cfg) khớp backbone. Chạy được cho vit_base/small/large/3dino.

    use_adapter=False -> LINEAR PROBE (backbone frozen + head, KHÔNG DenseBranch) — baseline
    để đo "sàn" của encoder, mẫu số cho delta của DenseBus.

    conv_mode/conv_factorized/adapter_scale*/adapter_in_ln = Tier-1 (mặc định = hành vi cũ).
    adapter_variant/conv_extra/use_vpt/use_lora = v4.x (mặc định = hành vi cũ).
    """
    dim, depth = resolve_backbone_dims(run_cfg)
    adapter_cfg = DenseAdapterCfg(
        depth=depth, dim=dim, patch_grid=patch_grid, dp=dp,
        dense_mode=dense_mode, dense_mix=dense_mix, dense_W_init=dense_W_init,
        conv_mode=conv_mode, conv_factorized=conv_factorized,
        adapter_scale=adapter_scale, adapter_scale_learn=adapter_scale_learn,
        adapter_in_ln=adapter_in_ln,
        adapter_variant=adapter_variant, conv_extra=conv_extra,
    ).validate()
    model = EvikoConvModel(
        adapter_cfg=adapter_cfg,
        num_classes=run_cfg.num_classes,
        pool=run_cfg.pool,
        head_type=run_cfg.head_type,
        backbone=run_cfg.backbone,
        pretrained_path=run_cfg.pretrained_path,
        freeze_backbone=run_cfg.freeze_backbone,
        use_adapter=use_adapter,
        head_dropout=getattr(run_cfg, "head_dropout", 0.0),
        adapter_layers=getattr(run_cfg, "adapter_layers", "all"),
        use_vpt=use_vpt, vpt_len=vpt_len, vpt_ctx=vpt_ctx,
        vpt_share_up=vpt_share_up, vpt_pool=vpt_pool, vpt_dualbus_fusion=vpt_dualbus_fusion, vpt_mode=vpt_mode,
        vpt_base_mode=vpt_base_mode, prompt_head_mode=prompt_head_mode,
        vpt_generator=vpt_generator, vpt_update=vpt_update,
        viapt_mode=viapt_mode, viapt_generator_arch=viapt_generator_arch,
        viapt_memory=viapt_memory, viapt_pca_dim=viapt_pca_dim,
        viapt_sample_mode=viapt_sample_mode, viapt_kl_beta=viapt_kl_beta,
        viapt_instance_prompts=viapt_instance_prompts,
        viapt_update=viapt_update, viapt_phase_schedule=viapt_phase_schedule,
        viapt_phase1_end=viapt_phase1_end, viapt_phase2_end=viapt_phase2_end,
        viapt_da_schedule=viapt_da_schedule, viapt_da_warmup_end=viapt_da_warmup_end,
        use_ml=use_ml, ml_beta=ml_beta, ml_lambda=ml_lambda, ml_layers=ml_layers,
        ml_margin=ml_margin, ml_alpha=ml_alpha, ml_feat=ml_feat, ml_proxy=ml_proxy,
        guided_prompts=guided_prompts, ml_pool=ml_pool,
        use_lora=use_lora, lora_rank=lora_rank, lora_alpha=lora_alpha, lora_targets=lora_targets,
    )
    return model, adapter_cfg

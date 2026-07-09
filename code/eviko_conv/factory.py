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
                      adapter_scale=1.0, adapter_scale_learn=False, adapter_in_ln=False):
    """Dựng (model, adapter_cfg) khớp backbone. Chạy được cho vit_base/small/large/3dino.

    use_adapter=False -> LINEAR PROBE (backbone frozen + head, KHÔNG DenseBranch) — baseline
    để đo "sàn" của encoder, mẫu số cho delta của DenseBus.

    conv_mode/conv_factorized/adapter_scale*/adapter_in_ln = Tier-1 upgrade (mặc định = hành vi cũ).
    """
    dim, depth = resolve_backbone_dims(run_cfg)
    adapter_cfg = DenseAdapterCfg(
        depth=depth, dim=dim, patch_grid=patch_grid, dp=dp,
        dense_mode=dense_mode, dense_mix=dense_mix, dense_W_init=dense_W_init,
        conv_mode=conv_mode, conv_factorized=conv_factorized,
        adapter_scale=adapter_scale, adapter_scale_learn=adapter_scale_learn,
        adapter_in_ln=adapter_in_ln,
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
    )
    return model, adapter_cfg

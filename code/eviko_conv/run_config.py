"""Cấu hình run cho EViKO-Conv (v4). Tách khỏi DenseAdapterCfg (chỉ lo adapter).

Đường dẫn mặc định = server (trùng v3). Backbone/head/loss là flag để quét ablation.
"""

from dataclasses import dataclass

from .config import DenseAdapterCfg
from .data import DEFAULT_CSV, DEFAULT_DATA_ROOT


@dataclass
class RunConfig:
    # ===== data (trùng v3) =====
    csv_path: str = DEFAULT_CSV
    data_root: str = DEFAULT_DATA_ROOT
    pretrained_path: str = "/network-volume/hieupt-data/pretrained/vit_base_patch16_224_in21k.pth"
    out_dir: str = "/network-volume/hieupt-data/output/eviko_conv_v4"
    mode: str = "ordinal"                 # ordinal | diagnosis | detection
    num_classes: int = 5

    # ===== loaders =====
    train_bs: int = 8                     # 40GB: nâng 24-32; 20GB: giữ 8 + grad checkpointing
    eval_bs: int = 4
    num_workers: int = 16                 # 128-core server: 16-32

    # ===== model =====
    backbone: str = "vit_base"            # vit_base | vit_small | vit_large | vit_3dino(stub)
    pool: str = "cls"                     # cls | mean
    head_type: str = "softmax"            # softmax | corn
    loss_type: str = "focal"              # focal | ce | ordinal_ce | corn
    ordinal_squared: bool = True          # E3: (k-y)^2 (khớp QWK) vs |k-y|
    adapter_layers: str = "all"           # E6: all | deep_half | shallow_half (đặt adapter ở đâu)
    freeze_backbone: bool = True

    # ===== train =====
    epochs: int = 30
    lr: float = 1e-4
    max_lr: float = 3e-4
    weight_decay: float = 0.0             # 0 = Adam cũ; >0 = AdamW (chống overfit, gợi ý 0.05)
    pct_start: float = 0.2
    patience: int = 10
    seed: int = 42
    grad_clip: float = 1.0
    focal_gamma: float = 1.2
    head_dropout: float = 0.0             # dropout trước Linear head (chống overfit)
    early_stop_metric: str = "accuracy"   # accuracy | kappa
    use_adapter: bool = True              # False = linear probe (backbone frozen + head)

    def validate(self):
        assert self.mode in {"ordinal", "diagnosis", "detection"}
        assert self.pool in {"cls", "mean"}
        assert self.head_type in {"softmax", "corn"}
        assert self.loss_type in {"focal", "ce", "ordinal_ce", "corn"}
        assert self.adapter_layers in {"all", "deep_half", "shallow_half"}
        # CORN đi cặp head+loss
        if self.head_type == "corn" or self.loss_type == "corn":
            assert self.head_type == "corn" and self.loss_type == "corn", \
                "CORN phải bật cả head_type='corn' LẪN loss_type='corn'"
        # ordinal_ce dùng head softmax (num_classes logits)
        if self.loss_type == "ordinal_ce":
            assert self.head_type == "softmax", "ordinal_ce yêu cầu head_type='softmax'"
        return self


def default_adapter_cfg(run_cfg: RunConfig) -> DenseAdapterCfg:
    """Adapter cfg khớp backbone (dim/depth). Mặc định: full + weighted_sum + dp16 + multiscale."""
    from .backbone import VIT_CFG
    vc = VIT_CFG.get(run_cfg.backbone, VIT_CFG["vit_base"])
    return DenseAdapterCfg(
        depth=vc["depth"],
        dim=vc["dim"],
        patch_grid=(10, 10, 10),
        dp=16,
        dense_mode="full",
        dense_mix="weighted_sum",
    ).validate()

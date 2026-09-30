"""Cấu hình run cho EViKO-Conv (v4). Tách khỏi DenseAdapterCfg (chỉ lo adapter).

Đường dẫn mặc định = server (trùng v3). Backbone/head/loss là flag để quét ablation.
"""

from dataclasses import dataclass
import os

from .config import DenseAdapterCfg
from .data import DEFAULT_CSV, DEFAULT_DATA_ROOT


@dataclass
class RunConfig:
    # ===== data (trùng v3) =====
    csv_path: str = DEFAULT_CSV
    data_root: str = DEFAULT_DATA_ROOT
    pretrained_path: str = os.environ.get(
        "EVK_VITB", "/network-volume/pretrained/vit_base_patch16_224_in21k.pth"
    )
    out_dir: str = os.environ.get("EVK_OUTPUT_ROOT", "/network-volume/evk/output")
    mode: str = "ordinal"                 # ordinal | diagnosis | detection
    num_classes: int = 5

    # ===== loaders =====
    train_bs: int = 8                     # micro-batch THẬT nạp lên GPU
    eval_bs: int = 4
    num_workers: int = 4                  # current server: 4 train workers; loaders derive 2 for eval
    # effective batch = train_bs * grad_accum. 3dino không vừa bs=8 trên slice 20GB
    # (đo: bs=8 OOM cả FP32 lẫn BF16) -> dùng train_bs=4 + grad_accum=2.
    grad_accum: int = 1
    # AMP bfloat16. LƯU Ý: với 3dino (309M param, phần lớn ĐÓNG BĂNG) AMP làm TỐN THÊM
    # bộ nhớ (13.55GB vs 11.90GB ở bs=4) vì phải giữ thêm bản sao bf16 của trọng số.
    amp: bool = False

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
    stop_after_epoch: int = 0      # 0=full; >0 stop while OneCycle still uses epochs horizon
    lr: float = 1e-4
    max_lr: float = 3e-4
    weight_decay: float = 0.0             # 0 = Adam cũ; >0 = AdamW (chống overfit, gợi ý 0.05)
    pct_start: float = 0.2
    patience: int = 10
    min_epochs_before_early_stop: int = 25
    seed: int = 42
    grad_clip: float = 1.0
    focal_gamma: float = 1.2
    head_dropout: float = 0.0             # dropout trước Linear head (chống overfit)
    early_stop_metric: str = "accuracy"   # accuracy | kappa
    use_adapter: bool = True              # False = linear probe (backbone frozen + head)
    resume: bool = False                  # True = tiếp tục từ last.pt nếu có (chống mất tiến độ khi bị kill)
    kshot: int = 0                        # A4: >0 -> few-shot, lấy K mẫu/lớp cho train (0 = full)

    # ===== faithful ViaPT / named project hybrids =====
    viapt_mode: str = "off"              # off|current|static|c1|c2|c3|c4|c5|c6
    viapt_generator_arch: str = "conv3d"  # conv3d|conv1d|mlp
    viapt_memory: str = "none"           # none|full_output|generated_delta
    viapt_pca_dim: int = 128
    viapt_sample_mode: str = "fixed"     # deterministic|fixed|random
    viapt_kl_beta: float = 0.0
    viapt_instance_prompts: int = 3       # lambda; total ViaPT prompts remain vpt_len=5
    viapt_update: str = "base"           # base|scalar|gru_no_replace|gru_replace
    viapt_phase_schedule: str = "one_phase"  # one_phase|e1|e2
    viapt_phase1_end: int = 10
    viapt_phase2_end: int = 20
    viapt_da_schedule: str = "off"        # off|always|warmup
    viapt_da_warmup_end: int = 10
    viapt_max_pca_samples: int = 2048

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
        assert self.viapt_mode in {"off", "current", "static", "c1", "c2", "c3", "c4", "c5", "c6"}
        assert self.viapt_generator_arch in {"conv3d", "conv1d", "mlp"}
        assert self.viapt_memory in {"none", "full_output", "generated_delta"}
        assert self.viapt_sample_mode in {"deterministic", "fixed", "random"}
        assert 1 <= self.viapt_instance_prompts <= 5
        assert self.viapt_update in {"base", "scalar", "gru_no_replace", "gru_replace"}
        assert self.viapt_phase_schedule in {"one_phase", "e1", "e2"}
        assert self.viapt_da_schedule in {"off", "always", "warmup"}
        assert self.viapt_pca_dim >= 0
        assert self.viapt_phase1_end >= 0 and self.viapt_phase2_end >= self.viapt_phase1_end
        assert self.viapt_max_pca_samples > 0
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

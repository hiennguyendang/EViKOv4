"""Cấu hình cho khối dense conv-adapter (đợt lõi)."""

from dataclasses import dataclass


@dataclass
class DenseAdapterCfg:
    # ===== backbone / lưới token =====
    depth: int = 12                       # số layer ViT
    dim: int = 768                        # D: chiều embedding backbone
    patch_grid: tuple = (10, 10, 10)      # (D', H', W') -> 1000 patch token (CHỐT)
    # CLS token nằm ngoài lưới: tổng token N = 1 + prod(patch_grid)

    # ===== bottleneck adapter =====
    dp: int = 16                          # conv_dim = chiều bottleneck (bus chạy ở đây).
    #                                       hyperparam để sweep: 16 mặc định, 24-32 nếu underfit.
    #                                       KHÔNG tái lập tầng trung gian 32 (gộp down 768->dp 1 tầng).
    dropout: float = 0.1

    # ===== conv multi-scale (gập được khi inference) =====
    conv_scales: tuple = (1, 2, 3)        # dilation 3 nhánh Conv3d k=3 -> reparam thành 1 conv k=7

    # ===== attention theo nhánh (FIX trục pre/post) =====
    # pre-adapter  (song song attention) = conv + channel-attn
    # post-adapter (song song FFN)       = conv + spatial-attn
    channel_reduction: int = 2
    spatial_kernel: int = 7

    # ===== dense inter-layer bus =====
    dense_mode: str = "full"              # {"none", "adjacent", "full"} — cờ tường minh
    dense_mix: str = "weighted_sum"       # {"weighted_sum", "concat"} — concat = nhánh ablation/legacy
    dense_W_init: str = "zeros"           # "zeros" -> softmax uniform; "favor_adjacent" tuỳ chọn
    dense_sparsify: bool = False          # prune link W nhỏ sau khi train
    dense_sparsify_thresh: float = 0.05

    # ===== suy luận =====
    deploy: bool = False                  # True -> dùng conv k=7 đã reparameterize

    # ===== Tier-1 upgrades (từ research ConvPass/Mona/Med-Adapter) =====
    # MẶC ĐỊNH = HÀNH VI CŨ. Chỉ bật qua flag -> lõi dense + test không đổi.
    conv_mode: str = "dilated"            # {"dilated","multikernel"} — E4 (Mona 3/5/7)
    conv_factorized: bool = False         # E5: tách kxkxk -> 1xkxk + kx1x1 (hợp MRI anisotropic)
    adapter_scale: float = 1.0            # E1: scaling factor s (ConvPass); 1.0 = no-op
    adapter_scale_learn: bool = False     # E1: True -> s học được (khởi tạo = adapter_scale)
    adapter_in_ln: bool = False           # E2: Mona scaled-LayerNorm input (x̂=s1·LN(x)+s2·x)

    # ===== Tier-2/3 upgrades (v4.x) — MẶC ĐỊNH = HÀNH VI CŨ. Opt-in qua flag. =====
    adapter_variant: str = "dense"        # {"dense","arc"} — M1 ARC: chia sẻ down/up + coeff per-layer
    conv_extra: str = "none"              # {"none","triplane","freqgate"} — A1/A2 nhánh song song trong adapter

    def n_patch(self) -> int:
        d, h, w = self.patch_grid
        return d * h * w

    def validate(self):
        assert self.dense_mode in {"none", "adjacent", "full"}
        assert self.dense_mix in {"weighted_sum", "concat"}
        assert self.dense_W_init in {"zeros", "favor_adjacent"}
        assert self.conv_mode in {"dilated", "multikernel"}
        assert self.adapter_variant in {"dense", "arc"}
        assert self.conv_extra in {"none", "triplane", "freqgate"}
        assert self.dp > 0 and self.dim > 0 and self.depth > 0
        return self

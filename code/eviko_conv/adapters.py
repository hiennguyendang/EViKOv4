"""Adapter conv-bypass cho EViKO-Conv (đợt lõi dense).

Quyết định đã chốt:
  (a) Bus CHỈ mang 1000 patch token (loại CLS). CLS đi riêng theo dòng residual.
  (b) Bottleneck đẩy lên bus = `a` (SAU conv+attn), append sau khi đã cộng dense_in vào g.
  (c) down 768->dp gộp 1 tầng (bỏ tầng trung gian 32).
"""

import torch
import torch.nn as nn


# ============================================================
# Khối cơ bản
# ============================================================
class QuickGELU(nn.Module):
    """Xấp xỉ GELU nhanh."""

    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class ChannelAttention3D(nn.Module):
    """Channel attention cho feature 3D (CBAM-style)."""

    def __init__(self, in_channels, reduction_ratio=2):
        super().__init__()
        reduced = max(in_channels // reduction_ratio, 1)
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        self.mlp = nn.Sequential(
            nn.Conv3d(in_channels, reduced, 1, bias=False),
            QuickGELU(),
            nn.Conv3d(reduced, in_channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return x * self.sigmoid(avg_out + max_out)


class SpatialAttention3D(nn.Module):
    """Spatial attention cho feature 3D (CBAM-style)."""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv3d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
        nn.init.xavier_uniform_(self.conv.weight)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        descriptor = torch.cat([avg_out, max_out], dim=1)
        return x * self.sigmoid(self.conv(descriptor))


# ============================================================
# Multi-scale conv 3³ + dilated -> reparameterize thành 1 conv k=7
# ============================================================
class MultiScaleConv3d(nn.Module):
    """3 nhánh Conv3d k=3, dilation {1,2,3}, cộng lại. Tuyến tính -> gập 1 conv k=7.

    Lưới chỉ 10^3 nên 3 nhánh đủ phủ receptive field; conv thuần (không BN) để gập sạch.
    """

    def __init__(self, dp, dilations=(1, 2, 3), mode="dilated", factorized=False):
        super().__init__()
        self.dp = dp
        self.dilations = tuple(dilations)
        self.mode = mode
        self.factorized = factorized
        # E4: 'multikernel' -> kernel thật 3/5/7 (Mona); 'dilated' -> k=3 dilation 1/2/3 (mặc định cũ).
        kernels = (3, 5, 7) if mode == "multikernel" else (3,) * len(self.dilations)
        dils = (1, 1, 1) if mode == "multikernel" else self.dilations

        def _make(k, d):
            # E5: factorized -> 1×k×k (trong-lát) nối tiếp k×1×1 (liên-lát) để giảm param + hợp anisotropy.
            if factorized:
                pk = ((k - 1) // 2) * d
                return nn.Sequential(
                    nn.Conv3d(dp, dp, (1, k, k), padding=(0, pk, pk), dilation=(1, d, d)),
                    nn.Conv3d(dp, dp, (k, 1, 1), padding=(pk, 0, 0), dilation=(d, 1, 1)),
                )
            return nn.Conv3d(dp, dp, kernel_size=k, padding=((k - 1) // 2) * d, dilation=d)

        self.branches = nn.ModuleList([_make(k, d) for k, d in zip(kernels, dils)])
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        self.deployed = None  # conv k=7 sau khi reparameterize()

    def _is_standard(self):
        """True nếu là cấu hình gập-được mặc định (3 nhánh k=3 dilated, không factorized)."""
        return (self.mode == "dilated" and not self.factorized
                and all(getattr(b, "kernel_size", None) == (3, 3, 3) for b in self.branches))

    def forward(self, x):
        if self.deployed is not None:
            return self.deployed(x)
        out = self.branches[0](x)
        for b in self.branches[1:]:
            out = out + b(x)
        return out

    @torch.no_grad()
    def reparameterize(self):
        """Gập 3 nhánh dilated 3³ thành 1 Conv3d k=7 (CHỈ cho cấu hình mặc định).

        kernel 3 có tap-offset {-1,0,+1}; với dilation d các tap rơi vào chỉ số {3-d,3,3+d}
        trong lưới kernel 7³ (tâm = 3). Cộng trùng ở tâm; cộng cả bias.

        Biến thể multikernel/factorized KHÔNG gập (giữ forward đa nhánh) — chỉ ảnh hưởng tốc độ infer.
        """
        if not self._is_standard():
            return self  # bỏ qua gập cho biến thể mới; forward vẫn chạy đúng
        k = 7
        ks = max(2 * d + 1 for d in self.dilations)  # = 7 với dilation lớn nhất = 3
        assert ks == k, f"kernel gập kỳ vọng {k}, nhận {ks}"
        first = self.branches[0]
        fused = nn.Conv3d(first.in_channels, first.out_channels, kernel_size=k, padding=k // 2)
        fused = fused.to(first.weight.device, first.weight.dtype)
        W = torch.zeros_like(fused.weight)
        b = torch.zeros_like(fused.bias)
        center = k // 2
        for conv, d in zip(self.branches, self.dilations):
            idx = [center - d, center, center + d]
            for oi in range(3):
                for oj in range(3):
                    for ok in range(3):
                        W[:, :, idx[oi], idx[oj], idx[ok]] += conv.weight[:, :, oi, oj, ok]
            b += conv.bias
        fused.weight.copy_(W)
        fused.bias.copy_(b)
        self.deployed = fused
        return self


# ============================================================
# Adapter conv-bypass theo nhánh
# ============================================================
class DenseConvAdapter(nn.Module):
    """Một adapter conv-bypass (pre hoặc post).

    branch='pre'  -> conv + channel-attn (song song attention)
    branch='post' -> conv + spatial-attn (song song FFN)

    forward(x_norm, dense_in, concat_prev) -> (up, bottleneck_patch)
      x_norm:      (B, N, D)   N = 1(CLS) + n_patch
      dense_in:    (B, n_patch, dp) | None   (chỉ ở dense_mix='weighted_sum')
      concat_prev: (B, n_patch, K*dp) | None (chỉ ở dense_mix='concat')
      up:          (B, N, D)   residual cộng vào dòng chính (zero-init -> identity tại init)
      bottleneck:  (B, n_patch, dp)  = `a` SAU conv+attn (đẩy lên bus)
    """

    def __init__(self, cfg, branch: str, extra_in: int = 0):
        super().__init__()
        assert branch in {"pre", "post"}
        self.branch = branch
        self.dp = cfg.dp
        self.grid = cfg.patch_grid
        self.n_patch = cfg.n_patch()

        self.down = nn.Linear(cfg.dim + extra_in, cfg.dp)  # gộp 1 tầng (c)
        self.act = QuickGELU()
        self.conv = MultiScaleConv3d(cfg.dp, cfg.conv_scales,
                                     mode=getattr(cfg, "conv_mode", "dilated"),
                                     factorized=getattr(cfg, "conv_factorized", False))
        if branch == "pre":
            self.attn = ChannelAttention3D(cfg.dp, cfg.channel_reduction)
        else:
            self.attn = SpatialAttention3D(cfg.spatial_kernel)
        self.up = nn.Linear(cfg.dp, cfg.dim)
        self.drop = nn.Dropout(cfg.dropout)

        # E1: scaling factor s (ConvPass). Mặc định 1.0 cố định = no-op.
        s_init = float(getattr(cfg, "adapter_scale", 1.0))
        if getattr(cfg, "adapter_scale_learn", False):
            self.scale = nn.Parameter(torch.tensor(s_init))
        else:
            self.register_buffer("scale", torch.tensor(s_init))
        # E2: Mona scaled-LayerNorm input (mặc định tắt).
        self.in_ln = None
        if getattr(cfg, "adapter_in_ln", False):
            self.in_ln = nn.LayerNorm(cfg.dim)
            self.in_s1 = nn.Parameter(torch.tensor(1.0))
            self.in_s2 = nn.Parameter(torch.tensor(0.0))

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)  # zero-init -> output = 0 tại init (identity với backbone)
        nn.init.zeros_(self.up.bias)

    # --- reshape helpers (chỉ cho phần patch; CLS xử lý riêng) ---
    def _patch_to_3d(self, patch_tokens):
        B = patch_tokens.shape[0]
        d, h, w = self.grid
        return patch_tokens.reshape(B, d, h, w, self.dp).permute(0, 4, 1, 2, 3).contiguous()

    def _patch_to_seq(self, vol):
        B = vol.shape[0]
        return vol.permute(0, 2, 3, 4, 1).reshape(B, self.n_patch, self.dp)

    def forward(self, x_norm, dense_in=None, concat_prev=None):
        B, N, _ = x_norm.shape

        # E2: Mona scaled-LayerNorm input (chỉ khi bật) — chỉnh phân phối input từ tầng frozen.
        if self.in_ln is not None:
            x_norm = self.in_s1 * self.in_ln(x_norm) + self.in_s2 * x_norm

        # nhánh ablation concat: ghép prev (patch-only) vào input trước down; CLS-slot = 0
        if concat_prev is not None:
            K_dp = concat_prev.shape[-1]
            prev_full = x_norm.new_zeros(B, N, K_dp)
            prev_full[:, 1:, :] = concat_prev
            x_norm = torch.cat([x_norm, prev_full], dim=-1)

        g = self.act(self.down(x_norm))           # (B, N, dp)
        cls_g = g[:, :1, :]                        # (B, 1, dp)   -> CLS đi riêng
        patch_g = g[:, 1:, :]                      # (B, n_patch, dp)

        # weighted-sum: cộng dense_in vào phần patch SAU down, TRƯỚC conv (dim-constant)
        if dense_in is not None:
            patch_g = patch_g + dense_in

        # conv + attn cho patch (3D) và CLS (1x1x1) riêng
        vol = self.attn(self.conv(self._patch_to_3d(patch_g)))
        a_patch = self._patch_to_seq(vol)          # (B, n_patch, dp)  <- bottleneck đẩy lên bus (b)

        cls_vol = self.attn(self.conv(cls_g.reshape(B, self.dp, 1, 1, 1)))
        a_cls = cls_vol.reshape(B, 1, self.dp)

        a = torch.cat([a_cls, a_patch], dim=1)     # (B, N, dp)
        up = self.up(self.drop(a)) * self.scale    # E1: scaling s; dropout chỉ trên dòng residual

        return up, a_patch

"""v4.1 / M1 — ARC: chia sẻ down/up giữa các layer + hệ số re-compose per-layer.

Đối chứng với DenseBus: DenseBus fuse *feature* liên tầng; ARC chia sẻ *tham số* down/up cho MỌI layer,
mỗi layer chỉ học 1 vector scale + shift thấp chiều (dp) để "re-compose" → param cực ít, layer-adaptive.

Interface trùng `DenseBranch`: `.layer(l, x_norm, history)->up`, `.get_weight_matrix()`,
`.apply_sparsify()`, `.reparameterize()`. KHÔNG dùng DenseBus (đây là hướng thay thế). up zero-init → identity.
Tái dùng `MultiScaleConv3d`/CBAM từ lõi `adapters.py` (import, KHÔNG sửa).
"""

import torch
import torch.nn as nn

from ..adapters import MultiScaleConv3d, ChannelAttention3D, SpatialAttention3D, QuickGELU


class _ArcShared(nn.Module):
    """down/conv/attn/up dùng chung mọi layer."""

    def __init__(self, cfg, branch):
        super().__init__()
        self.dp = cfg.dp
        self.grid = cfg.patch_grid
        self.n_patch = cfg.n_patch()
        self.down = nn.Linear(cfg.dim, cfg.dp)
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
        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)      # zero-init -> identity tại init
        nn.init.zeros_(self.up.bias)

    def _patch_to_3d(self, patch_tokens):
        B = patch_tokens.shape[0]
        d, h, w = self.grid
        return patch_tokens.reshape(B, d, h, w, self.dp).permute(0, 4, 1, 2, 3).contiguous()

    def _patch_to_seq(self, vol):
        B = vol.shape[0]
        return vol.permute(0, 2, 3, 4, 1).reshape(B, self.n_patch, self.dp)


class ArcDenseBranch(nn.Module):
    """1 trục adapter kiểu ARC (share weight)."""

    def __init__(self, cfg, branch: str):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.branch = branch
        self.depth = cfg.depth
        self.dp = cfg.dp
        self.n_patch = cfg.n_patch()
        self.shared = _ArcShared(cfg, branch)
        # re-compose per-layer: scale (khởi tạo 0 -> nhân (1+0)=1) + shift (0)
        self.coef = nn.Parameter(torch.zeros(cfg.depth, cfg.dp))
        self.shift = nn.Parameter(torch.zeros(cfg.depth, cfg.dp))
        # E1 scaling s (tái dùng)
        s_init = float(getattr(cfg, "adapter_scale", 1.0))
        if getattr(cfg, "adapter_scale_learn", False):
            self.scale = nn.Parameter(torch.tensor(s_init))
        else:
            self.register_buffer("scale", torch.tensor(s_init))
        # E2 Mona LN input (tùy chọn)
        self.in_ln = None
        if getattr(cfg, "adapter_in_ln", False):
            self.in_ln = nn.LayerNorm(cfg.dim)
            self.in_s1 = nn.Parameter(torch.tensor(1.0))
            self.in_s2 = nn.Parameter(torch.tensor(0.0))

    def layer(self, layer_idx, x_norm, history=None):
        s = self.shared
        if self.in_ln is not None:
            x_norm = self.in_s1 * self.in_ln(x_norm) + self.in_s2 * x_norm
        B = x_norm.shape[0]
        g = s.act(s.down(x_norm))                                  # (B,N,dp)
        g = g * (1.0 + self.coef[layer_idx]) + self.shift[layer_idx]   # re-compose per-layer
        cls_g = g[:, :1, :]
        patch_g = g[:, 1:, :]
        vol = s.attn(s.conv(s._patch_to_3d(patch_g)))
        a_patch = s._patch_to_seq(vol)
        cls_vol = s.attn(s.conv(cls_g.reshape(B, self.dp, 1, 1, 1)))
        a_cls = cls_vol.reshape(B, 1, self.dp)
        a = torch.cat([a_cls, a_patch], dim=1)
        up = s.up(s.drop(a)) * self.scale
        return up

    # --- interface parity (ARC không có bus) ---
    def get_weight_matrix(self):
        return None

    def apply_sparsify(self, thresh):
        return None

    def reparameterize(self):
        self.shared.conv.reparameterize()
        return self


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from eviko_conv.config import DenseAdapterCfg
    cfg = DenseAdapterCfg(depth=6, dim=64, dp=8, patch_grid=(4, 4, 4), adapter_variant="arc").validate()
    br = ArcDenseBranch(cfg, "pre")
    N = 1 + cfg.n_patch()
    x = torch.randn(2, N, cfg.dim)
    hist = []
    for l in range(cfg.depth):
        up = br.layer(l, x, hist)
        assert up.shape == (2, N, cfg.dim), up.shape
        assert torch.allclose(up, torch.zeros_like(up)), f"identity fail layer {l}"
    n_arc = sum(p.numel() for p in br.parameters() if p.requires_grad)
    from eviko_conv.dense import DenseBranch
    n_dense = sum(p.numel() for p in DenseBranch(cfg, "pre").parameters() if p.requires_grad)
    print(f"arc OK | ARC params={n_arc:,} < Dense params={n_dense:,} (share weight)")

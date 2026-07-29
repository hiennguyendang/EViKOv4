"""v4.3/v4.4 — adapter bọc thêm nhánh conv_extra song song (triplane / freqgate).

Subclass `DenseConvAdapter` (lõi KHÔNG sửa): thêm 1 nhánh global chạy song song `MultiScaleConv3d`,
cộng vào trước attn. Vì `up` zero-init nên identity-at-init vẫn giữ (bất kể nhánh extra).
`ExtDenseBranch` = `DenseBranch` nhưng dùng `ExtConvAdapter` (giữ nguyên logic DenseBus/history).
"""

import torch
import torch.nn as nn

from ..adapters import DenseConvAdapter
from ..dense import DenseBranch


def _build_extra(kind, dp, grid):
    if kind == "triplane":
        from .triplane import TriPlaneBranch
        return TriPlaneBranch(dp, grid=grid)
    if kind == "freqgate":
        from .freqconv import FreqGatedConv3d
        return FreqGatedConv3d(dp, grid=grid)
    raise ValueError(f"conv_extra không hỗ trợ: {kind}")


class ExtConvAdapter(DenseConvAdapter):
    """DenseConvAdapter + nhánh conv_extra (triplane/freqgate) song song conv, cộng trước attn."""

    def __init__(self, cfg, branch, extra_in=0):
        super().__init__(cfg, branch, extra_in=extra_in)
        self.extra = _build_extra(cfg.conv_extra, cfg.dp, cfg.patch_grid)

    def forward(self, x_norm, dense_in=None, concat_prev=None):
        B, N, _ = x_norm.shape
        if self.in_ln is not None:
            x_norm = self.in_s1 * self.in_ln(x_norm) + self.in_s2 * x_norm
        if concat_prev is not None:
            K_dp = concat_prev.shape[-1]
            prev_full = x_norm.new_zeros(B, N, K_dp)
            prev_full[:, 1:, :] = concat_prev
            x_norm = torch.cat([x_norm, prev_full], dim=-1)

        g = self.act(self.down(x_norm))
        cls_g = g[:, :1, :]
        patch_g = g[:, 1:, :]
        if dense_in is not None:
            patch_g = patch_g + dense_in

        pv = self._patch_to_3d(patch_g)
        vol = self.attn(self.conv(pv) + self.extra(pv))            # <-- nhánh extra song song
        a_patch = self._patch_to_seq(vol)

        cv = cls_g.reshape(B, self.dp, 1, 1, 1)
        cls_vol = self.attn(self.conv(cv) + self.extra(cv))
        a_cls = cls_vol.reshape(B, 1, self.dp)

        a = torch.cat([a_cls, a_patch], dim=1)
        up = self.up(self.drop(a)) * self.scale
        return up, a_patch


class ExtDenseBranch(DenseBranch):
    """DenseBranch dùng ExtConvAdapter (giữ nguyên DenseBus/history của lõi)."""

    def __init__(self, cfg, branch):
        super().__init__(cfg, branch)
        extra_in = self.K * self.dp if (self.mix == "concat" and self.mode != "none") else 0
        self.adapters = nn.ModuleList(
            [ExtConvAdapter(cfg, branch, extra_in=extra_in) for _ in range(self.depth)]
        )


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from eviko_conv.config import DenseAdapterCfg
    for kind in ["triplane", "freqgate"]:
        cfg = DenseAdapterCfg(depth=4, dim=48, dp=8, patch_grid=(4, 4, 4),
                              dense_mode="full", dense_mix="weighted_sum", conv_extra=kind).validate()
        br = ExtDenseBranch(cfg, "pre")
        N = 1 + cfg.n_patch()
        x = torch.randn(2, N, cfg.dim)
        hist = []
        for l in range(cfg.depth):
            up = br.layer(l, x, hist)
            assert up.shape == (2, N, cfg.dim), up.shape
            assert torch.allclose(up, torch.zeros_like(up)), f"identity fail {kind} layer {l}"
        print(f"adapters_ext OK ({kind}): up shape {tuple(up.shape)}, identity@init held")

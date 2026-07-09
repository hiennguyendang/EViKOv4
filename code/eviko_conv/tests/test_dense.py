"""Self-test cho lõi dense (chạy độc lập, không cần backbone/dữ liệu).

    cd /network-volume/hieupt-data/code && python -m eviko_conv.tests.test_dense

Kiểm:
  1. reparameterize(): fused conv k=7 ≡ tổng 3 nhánh dilated (allclose) — FIX#2.
  2. identity tại init: mọi `up` = 0 (zero-init up) -> model ≡ backbone đóng băng.
  3. shapes: weighted_sum vs concat, full vs adjacent — up (B,N,D), bottleneck (B,n_patch,dp).
  4. param count: weighted_sum(full) NHẸ hơn concat(full) (down giữ 768 vs phình K*dp).
  5. heatmap W: (L,L), mỗi hàng ℓ>0 softmax sum=1 trên j<ℓ.
  6. sparsify: prune link nhỏ -> mix_in vẫn chạy, link bị prune = 0.
  7. fix#1: adjacent giữ history tối đa 1 phần tử.
"""

import copy
import torch

from eviko_conv.config import DenseAdapterCfg
from eviko_conv.adapters import MultiScaleConv3d
from eviko_conv.dense import DenseBranch


def _cfg(**kw):
    # lưới nhỏ cho test nhanh; vẫn dùng patch_grid mặc định (10,10,10) nếu không override
    base = dict(depth=6, dim=64, dp=8, patch_grid=(4, 4, 4))
    base.update(kw)
    return DenseAdapterCfg(**base).validate()


def _count_trainable(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def _run_branch(branch, cfg, B=2):
    """Mô phỏng vòng forward: x cố định (không có attn/ffn), thu các `up`."""
    N = 1 + cfg.n_patch()
    x = torch.randn(B, N, cfg.dim)
    hist = []
    ups = []
    for l in range(cfg.depth):
        up = branch.layer(l, x, hist)  # standalone: x_norm = x (up=0 nên x không đổi)
        ups.append(up)
    return ups, hist


def test_reparameterize():
    torch.manual_seed(0)
    conv = MultiScaleConv3d(dp=8, dilations=(1, 2, 3))
    for shape in [(2, 8, 4, 4, 4), (2, 8, 1, 1, 1), (1, 8, 10, 10, 10)]:
        x = torch.randn(*shape)
        ref = sum(b(x) for b in conv.branches)
        conv.deployed = None
        conv2 = copy.deepcopy(conv)
        conv2.reparameterize()
        fused = conv2(x)
        assert torch.allclose(fused, ref, atol=1e-5), \
            f"reparameterize sai ở shape {shape}: max|Δ|={(fused-ref).abs().max().item():.2e}"
    print("[1] reparameterize: fused k=7 ≡ Σ nhánh dilated (atol 1e-5)  OK")


def test_identity_at_init():
    torch.manual_seed(0)
    cfg = _cfg(dense_mode="full", dense_mix="weighted_sum")
    branch = DenseBranch(cfg, "pre")
    ups, _ = _run_branch(branch, cfg)
    for l, up in enumerate(ups):
        assert torch.allclose(up, torch.zeros_like(up)), f"up layer {l} != 0 tại init"
    print("[2] identity tại init: mọi up == 0 (up zero-init)  OK")


def test_shapes():
    torch.manual_seed(0)
    B = 2
    for branch_name in ["pre", "post"]:
        for mode in ["none", "adjacent", "full"]:
            for mix in ["weighted_sum", "concat"]:
                cfg = _cfg(dense_mode=mode, dense_mix=mix)
                branch = DenseBranch(cfg, branch_name)
                ups, hist = _run_branch(branch, cfg, B)
                N = 1 + cfg.n_patch()
                for up in ups:
                    assert up.shape == (B, N, cfg.dim), f"up shape {up.shape}"
                if hist:
                    assert hist[-1].shape == (B, cfg.n_patch(), cfg.dp)
    print("[3] shapes: pre/post × {none,adjacent,full} × {weighted_sum,concat}  OK")


def test_param_count():
    cfg_ws = _cfg(dense_mode="full", dense_mix="weighted_sum")
    cfg_ct = _cfg(dense_mode="full", dense_mix="concat")
    p_ws = _count_trainable(DenseBranch(cfg_ws, "pre"))
    p_ct = _count_trainable(DenseBranch(cfg_ct, "pre"))
    assert p_ws < p_ct, f"weighted_sum ({p_ws}) phải nhẹ hơn concat ({p_ct})"
    print(f"[4] param: weighted_sum(full)={p_ws:,} < concat(full)={p_ct:,}  "
          f"(nhẹ hơn {100*(1-p_ws/p_ct):.1f}%)  OK")


def test_heatmap():
    torch.manual_seed(0)
    cfg = _cfg(dense_mode="full", dense_mix="weighted_sum")
    branch = DenseBranch(cfg, "pre")
    # cho W lệch khỏi 0 để kiểm softmax thực sự
    with torch.no_grad():
        branch.bus.W.add_(torch.randn_like(branch.bus.W))
    W = branch.get_weight_matrix()
    assert W.shape == (cfg.depth, cfg.depth)
    for l in range(1, cfg.depth):
        row = W[l, :l]
        assert torch.allclose(row.sum(), torch.tensor(1.0), atol=1e-5), \
            f"hàng {l} softmax không sum=1 (={row.sum().item()})"
    # tam giác trên + đường chéo phải là 0 hoặc NaN (không phải link hợp lệ)
    assert torch.nan_to_num(W.triu()).abs().sum() < 1e-5
    print("[5] heatmap W: (L,L), mỗi hàng ℓ>0 softmax sum=1 trên j<ℓ  OK")


def test_sparsify():
    torch.manual_seed(0)
    cfg = _cfg(dense_mode="full", dense_mix="weighted_sum")
    branch = DenseBranch(cfg, "pre")
    with torch.no_grad():
        branch.bus.W.add_(torch.randn_like(branch.bus.W) * 2)
    branch.apply_sparsify(thresh=0.2)
    # mix_in vẫn chạy sau prune
    B = 2
    hist = [torch.randn(B, cfg.n_patch(), cfg.dp) for _ in range(3)]
    out = branch.bus.mix_in(hist, layer_idx=3)
    assert out.shape == (B, cfg.n_patch(), cfg.dp)
    W = branch.get_weight_matrix()
    # các link còn lại (sau prune) vẫn softmax sum=1 trên hàng có ít nhất 1 link
    for l in range(1, cfg.depth):
        s = torch.nan_to_num(W[l, :l]).sum()
        assert s < 1e-5 or torch.allclose(s, torch.tensor(1.0), atol=1e-4), f"hàng {l} sum={s}"
    print("[6] sparsify: prune link nhỏ, mix_in vẫn chạy, hàng còn lại chuẩn hoá lại  OK")


def test_adjacent_history_trim():
    torch.manual_seed(0)
    cfg = _cfg(dense_mode="adjacent", dense_mix="weighted_sum")
    branch = DenseBranch(cfg, "pre")
    N = 1 + cfg.n_patch()
    x = torch.randn(2, N, cfg.dim)
    hist = []
    for l in range(cfg.depth):
        branch.layer(l, x, hist)
        assert len(hist) <= 1, f"adjacent giữ {len(hist)} phần tử (kỳ vọng <=1)"
    print("[7] fix#1: adjacent giữ history tối đa 1 phần tử  OK")


if __name__ == "__main__":
    test_reparameterize()
    test_identity_at_init()
    test_shapes()
    test_param_count()
    test_heatmap()
    test_sparsify()
    test_adjacent_history_trim()
    print("\n=== TẤT CẢ TEST DENSE PASS ===")

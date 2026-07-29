"""Standalone LoRA on the Q/V projections of a frozen ViT qkv Linear.

The ViT attention block uses a single fused projection
``blk.attn.qkv = nn.Linear(dim, 3*dim, bias=True)`` whose output is the
concatenation ``[q; k; v]`` (each of size ``dim``). This module adds low-rank
adapters (LoRA) onto chosen slices (default Q and V) *without* unfreezing the
backbone: only the LoRA A/B parameters are trainable.

Depends on ``torch`` only -- no EViKO imports.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# slice index (0=q, 1=k, 2=v) into the fused [q; k; v] output
_SLICE_INDEX = {"q": 0, "k": 1, "v": 2}


class LoRAQKV(nn.Module):
    """Wraps a frozen qkv Linear (dim -> 3*dim); adds low-rank LoRA to chosen slices (q/k/v).

    B matrix zero-init so at init output == frozen qkv (identity preserved).
    """

    def __init__(self, qkv_linear: nn.Linear, dim: int, rank: int = 4, alpha: float = 8.0,
                 targets=('q', 'v'), dropout: float = 0.0):
        super().__init__()
        self.dim = int(dim)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.targets = tuple(targets)

        # keep the frozen projection as a submodule and freeze its params
        self.qkv = qkv_linear
        self.qkv.requires_grad_(False)

        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0.0 else nn.Identity()

        # A: (rank x dim) with kaiming/normal init; B: (dim x rank) zero-init.
        # Registered as ParameterDicts so they are proper trainable submodule params.
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        for t in self.targets:
            if t not in _SLICE_INDEX:
                raise ValueError(f"unknown LoRA target {t!r}; expected one of {list(_SLICE_INDEX)}")
            A = nn.Parameter(torch.empty(self.rank, self.dim))
            nn.init.kaiming_uniform_(A, a=math.sqrt(5))
            B = nn.Parameter(torch.zeros(self.dim, self.rank))
            self.lora_A[t] = A
            self.lora_B[t] = B

    def forward(self, x):  # (B, N, dim) -> (B, N, 3*dim)
        base = self.qkv(x)

        delta = base.new_zeros(base.shape)
        xd = self.dropout(x)
        for t in self.targets:
            # (dropout(x) @ A^T) @ B^T * scale  -> (B, N, dim)
            update = F.linear(F.linear(xd, self.lora_A[t]), self.lora_B[t]) * self.scale
            idx = _SLICE_INDEX[t]
            delta[..., idx * self.dim:(idx + 1) * self.dim] = update

        return base + delta


def inject_lora_attention(backbone, rank=4, alpha=8.0, targets=('q', 'v'), dropout=0.0):
    """Replace blk.attn.qkv with LoRAQKV for every block in backbone.blocks (in place).

    Returns the list of newly-added trainable Parameters (the LoRA A/B).
    """
    new_params = []
    for blk in backbone.blocks:
        attn = blk.attn
        old_qkv = attn.qkv
        dim = old_qkv.in_features
        wrapped = LoRAQKV(old_qkv, dim=dim, rank=rank, alpha=alpha,
                          targets=targets, dropout=dropout)
        attn.qkv = wrapped
        for p in list(wrapped.lora_A.values()) + list(wrapped.lora_B.values()):
            new_params.append(p)
    return new_params


if __name__ == "__main__":
    torch.manual_seed(0)

    # --- LoRAQKV shape + identity-at-init ---
    q = nn.Linear(64, 192)
    w = LoRAQKV(q, dim=64, rank=4, targets=('q', 'v'))
    x = torch.randn(2, 10, 64)
    out = w(x)
    assert out.shape == (2, 10, 192), out.shape
    assert torch.allclose(w(x), q(x), atol=1e-6), "output must equal frozen qkv at init (B zero)"

    # frozen qkv should not require grad; LoRA params should
    assert not w.qkv.weight.requires_grad
    assert w.lora_A['q'].requires_grad and w.lora_B['q'].requires_grad

    # --- once B is filled, output must differ ---
    with torch.no_grad():
        w.lora_B['q'].copy_(torch.randn_like(w.lora_B['q']))
    assert not torch.allclose(w(x), q(x), atol=1e-6), "output must differ after B filled"

    # --- inject_lora_attention on a tiny fake backbone ---
    class FakeAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(64, 192)

    class FakeBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = FakeAttn()

    class FakeBackbone(nn.Module):
        def __init__(self, n=3):
            super().__init__()
            self.blocks = nn.ModuleList([FakeBlock() for _ in range(n)])

    bb = FakeBackbone(n=3)
    params = inject_lora_attention(bb, rank=4, alpha=8.0, targets=('q', 'v'))
    for blk in bb.blocks:
        assert isinstance(blk.attn.qkv, LoRAQKV), type(blk.attn.qkv)
    assert len(params) > 0, "expected non-empty LoRA param list"
    # 3 blocks * 2 targets * (A + B) = 12 params
    assert len(params) == 3 * 2 * 2, len(params)

    print("lora OK")

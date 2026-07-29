"""Context-Aware Visual Prompt generation for EViKO (VPT-deep).

Standalone module: depends ONLY on torch / torch.nn / torch.nn.functional.
Does NOT import from eviko_conv.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: F401  (kept for API completeness)


class AttnPool(nn.Module):
    """Learned attention pooling over the patch dim: (B, n, dp) -> (B, dp)."""

    def __init__(self, dp: int):
        super().__init__()
        self.score = nn.Linear(dp, 1)

    def forward(self, x):            # x: (B, n, dp)
        w = torch.softmax(self.score(x), dim=1)   # (B, n, 1)
        return (w * x).sum(dim=1)                 # (B, dp)


class VptPromptGen(nn.Module):
    """Generate M context-aware prompt tokens per layer for VPT-deep, reusing an up-proj (dp->dim).

    P_base (static per-layer anchor) + W_gen(ctx) (input-conditioned delta), both zero-init so at
    init the prompt == 0 (identity-friendly). ctx_dim = dp (local/densebus) or 2*dp (both).
    """

    def __init__(self, depth: int, dp: int, dim: int, M: int, ctx_dim: int, up_proj: nn.Linear = None):
        super().__init__()
        self.M, self.dp, self.dim, self.depth = M, dp, dim, depth
        self.P_base = nn.Parameter(torch.zeros(depth, M, dp))
        self.W_gen = nn.ModuleList([nn.Linear(ctx_dim, M * dp) for _ in range(depth)])
        for lin in self.W_gen:
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        if up_proj is not None:
            self.up = up_proj            # SHARED with the ConvPass adapter's up (dp->dim)
            self._own_up = False
        else:
            self.up = nn.Linear(dp, dim)
            # P_base and W_gen are both zero at init, so a non-zero projection
            # still produces an exactly-zero prompt (identity preserved).
            # Keeping this weight zero as well would make the whole no-share
            # branch dead: neither side could receive a first gradient.
            nn.init.xavier_uniform_(self.up.weight)
            nn.init.zeros_(self.up.bias)
            self._own_up = True

    def forward(self, l: int, ctx):       # ctx: (B, ctx_dim) -> (B, M, dim)
        B = ctx.shape[0]
        delta = self.W_gen[l](ctx).view(B, self.M, self.dp)
        p_bott = self.P_base[l].unsqueeze(0) + delta      # (B, M, dp)
        return self.up(p_bott)                            # (B, M, dim)


def freeze_generator(gen: VptPromptGen):
    """Freeze the ENTIRE generator: P_base and all W_gen params (requires_grad_(False))."""
    gen.P_base.requires_grad_(False)
    for lin in gen.W_gen:
        lin.requires_grad_(False)
    return gen


def freeze_context(gen: VptPromptGen):
    """Freeze ONLY the W_gen ModuleList (context-conditioned delta), leaving P_base trainable.

    Used for the `static` ablation: VPT tokens then behave like plain static VPT via P_base only.
    """
    for lin in gen.W_gen:
        lin.requires_grad_(False)
    return gen


# =========================================================================
# DA-VPT (Semantic-Guided VPT, arXiv 2505.23694) — raw VPT-Deep + metric loss
# =========================================================================
class RawDeepPrompts(nn.Module):
    """VPT-Deep chuẩn: mỗi tầng MỘT bộ M prompt học TRỰC TIẾP (KHÔNG generator, TÁCH khỏi adapter).

    prompt[l] (M, D). Output prompt bị bỏ sau attention (giống VPT-Deep). Đây là dạng để làm
    'proxy lớp' cho metric loss L_ML (proxy phải có danh tính bền → không thể là prompt sinh-động).
    """

    def __init__(self, depth: int, M: int, dim: int, std: float = 0.02):
        super().__init__()
        self.prompt = nn.Parameter(torch.empty(depth, M, dim))
        nn.init.trunc_normal_(self.prompt, std=std)
        self.M = M

    def layer(self, l: int, B: int):
        return self.prompt[l].unsqueeze(0).expand(B, -1, -1)      # (B, M, D)


def ordinal_prompt_classes(M: int, num_classes: int) -> torch.Tensor:
    """Gán prompt -> lớp theo trục ORDINAL (contiguous): prompt k -> lớp k*C//M. LongTensor (M,).

    C=5 lớp KL → clustering epoch-wise (DA-VPT) suy biến, thay bằng gán cố định theo grade
    (đơn giản + diễn giải: mỗi prompt gắn 1 độ KL). Cần M>=C để phủ hết lớp.
    """
    return torch.tensor([k * num_classes // M for k in range(M)], dtype=torch.long)


def prompt_class_mask(M: int, num_classes: int) -> torch.Tensor:
    """Initial contiguous ordinal class→prompt mapping, shape ``(M, C)``.

    Unlike ``ordinal_prompt_classes``, this representation supports ``M < C``:
    every class still owns a positive proxy, while one proxy may represent a
    contiguous group of KL grades.  Epoch-wise semantic k-means may replace
    this initialization during DA-VPT training.
    """
    if not 1 <= M <= num_classes:
        raise ValueError(f"guided prompts M must be in [1, {num_classes}], got {M}")
    mask = torch.zeros(M, num_classes, dtype=torch.bool)
    for class_idx in range(num_classes):
        prompt_idx = min(class_idx * M // num_classes, M - 1)
        mask[prompt_idx, class_idx] = True
    return mask


def proxy_anchor_loss(proxies, samples, sample_labels, proxy_classes,
                      margin: float = 0.1, alpha: float = 32.0):
    """Proxy-Anchor / smoothed-NCA (DA-VPT Eq.4). Kéo proxy lại gần token CÙNG lớp, đẩy xa khác lớp.

    proxies (M,D) = prompt; samples (T,D) = visual/CLS token; sample_labels (T,); proxy_classes (M,).
    Cosine trên vector đã L2-norm. LSE+_0 = log(1 + Σ exp). Trả scalar.
    """
    import torch.nn.functional as _F
    # Keep cosine/LSE in FP32 even under BF16 autocast; α=32 magnifies small
    # similarity errors and the exponential terms are the numerically risky part.
    p = _F.normalize(proxies.float(), dim=-1)
    x = _F.normalize(samples.float(), dim=-1)
    cos = p @ x.t()                                              # (M, T)
    if proxy_classes.ndim == 1:
        # Backward-compatible one-class-per-proxy representation.
        pos = proxy_classes[:, None] == sample_labels[None, :]
    elif proxy_classes.ndim == 2:
        # General DA-VPT semantic mapping: one proxy may cover many classes.
        pos = proxy_classes[:, sample_labels].to(dtype=torch.bool)
    else:
        raise ValueError("proxy_classes must be class ids (M,) or a class mask (M,C)")
    neg = ~pos
    pos_term = torch.log1p((torch.exp(-alpha * (cos - margin)) * pos).sum(dim=1))   # (M,)
    neg_term = torch.log1p((torch.exp( alpha * (cos + margin)) * neg).sum(dim=1))   # (M,)
    with_pos = pos.any(dim=1)
    n_wp = with_pos.sum().clamp(min=1)
    pos_loss = pos_term[with_pos].sum() / n_wp if with_pos.any() else proxies.new_zeros(())
    neg_loss = neg_term.sum() / proxies.shape[0]
    return pos_loss + neg_loss


if __name__ == "__main__":
    # --- basic gen: zero at init ---
    gen = VptPromptGen(depth=6, dp=8, dim=64, M=5, ctx_dim=8)
    ctx = torch.randn(2, 8)
    P = gen(0, ctx)
    assert P.shape == (2, 5, 64), P.shape
    assert torch.allclose(P, torch.zeros_like(P)), "prompt must be zero at init"
    # A private up-projection must preserve identity without killing gradients.
    P.sum().backward()
    assert gen.P_base.grad is not None and gen.P_base.grad.abs().sum() > 0
    assert gen.W_gen[0].weight.grad is not None and gen.W_gen[0].weight.grad.abs().sum() > 0

    # --- shared up-proj ---
    up = nn.Linear(8, 64)
    gen2 = VptPromptGen(6, 8, 64, 5, 16, up_proj=up)
    assert gen2(1, torch.randn(2, 16)).shape == (2, 5, 64)

    # --- attention pooling ---
    assert AttnPool(8)(torch.randn(2, 50, 8)).shape == (2, 8)

    # --- freeze_context: only W_gen frozen, P_base trainable ---
    freeze_context(gen)
    assert gen.P_base.requires_grad is True, "P_base must stay trainable"
    for lin in gen.W_gen:
        for p in lin.parameters():
            assert p.requires_grad is False, "W_gen must be frozen"

    print("vpt OK")

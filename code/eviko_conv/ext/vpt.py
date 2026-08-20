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
        self.last_entropy = None

    def forward(self, x):            # x: (B, n, dp)
        w = torch.softmax(self.score(x), dim=1)   # (B, n, 1)
        self.last_entropy = (-(w * w.clamp_min(1e-12).log()).sum(dim=1).mean()).detach()
        return (w * x).sum(dim=1)                 # (B, dp)


class VptPromptGen(nn.Module):
    """Generate M context-aware prompt tokens per layer for VPT-deep, reusing an up-proj (dp->dim).

    P_base (static per-layer anchor) + W_gen(ctx) (input-conditioned delta), both zero-init so at
    init the prompt == 0 (identity-friendly). ctx_dim = dp (local/densebus) or 2*dp (both).
    """

    def __init__(self, depth: int, dp: int, dim: int, M: int, ctx_dim: int,
                 up_proj: nn.Linear = None, no_base: bool = False):
        super().__init__()
        self.M, self.dp, self.dim, self.depth = M, dp, dim, depth
        self.no_base = bool(no_base)
        # G1/no-base is deliberately only an input-conditioned delta.  A linear
        # bias would be an unrequested static prompt, so it must be absent.
        self.P_base = None if self.no_base else nn.Parameter(torch.zeros(depth, M, dp))
        self.W_gen = nn.ModuleList([
            nn.Linear(ctx_dim, M * dp, bias=not self.no_base) for _ in range(depth)
        ])
        for lin in self.W_gen:
            nn.init.zeros_(lin.weight)
            if lin.bias is not None:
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
        if self.no_base:
            return self.up(delta)                         # (B, M, dim)
        p_bott = self.P_base[l].unsqueeze(0) + delta      # (B, M, dp)
        return self.up(p_bott)                            # (B, M, dim)


class SemanticPoolPromptGen(nn.Module):
    """No-bias pooled-context correction decoder for semantic D-space bases.

    ``B[l,m,D]`` is intentionally owned by ``RawDeepPrompts`` in the caller so
    the DA-VPT base keeps its standard truncated-normal initialization and can
    be used directly as the fixed semantic ML proxy.  This module owns only the
    patient-conditioned correction ``Delta = U_delta(W_gen(context))``.
    """

    def __init__(self, depth: int, dp: int, dim: int, M: int, ctx_dim: int,
                 up_proj: nn.Linear = None, use_rho: bool = False,
                 rho_init: float = 0.05):
        super().__init__()
        if not 0.0 < rho_init < 1.0:
            raise ValueError("rho_init must be in (0,1)")
        self.M, self.dp, self.dim, self.depth = M, dp, dim, depth
        self.W_gen = nn.ModuleList([
            nn.Linear(ctx_dim, M * dp, bias=False) for _ in range(depth)
        ])
        for layer in self.W_gen:
            nn.init.zeros_(layer.weight)
        if up_proj is not None:
            self.up = up_proj
            self._own_up = False
        else:
            self.up = nn.Linear(dp, dim)
            nn.init.xavier_uniform_(self.up.weight)
            nn.init.zeros_(self.up.bias)
            self._own_up = True
        if use_rho:
            init_theta = torch.logit(torch.tensor(float(rho_init)))
            self.theta_rho = nn.Parameter(torch.full((depth,), init_theta))
        else:
            self.register_parameter("theta_rho", None)

    def delta(self, l: int, context: torch.Tensor) -> torch.Tensor:
        batch = context.shape[0]
        latent = self.W_gen[l](context).view(batch, self.M, self.dp)
        return self.up(latent)

    def rho(self, l: int):
        return None if self.theta_rho is None else torch.sigmoid(self.theta_rho[l])


class SemanticCrossPromptGen(nn.Module):
    """Single-head r=dp prompt-wise cross-attention correction generator.

    Query comes only from the semantic D-space base.  Key/value come from
    causal adapter bottleneck tokens.  All candidate projections are bias-free
    so the dynamic correction cannot hide another static prompt term; the sole
    intentional bias is the GRU update gate, initialized near 0.1 as specified.
    """

    def __init__(self, depth: int, dp: int, dim: int, use_rho: bool = False,
                 rho_init: float = 0.05, update: str = "base", up_proj: nn.Linear = None):
        super().__init__()
        if update not in {"base", "scalar", "gru_no_replace", "gru_replace"}:
            raise ValueError(f"invalid cross update={update}")
        self.depth, self.dp, self.dim, self.r = depth, dp, dim, dp
        self.update = update
        self.base_norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(depth)])
        self.context_norm = nn.ModuleList([nn.LayerNorm(dp) for _ in range(depth)])
        self.W_q = nn.ModuleList([nn.Linear(dim, dp, bias=False) for _ in range(depth)])
        self.W_k = nn.ModuleList([nn.Linear(dp, dp, bias=False) for _ in range(depth)])
        self.W_v = nn.ModuleList([nn.Linear(dp, dp, bias=False) for _ in range(depth)])
        self.W_d = nn.ModuleList([
            nn.Linear(2 * dp if update.startswith("gru_") else dp, dp, bias=False)
            for _ in range(depth)
        ])
        self.W_b = nn.ModuleList([nn.Linear(dim, dp, bias=False) for _ in range(depth)])
        self.W_r = nn.ModuleList([nn.Linear(2 * dp, dp, bias=False) for _ in range(depth)])
        self.W_z = nn.ModuleList([nn.Linear(2 * dp, 1, bias=True) for _ in range(depth)])
        for group in (self.W_q, self.W_k, self.W_v, self.W_d, self.W_b, self.W_r):
            for layer in group:
                nn.init.xavier_uniform_(layer.weight)
        z_bias = torch.logit(torch.tensor(0.1))
        for layer in self.W_z:
            nn.init.zeros_(layer.weight)
            nn.init.constant_(layer.bias, float(z_bias))
        if up_proj is not None:
            self.up = up_proj
            self._own_up = False
        else:
            self.up = nn.Linear(dp, dim)
            nn.init.xavier_uniform_(self.up.weight)
            nn.init.zeros_(self.up.bias)
            self._own_up = True
        if use_rho or update == "scalar":
            init_theta = torch.logit(torch.tensor(float(rho_init)))
            self.theta_rho = nn.Parameter(torch.full((depth,), init_theta))
        else:
            self.register_parameter("theta_rho", None)

    def forward(self, l: int, base: torch.Tensor, tokens: torch.Tensor):
        """Return ``(prompt, delta, attention, update_gate)`` for one layer."""
        q = self.W_q[l](self.base_norm[l](base))
        h = self.context_norm[l](tokens)
        k, v = self.W_k[l](h), self.W_v[l](h)
        attn = torch.softmax((q @ k.transpose(-1, -2)) / (self.r ** 0.5), dim=-1)
        context = attn @ v
        gate = None
        if self.update.startswith("gru_"):
            b = self.W_b[l](self.base_norm[l](base))
            joined = torch.cat([b, context], dim=-1)
            reset = torch.sigmoid(self.W_r[l](joined))
            gate = torch.sigmoid(self.W_z[l](joined))
            latent = torch.tanh(self.W_d[l](torch.cat([reset * b, context], dim=-1)))
            delta = self.up(latent)
            prompt = (base + gate * delta if self.update == "gru_no_replace"
                      else (1.0 - gate) * base + gate * delta)
        else:
            latent = self.W_d[l](context)
            delta = self.up(latent)
            if self.update == "scalar":
                gate = torch.sigmoid(self.theta_rho[l]).view(1, 1, 1)
                prompt = base + gate * delta
            else:
                prompt = base + delta
        return prompt, delta, attn, gate


def freeze_generator(gen: VptPromptGen):
    """Freeze the ENTIRE generator: P_base and all W_gen params (requires_grad_(False))."""
    if gen.P_base is not None:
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

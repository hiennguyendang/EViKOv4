"""EvikoConvModel (v4) — ráp spine chạy được: frozen ViT + 2 DenseBranch (pre/post) + head.

Forward mỗi block:
    xn  = norm1(x); up_pre  = pre.layer(l, xn,  hist_pre);  x = x + attn(xn)  + up_pre
    xn2 = norm2(x); up_post = post.layer(l, xn2, hist_post); x = x + mlp(xn2)  + up_post
Vì `up` zero-init -> model ≡ backbone frozen tại init (identity), giống test_dense #2.
"""

import torch
import torch.nn as nn

from .config import DenseAdapterCfg
from .dense import DenseBranch
from .ext.branches import build_branch
from .backbone import build_backbone, build_3dino_backbone, load_inflated_state, VIT_CFG
from .heads import build_head


class EvikoConvModel(nn.Module):
    def __init__(
        self,
        adapter_cfg: DenseAdapterCfg,
        num_classes=5,
        pool="cls",
        head_type="softmax",
        backbone="vit_base",
        pretrained_path=None,
        freeze_backbone=True,
        in_ch=1,
        patch=(12, 16, 16),
        frame_patch=12,
        use_adapter=True,
        head_dropout=0.0,
        adapter_layers="all",
        # ---- v4.x opt-in (mặc định TẮT = hành vi cũ) ----
        use_vpt=False, vpt_len=5, vpt_ctx="densebus", vpt_share_up=True, vpt_pool="attn",
        vpt_mode="context",
        use_ml=False, ml_beta=0.1, ml_lambda=0.1, ml_layers="deep_quarter",
        ml_margin=0.1, ml_alpha=32.0, ml_feat="attn", ml_proxy="auto",
        guided_prompts=None, ml_pool="tokens",
        use_lora=False, lora_rank=4, lora_alpha=8.0, lora_targets=("q", "v"),
    ):
        super().__init__()
        adapter_cfg.validate()
        num_patches = adapter_cfg.n_patch()
        assert pool in {"cls", "mean"}
        self.use_adapter = use_adapter
        # E6: chọn tập layer bật adapter. deep_half/shallow_half theo depth backbone.
        depth = adapter_cfg.depth
        if adapter_layers == "deep_half":
            self._adapter_active = set(range(depth // 2, depth))
        elif adapter_layers == "shallow_half":
            self._adapter_active = set(range(depth // 2))
        else:
            self._adapter_active = set(range(depth))

        # backbone-agnostic. vit_3dino build+load ngay (weights quyết định kiến trúc).
        self._backbone_preloaded = False
        if backbone == "vit_3dino":
            self.backbone, bb_cfg = build_3dino_backbone(
                pretrained_path, in_ch=in_ch, patch=patch, num_patches=num_patches, frame_patch=frame_patch)
            self._backbone_preloaded = True
        else:
            self.backbone, bb_cfg = build_backbone(backbone, in_ch=in_ch, patch=patch, num_patches=num_patches)
        assert adapter_cfg.dim == bb_cfg["dim"], \
            f"adapter dim {adapter_cfg.dim} != backbone dim {bb_cfg['dim']} " \
            f"(với vit_3dino, dùng build_eviko_model()/factory để tự khớp dim/depth)"
        assert adapter_cfg.depth == bb_cfg["depth"], \
            f"adapter depth {adapter_cfg.depth} != backbone depth {bb_cfg['depth']}"

        # 2 trục adapter dùng chung cfg (read-only), khác nhau branch string.
        # use_adapter=False -> LINEAR PROBE: bỏ hẳn adapter, chỉ backbone frozen + head.
        if use_adapter:
            self.pre = build_branch(adapter_cfg, "pre")
            self.post = build_branch(adapter_cfg, "post")
        else:
            self.pre = None
            self.post = None

        self.head = build_head(head_type, adapter_cfg.dim, num_classes, dropout=head_dropout)
        self.pool = pool
        self.head_type = head_type
        self.freeze_backbone = freeze_backbone
        self._prompt_only_stage2 = False

        if pretrained_path is not None and not self._backbone_preloaded:
            import os
            if os.path.exists(pretrained_path):
                load_inflated_state(self.backbone, pretrained_path, frame_patch=frame_patch)
            else:
                print(f"[EvikoConvModel] ⚠️  pretrained không tồn tại: {pretrained_path} -> random init backbone")

        if self.freeze_backbone:
            self._freeze_backbone()

        # ---- v4.2 LoRA trên Q/V của MHSA frozen (inject SAU freeze -> A/B vẫn trainable) ----
        self.use_lora = use_lora
        if use_lora:
            from .ext.lora import inject_lora_attention
            inject_lora_attention(self.backbone, rank=lora_rank, alpha=lora_alpha,
                                  targets=tuple(lora_targets))

        # ---- VPT (opt-in): context (v4.5, generator từ bus) HOẶC raw (DA-VPT, prompt học thẳng) ----
        self.use_vpt = use_vpt
        self.vpt_ctx = vpt_ctx
        self.vpt_len = vpt_len
        self.vpt_mode = vpt_mode
        depth_ = adapter_cfg.depth
        self._vpt_active = set(range(depth_))
        if use_vpt and vpt_mode == "context":
            assert use_adapter, "VPT context cần use_adapter=True (context lấy từ bottleneck ConvPass)"
            assert adapter_cfg.adapter_variant == "dense", \
                "VPT context chỉ hỗ trợ adapter_variant='dense' (cần history bottleneck)"
            assert adapter_cfg.dense_mode != "none", "VPT context cần dense_mode != none (cần bottleneck history)"
            from .ext.vpt import VptPromptGen, AttnPool
            dp = adapter_cfg.dp
            ctx_dim = dp * (2 if vpt_ctx in {"both", "dualbus_gated"} else 1)
            self.vpt_pool_mode = vpt_pool
            self.vpt_pool = (
                AttnPool(dp) if vpt_pool == "attn" and vpt_ctx != "postbus" else None
            )
            # postbus is causally available only from earlier blocks.  Dual-bus
            # uses a separate pool because pre/post bottlenecks have different
            # learned latent bases.
            self.vpt_post_pool = (
                AttnPool(dp)
                if vpt_pool == "attn" and vpt_ctx in {"postbus", "dualbus_gated"}
                else None
            )
            if vpt_ctx == "dualbus_gated":
                self.vpt_gate = nn.ModuleList([nn.Linear(2 * dp, 1) for _ in range(depth_)])
                for gate in self.vpt_gate:
                    nn.init.zeros_(gate.weight)
                    nn.init.zeros_(gate.bias)  # sigmoid(0)=0.5: neutral pre/post start
            up = None
            if vpt_share_up:
                up = self.pre.shared.up if hasattr(self.pre, "shared") else self.pre.adapters[0].up
            self.vpt_gen = VptPromptGen(depth_, dp, adapter_cfg.dim, vpt_len, ctx_dim, up_proj=up)
        elif use_vpt and vpt_mode == "raw":
            from .ext.vpt import RawDeepPrompts
            self.raw_prompts = RawDeepPrompts(depth_, vpt_len, adapter_cfg.dim)   # tách hẳn adapter

        # ---- Metric loss L_ML: raw prompt HOẶC static P_base làm class proxy ----
        self.use_ml = bool(use_ml) and use_vpt
        self.ml_beta, self.ml_lambda = ml_beta, ml_lambda        # Eq.5: β cho L_ML(X,P), λ cho L_ML(P,cls)
        self.ml_margin, self.ml_alpha, self.ml_feat = ml_margin, ml_alpha, ml_feat
        self.ml_pool = ml_pool
        if ml_pool not in {"tokens", "mean"}:
            raise ValueError(f"ml_pool must be tokens|mean, got {ml_pool}")
        self.guided_prompts = vpt_len if guided_prompts is None else int(guided_prompts)
        if self.use_ml and not 1 <= self.guided_prompts <= vpt_len:
            raise ValueError(
                f"guided_prompts must be in [1, vpt_len={vpt_len}], got {self.guided_prompts}"
            )
        self.ml_proxy = ("raw" if vpt_mode == "raw" else "base") if ml_proxy == "auto" else ml_proxy
        self._ml_cache = []
        self._last_cls = None
        if self.use_ml:
            assert self.ml_proxy in {"raw", "base"}
            assert not (self.ml_proxy == "raw" and vpt_mode != "raw"), \
                "ml_proxy='raw' yêu cầu vpt_mode='raw'"
            assert not (self.ml_proxy == "base" and vpt_mode != "context"), \
                "ml_proxy='base' yêu cầu vpt_mode='context'"
            from .ext.vpt import prompt_class_mask
            if ml_layers == "deep_half":
                self._ml_active = set(range(depth_ // 2, depth_))
            elif ml_layers == "last3":
                self._ml_active = set(range(max(0, depth_ - 3), depth_))
            elif ml_layers == "last1":
                self._ml_active = {depth_ - 1}
            elif ml_layers == "deep_quarter":
                self._ml_active = set(range(depth_ - max(1, depth_ // 4), depth_))
            elif ml_layers == "deep_third":
                self._ml_active = set(range(depth_ - max(1, depth_ // 3), depth_))
            else:
                raise ValueError(
                    "ml_layers must be last1|last3|deep_quarter|deep_third|deep_half, "
                    f"got {ml_layers}"
                )
            self.register_buffer(
                "prompt_class_mask", prompt_class_mask(self.guided_prompts, num_classes)
            )
            self.register_buffer(
                "semantic_centers", torch.zeros(self.guided_prompts, adapter_cfg.dim)
            )
            self.register_buffer("semantic_centers_valid", torch.tensor(False))
            self.register_buffer("_semantic_sum", torch.zeros(num_classes, adapter_cfg.dim))
            self.register_buffer("_semantic_count", torch.zeros(num_classes))

    def _pool_ctx(self, t, pool=None):
        """pool (B, n_patch, dp) -> (B, dp) theo vpt_pool_mode."""
        pool = self.vpt_pool if pool is None else pool
        if pool is not None:
            return pool(t)
        return t.mean(dim=1)

    def _attn_with_prompts(self, blk, l, xn, hist_pre, hist_post):
        """VPT-deep: chèn M prompt vào attention rồi bỏ. raw=prompt học thẳng; context=sinh từ bus."""
        B = xn.shape[0]
        if self.vpt_mode == "raw":
            P = self.raw_prompts.layer(l, B)                    # (B, M, D)
        else:
            a_local = hist_pre[-1]                              # (B, n_patch, dp)
            d_pre = d_post = None
            if self.vpt_ctx in {"densebus", "prebus", "both", "dualbus_gated"}:
                pre_bus = getattr(self.pre, "bus", None)
                d_pre = pre_bus.mix_in(hist_pre[:-1], l) if pre_bus is not None else None
                if d_pre is None:
                    d_pre = a_local
            if self.vpt_ctx in {"postbus", "dualbus_gated"}:
                post_bus = getattr(self.post, "bus", None)
                # At this point post_l does not exist yet; hist_post contains
                # exactly post_0..post_{l-1}, so this has no causal cycle.
                d_post = post_bus.mix_in(hist_post, l) if post_bus is not None else None
            if self.vpt_ctx == "local":
                ctx = self._pool_ctx(a_local)
            elif self.vpt_ctx in {"densebus", "prebus"}:
                ctx = self._pool_ctx(d_pre)
            elif self.vpt_ctx == "postbus":
                ctx = (
                    self._pool_ctx(d_post, self.vpt_post_pool)
                    if d_post is not None
                    else a_local.new_zeros(B, self.pre.dp)
                )
            elif self.vpt_ctx == "both":  # legacy: current pre-local + previous pre-bus
                ctx = torch.cat([self._pool_ctx(a_local), self._pool_ctx(d_pre)], dim=-1)
            else:  # dualbus_gated: previous pre-bus + previous post-bus
                c_pre = self._pool_ctx(d_pre)
                c_post = (
                    self._pool_ctx(d_post, self.vpt_post_pool)
                    if d_post is not None
                    else c_pre.new_zeros(c_pre.shape)
                )
                gate = torch.sigmoid(self.vpt_gate[l](torch.cat([c_pre, c_post], dim=-1)))
                # Keep the two latent bases separate; W_gen learns their fusion.
                ctx = torch.cat([gate * c_pre, (1.0 - gate) * c_post], dim=-1)
            P = self.vpt_gen(l, ctx)                            # (B, M, D)
        out = blk.attn(torch.cat([P, xn], dim=1))               # (B, M+N, D)
        return out[:, self.vpt_len:, :], P                      # bỏ prompt, trả (token thật, P)

    def _freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def freeze_adapters_for_prompt_training(self):
        """Freeze the learned backbone/adapters; train only prompt path + head."""
        for p in self.parameters():
            p.requires_grad = False
        prompt_modules = [
            getattr(self, name, None)
            for name in ("raw_prompts", "vpt_pool", "vpt_post_pool", "vpt_gen", "vpt_gate")
        ]
        for module in prompt_modules:
            if module is not None:
                for p in module.parameters():
                    p.requires_grad = True
        for p in self.head.parameters():
            p.requires_grad = True
        self._prompt_only_stage2 = True

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_backbone:
            self.backbone.eval()   # giữ backbone eval (tắt dropout/BN nếu có), adapter+head vẫn train
        if mode and self._prompt_only_stage2:
            if self.pre is not None:
                self.pre.eval()
            if self.post is not None:
                self.post.eval()
        return self

    def forward(self, img):
        bb = self.backbone
        x = bb.patch_embed(img)                       # (B, 1000, dim)
        b = x.shape[0]
        cls = bb.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1) + bb.pos_embed  # (B, 1001, dim)

        self._ml_cache = []
        hist_pre, hist_post = [], []
        for l, blk in enumerate(bb.blocks):
            xn = blk.norm1(x)
            active = self.use_adapter and (l in self._adapter_active)
            up_pre = self.pre.layer(l, xn, hist_pre) if active else 0
            vpt_here = self.use_vpt and (l in self._vpt_active)
            if self.vpt_mode == "context" and not active:
                vpt_here = False                                # context cần adapter (bus)
            if vpt_here:
                a, _P = self._attn_with_prompts(blk, l, xn, hist_pre, hist_post)
                if self.use_ml and self.training and (l in self._ml_active):
                    self._ml_cache.append((l, blk, xn, a))      # a = output SAU MHSA (saliency agg, §3.3)
            else:
                a = blk.attn(xn)
            if blk.ls1 is not None:
                a = blk.ls1(a)
            x = x + a + up_pre
            xn2 = blk.norm2(x)
            m = blk.mlp(xn2)
            if blk.ls2 is not None:
                m = blk.ls2(m)
            up_post = self.post.layer(l, xn2, hist_post) if active else 0
            x = x + m + up_post

        x = bb.norm(x)
        self._last_cls = x[:, 0].detach()
        feat = x[:, 0] if self.pool == "cls" else x.mean(dim=1)
        return self.head(feat)

    # ---- tiện ích ----
    def count_trainable(self):
        tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        tot = sum(p.numel() for p in self.parameters())
        return tr, tot

    def ml_loss(self, labels):
        """DA-VPT Eq.5: β·L_ML(X,P) + λ·L_ML(P,x_cls), tính ở các tầng sâu (_ml_active).

        Raw mode dùng prompt học thẳng; context mode dùng U(P_base) — phần anchor
        tĩnh theo layer, không dùng patient-conditioned delta làm proxy.
        Proxy = Q(prompt) = P·W_Q (§3.2); samples = output NGAY SAU attention
        (X=MHSA(X), 'saliency aggregation' §3.3). ml_feat: attn (gốc) | qk (Q vs K) | embed (thô).
        Với ml_pool=tokens, mỗi patch mang nhãn KL của volume; với mean, các
        patch output được mean-pool thành một sample/volume. Trả scalar đã nhân β/λ.
        Grad chảy về prompt (qua W_Q frozen) VÀ qua token về adapter/CLS (hiệu ứng cầu nối).
        """
        if not self.use_ml or not self._ml_cache:
            return torch.zeros((), device=labels.device)
        from .ext.vpt import proxy_anchor_loss
        pc = self.prompt_class_mask.to(labels.device)
        total, n = torch.zeros((), device=labels.device), 0
        for l, blk, xn, a in self._ml_cache:
            if self.ml_proxy == "raw":
                proxy_embed = self.raw_prompts.prompt[l]             # (P,D), static per layer
            else:
                # Stable class anchor for context-VPT.  The full prompt used by
                # MHSA remains U(P_base + delta(x)); delta(x) is deliberately
                # excluded from the proxy identity.
                proxy_embed = self.vpt_gen.up(self.vpt_gen.P_base[l])  # (P,D)
            proxy_embed = proxy_embed[:self.guided_prompts]
            dim = proxy_embed.shape[-1]
            has_qkv = hasattr(blk.attn, "qkv")
            if self.ml_feat == "embed" or not has_qkv:
                proxies, samples = proxy_embed, xn
            else:
                proxies = blk.attn.qkv(proxy_embed)[..., :dim]                    # Q(prompt) (M,D)
                samples = a if self.ml_feat == "attn" else blk.attn.qkv(xn)[..., dim:2 * dim]
            cls_feat, patch_feat = samples[:, 0, :], samples[:, 1:, :]
            B, N, D = patch_feat.shape
            li = torch.zeros((), device=labels.device)
            if self.ml_beta > 0:                                   # L_ML(X, P)
                if self.ml_pool == "mean":
                    patch_samples = patch_feat.mean(dim=1)
                    lab = labels
                else:
                    patch_samples = patch_feat.reshape(B * N, D)
                    lab = labels.repeat_interleave(N)
                li = li + self.ml_beta * proxy_anchor_loss(
                    proxies, patch_samples, lab, pc, self.ml_margin, self.ml_alpha)
            if self.ml_lambda > 0:                                 # L_ML(P, x_cls)
                li = li + self.ml_lambda * proxy_anchor_loss(
                    proxies, cls_feat, labels, pc, self.ml_margin, self.ml_alpha)
            total = total + li
            n += 1
        return total / max(n, 1)

    @torch.no_grad()
    def reset_semantic_stats(self):
        if self.use_ml:
            self._semantic_sum.zero_()
            self._semantic_count.zero_()

    @torch.no_grad()
    def accumulate_semantic_stats(self, labels):
        if not self.use_ml or self._last_cls is None:
            return
        features = self._last_cls.float()
        for class_idx in range(self.prompt_class_mask.shape[1]):
            selected = labels == class_idx
            if selected.any():
                self._semantic_sum[class_idx].add_(features[selected].sum(dim=0))
                self._semantic_count[class_idx].add_(selected.sum())

    @torch.no_grad()
    def refresh_prompt_mapping(self):
        """Update C→M semantic mapping from class-mean final CLS representations."""
        if not self.use_ml or not bool((self._semantic_count > 0).all()):
            return
        reps = self._semantic_sum / self._semantic_count.unsqueeze(1)
        reps = torch.nn.functional.normalize(reps.float(), dim=-1)
        num_classes = reps.shape[0]
        M = self.guided_prompts
        if M == num_classes:
            assignments = torch.arange(num_classes, device=reps.device)
            centers = reps
        else:
            if bool(self.semantic_centers_valid):
                centers = torch.nn.functional.normalize(self.semantic_centers.float(), dim=-1)
            else:
                chosen = [0]
                while len(chosen) < M:
                    current = reps[chosen]
                    nearest = (1.0 - reps @ current.t()).min(dim=1).values
                    nearest[torch.tensor(chosen, device=reps.device)] = -1
                    chosen.append(int(nearest.argmax()))
                centers = reps[chosen]
            for _ in range(25):
                assignments = torch.argmax(reps @ centers.t(), dim=1)
                updated = []
                for prompt_idx in range(M):
                    members = reps[assignments == prompt_idx]
                    updated.append(
                        torch.nn.functional.normalize(members.mean(dim=0), dim=0)
                        if members.numel()
                        else centers[prompt_idx]
                    )
                new_centers = torch.stack(updated)
                if torch.allclose(new_centers, centers, atol=1e-5, rtol=1e-4):
                    centers = new_centers
                    break
                centers = new_centers
        mapping = torch.zeros_like(self.prompt_class_mask)
        mapping[assignments, torch.arange(num_classes, device=reps.device)] = True
        self.prompt_class_mask.copy_(mapping)
        self.semantic_centers.copy_(centers.to(self.semantic_centers.dtype))
        self.semantic_centers_valid.fill_(True)


@torch.no_grad()
def assert_identity_at_init(model, sample):
    """Kiểm model ≡ backbone-only-head tại init (mọi up=0). `sample`: tensor (B,1,120,160,160)."""
    model.eval()
    bb = model.backbone
    x = bb.patch_embed(sample)
    b = x.shape[0]
    x = torch.cat([bb.cls_token.expand(b, -1, -1), x], dim=1) + bb.pos_embed
    for blk in bb.blocks:                       # forward KHÔNG adapter
        a = blk.attn(blk.norm1(x))
        if blk.ls1 is not None:
            a = blk.ls1(a)
        x = x + a
        m = blk.mlp(blk.norm2(x))
        if blk.ls2 is not None:
            m = blk.ls2(m)
        x = x + m
    x = bb.norm(x)
    feat = x[:, 0] if model.pool == "cls" else x.mean(dim=1)
    ref = model.head(feat)
    out = model(sample)
    ok = torch.allclose(out, ref, atol=1e-5)
    print(f"[identity@init] max|Δ|={ (out-ref).abs().max().item():.2e} -> {'OK' if ok else 'FAIL'}")
    return ok

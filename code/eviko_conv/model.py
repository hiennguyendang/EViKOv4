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
        vpt_dualbus_fusion="concat_gated",
        vpt_mode="context", vpt_base_mode="legacy", prompt_head_mode="cls",
        vpt_generator="pool", vpt_update="base",
        use_ml=False, ml_beta=0.1, ml_lambda=0.1, ml_layers="deep_quarter",
        ml_margin=0.1, ml_alpha=32.0, ml_feat="attn", ml_proxy="auto",
        guided_prompts=None, ml_pool="tokens",
        use_lora=False, lora_rank=4, lora_alpha=8.0, lora_targets=("q", "v"),
        viapt_mode="off", viapt_generator_arch="conv3d", viapt_memory="none",
        viapt_pca_dim=128, viapt_sample_mode="fixed", viapt_kl_beta=0.0,
        viapt_instance_prompts=3,
        viapt_update="base", viapt_phase_schedule="one_phase",
        viapt_phase1_end=10, viapt_phase2_end=20,
        viapt_da_schedule="off", viapt_da_warmup_end=10,
    ):
        super().__init__()
        adapter_cfg.validate()
        num_patches = adapter_cfg.n_patch()
        assert pool in {"cls", "mean"}
        self.use_adapter = use_adapter
        self.num_classes = num_classes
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

        if prompt_head_mode not in {"cls", "concat"}:
            raise ValueError("prompt_head_mode must be cls|concat")
        if prompt_head_mode == "concat" and not use_vpt:
            raise ValueError("prompt_head_mode=concat requires use_vpt")
        self.prompt_head_mode = prompt_head_mode
        head_dim = adapter_cfg.dim * (vpt_len + 1) if prompt_head_mode == "concat" else adapter_cfg.dim
        self.head = build_head(head_type, head_dim, num_classes, dropout=head_dropout)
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
        if vpt_dualbus_fusion not in {"concat_gated", "true_mix"}:
            raise ValueError("vpt_dualbus_fusion must be concat_gated|true_mix")
        self.vpt_dualbus_fusion = vpt_dualbus_fusion
        self.vpt_mode = vpt_mode
        if vpt_base_mode not in {"legacy", "no_base", "semantic"}:
            raise ValueError(f"vpt_base_mode must be legacy|no_base|semantic, got {vpt_base_mode}")
        if vpt_base_mode == "semantic" and vpt_mode != "context":
            raise ValueError("semantic base requires vpt_mode=context")
        self.vpt_base_mode = vpt_base_mode
        if vpt_generator not in {"pool", "cross"}:
            raise ValueError("vpt_generator must be pool|cross")
        if vpt_update not in {"base", "scalar", "gru_no_replace", "gru_replace"}:
            raise ValueError("invalid vpt_update")
        if vpt_generator == "cross" and vpt_base_mode != "semantic":
            raise ValueError("cross generator requires a semantic D-space base")
        self.vpt_generator = vpt_generator
        self.vpt_update = vpt_update
        self._generator_diag = None
        depth_ = adapter_cfg.depth
        self._vpt_active = set(range(depth_))
        self.raw_prompts = None
        self.vpt_gen = None
        self.semantic_pool_gen = None
        self.semantic_cross_gen = None
        self.vpt_gate = None
        self.vpt_pool = None
        self.vpt_post_pool = None
        self.vpt_pool_mode = vpt_pool
        self.viapt_mode = viapt_mode
        self.viapt_kl_beta = float(viapt_kl_beta)
        self.viapt_instance_prompts = int(viapt_instance_prompts)
        self.viapt_controller = None
        self._viapt_epoch = 0
        self._viapt_dynamic_active = True
        self._viapt_memory_active = True
        self._viapt_da_active = False
        self._viapt_phase_schedule = viapt_phase_schedule
        self._viapt_phase1_end = viapt_phase1_end
        self._viapt_phase2_end = viapt_phase2_end
        self._viapt_da_schedule = viapt_da_schedule
        self._viapt_da_warmup_end = viapt_da_warmup_end
        if viapt_mode not in {"off", "current"}:
            if vpt_len != 5 or self.viapt_instance_prompts != 3:
                raise ValueError(
                    "ViaPT runs require total prompts p=5 and instance prompts lambda=3"
                )
        if use_vpt and vpt_mode == "context" and viapt_mode in {"off", "current"}:
            assert use_adapter, "VPT context cần use_adapter=True (context lấy từ bottleneck ConvPass)"
            assert adapter_cfg.adapter_variant == "dense", \
                "VPT context chỉ hỗ trợ adapter_variant='dense' (cần history bottleneck)"
            assert adapter_cfg.dense_mode != "none", "VPT context cần dense_mode != none (cần bottleneck history)"
            from .ext.vpt import VptPromptGen, AttnPool
            dp = adapter_cfg.dp
            ctx_dim = dp * (2 if vpt_ctx == "both" or
                            (vpt_ctx == "dualbus_gated" and vpt_dualbus_fusion == "concat_gated") else 1)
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
            if vpt_ctx == "dualbus_gated" and not (vpt_base_mode == "semantic" and vpt_generator == "cross"):
                self.vpt_gate = nn.ModuleList([nn.Linear(2 * dp, 1) for _ in range(depth_)])
                for gate in self.vpt_gate:
                    nn.init.zeros_(gate.weight)
                    nn.init.zeros_(gate.bias)  # sigmoid(0)=0.5: neutral pre/post start
            up = None
            if vpt_share_up:
                up = self.pre.shared.up if hasattr(self.pre, "shared") else self.pre.adapters[0].up
            if vpt_base_mode == "semantic":
                from .ext.vpt import RawDeepPrompts, SemanticPoolPromptGen, SemanticCrossPromptGen
                # Direct D-space DA-VPT base, not an input to U_delta.
                self.raw_prompts = RawDeepPrompts(depth_, vpt_len, adapter_cfg.dim)
                if vpt_generator == "pool":
                    self.semantic_pool_gen = SemanticPoolPromptGen(
                        depth_, dp, adapter_cfg.dim, vpt_len, ctx_dim, up_proj=up,
                        use_rho=vpt_update == "scalar",
                    )
                else:
                    self.semantic_cross_gen = SemanticCrossPromptGen(
                        depth_, dp, adapter_cfg.dim, up_proj=up, update=vpt_update,
                    )
            else:
                self.vpt_gen = VptPromptGen(
                    depth_, dp, adapter_cfg.dim, vpt_len, ctx_dim, up_proj=up,
                    no_base=(vpt_base_mode == "no_base"),
                )
        elif use_vpt and (vpt_mode == "raw" or viapt_mode not in {"off", "current"}):
            from .ext.vpt import RawDeepPrompts
            self.raw_prompts = RawDeepPrompts(depth_, vpt_len, adapter_cfg.dim)   # tách hẳn adapter

        # ---- Metric loss L_ML: raw prompt HOẶC static P_base làm class proxy ----
        # New ViaPT modes are isolated from the legacy context generator.
        if viapt_mode not in {"off", "current"}:
            if not use_vpt or not use_adapter or vpt_mode != "context" or vpt_base_mode != "semantic":
                raise ValueError("ViaPT modes require use_vpt + adapter + context mode + semantic base")
            from .ext.viapt import ViaPTController
            if viapt_mode in {"c4", "c5", "c6"} and vpt_pool == "attn":
                from .ext.vpt import AttnPool
                self.vpt_pool = AttnPool(adapter_cfg.dp)
                if vpt_ctx in {"postbus", "dualbus_gated"}:
                    self.vpt_post_pool = AttnPool(adapter_cfg.dp)
            viapt_up = None
            if vpt_share_up:
                viapt_up = self.pre.shared.up if hasattr(self.pre, "shared") else self.pre.adapters[0].up
            self.viapt_controller = ViaPTController(
                depth_, adapter_cfg.dim, adapter_cfg.dp, vpt_len,
                mode=viapt_mode, generator_arch=viapt_generator_arch,
                patch_grid=adapter_cfg.patch_grid, memory=viapt_memory,
                pca_dim=viapt_pca_dim, sample_mode=viapt_sample_mode,
                update=viapt_update, up_proj=viapt_up,
                instance_prompt_len=viapt_instance_prompts,
            )
            self.viapt_controller.configure_schedule(
                viapt_phase_schedule, viapt_phase1_end, viapt_phase2_end,
                viapt_da_schedule, viapt_da_warmup_end,
            )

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
            out = pool(t)
            if pool.last_entropy is not None:
                if self._generator_diag is not None:
                    self._generator_diag["attn_entropy_sum"] += float(pool.last_entropy.cpu())
                    self._generator_diag["attn_entropy_count"] += 1
                if self.viapt_controller is not None:
                    self.viapt_controller.record_pool_entropy(pool.last_entropy.cpu())
            return out
        return t.mean(dim=1)

    def reset_generator_stats(self):
        """Reset train-epoch diagnostics for context-VPT generators only."""
        if self.viapt_controller is not None:
            self.viapt_controller.reset_epoch_stats()
            return
        if not (self.use_vpt and self.vpt_mode == "context"):
            self._generator_diag = None
            return
        self._generator_diag = {
            "layers": 0, "prompt_norm_sum": 0.0, "delta_norm_sum": 0.0,
            "context_norm_sum": 0.0, "pairwise_cos_sum": 0.0,
            "pairwise_cos_count": 0, "attn_entropy_sum": 0.0,
            "attn_entropy_count": 0, "gate_sum": 0.0, "gate_count": 0,
            "grad_generator_sum": 0.0, "grad_generator_count": 0,
            "grad_up_sum": 0.0, "grad_up_count": 0,
            "grad_adapter_sum": 0.0, "grad_adapter_count": 0,
        }

    @staticmethod
    def _grad_l2(module):
        total = None
        for param in module.parameters():
            if param.grad is not None:
                value = param.grad.detach().float().square().sum()
                total = value if total is None else total + value
        return None if total is None else float(total.sqrt().cpu())

    def capture_generator_gradients(self):
        """Record one optimizer-step gradient snapshot for source-required audit."""
        if self.viapt_controller is not None:
            self.viapt_controller.capture_gradients()
            return
        if self._generator_diag is None:
            return
        generator = (
            self.semantic_cross_gen if self.vpt_generator == "cross"
            else self.semantic_pool_gen if self.vpt_base_mode == "semantic"
            else self.vpt_gen
        )
        groups = (
            ("grad_generator", getattr(generator, "W_gen", generator)),
            ("grad_up", generator.up),
            ("grad_adapter", nn.ModuleList([self.pre, self.post])),
        )
        for name, module in groups:
            value = self._grad_l2(module)
            if value is not None:
                self._generator_diag[f"{name}_sum"] += value
                self._generator_diag[f"{name}_count"] += 1

    def generator_diagnostics(self):
        """JSON-serializable epoch diagnostics; no-base fields are explicit N/A."""
        if self.viapt_controller is not None:
            return self.viapt_controller.diagnostics()
        d = self._generator_diag
        if d is None or d["layers"] == 0:
            return None
        mean = lambda key: d[f"{key}_sum"] / max(1, d[f"{key}_count"])
        base_mode = self.vpt_base_mode
        generator = (
            self.semantic_cross_gen if self.vpt_generator == "cross"
            else self.semantic_pool_gen if base_mode == "semantic"
            else self.vpt_gen
        )
        base_norm = (
            float(self.raw_prompts.prompt.detach().float().norm(dim=-1).mean().cpu())
            if base_mode == "semantic" else "not_applicable"
        )
        delta_norm = d["delta_norm_sum"] / d["layers"]
        rho = (
            [float(value) for value in torch.sigmoid(generator.theta_rho.detach()).cpu()]
            if getattr(generator, "theta_rho", None) is not None else "not_applicable"
        )
        out = {
            "source": self.vpt_ctx,
            "decoder": "share" if not generator._own_up else "no_share",
            "base_mode": base_mode,
            "prompt_norm": d["prompt_norm_sum"] / d["layers"],
            "delta_norm": delta_norm,
            "base_norm": base_norm,
            "delta_base_ratio": (
                delta_norm / max(base_norm, 1e-12) if base_mode == "semantic" else "not_applicable"
            ),
            "rho": rho,
            "gate": mean("gate") if d["gate_count"] else "not_applicable",
            "attention_entropy": mean("attn_entropy") if d["attn_entropy_count"] else "not_applicable",
            "attention_diversity": "not_applicable_single_pool_per_source",
            "pairwise_prompt_cosine": (
                d["pairwise_cos_sum"] / d["pairwise_cos_count"]
                if d["pairwise_cos_count"] else "not_applicable"
            ),
            "grad_base": (
                self._grad_l2(self.raw_prompts) if base_mode == "semantic" else "not_applicable"
            ),
            "grad_generator": mean("grad_generator") if d["grad_generator_count"] else 0.0,
            "grad_up": mean("grad_up") if d["grad_up_count"] else 0.0,
            "grad_adapter": mean("grad_adapter") if d["grad_adapter_count"] else 0.0,
        }
        return out

    def _record_generator_layer(self, prompt, delta, context, gate=None, decoder=None):
        if self._generator_diag is None:
            return
        with torch.no_grad():
            d = self._generator_diag
            d["layers"] += 1
            d["prompt_norm_sum"] += float(prompt.float().norm(dim=-1).mean().cpu())
            decoder = self.vpt_gen if decoder is None else decoder
            projected_delta = decoder.up(delta)
            d["delta_norm_sum"] += float(projected_delta.float().norm(dim=-1).mean().cpu())
            d["context_norm_sum"] += float(context.float().norm(dim=-1).mean().cpu())
            if prompt.shape[1] > 1:
                pn = torch.nn.functional.normalize(prompt.float(), dim=-1)
                sim = pn @ pn.transpose(-1, -2)
                tri = torch.triu_indices(prompt.shape[1], prompt.shape[1], offset=1, device=prompt.device)
                d["pairwise_cos_sum"] += float(sim[:, tri[0], tri[1]].mean().cpu())
                d["pairwise_cos_count"] += 1
            if gate is not None:
                d["gate_sum"] += float(gate.float().mean().cpu())
                d["gate_count"] += 1

    def _record_cross_generator_layer(self, prompt, delta, attention, gate=None):
        if self._generator_diag is None:
            return
        with torch.no_grad():
            d = self._generator_diag
            d["layers"] += 1
            d["prompt_norm_sum"] += float(prompt.float().norm(dim=-1).mean().cpu())
            d["delta_norm_sum"] += float(delta.float().norm(dim=-1).mean().cpu())
            entropy = -(attention * attention.clamp_min(1e-12).log()).sum(dim=-1).mean()
            d["attn_entropy_sum"] += float(entropy.cpu())
            d["attn_entropy_count"] += 1
            if attention.shape[1] > 1:
                maps = torch.nn.functional.normalize(attention.float(), dim=-1)
                sim = maps @ maps.transpose(-1, -2)
                tri = torch.triu_indices(attention.shape[1], attention.shape[1], offset=1, device=attention.device)
                d["pairwise_cos_sum"] += float(sim[:, tri[0], tri[1]].mean().cpu())
                d["pairwise_cos_count"] += 1
            if gate is not None:
                d["gate_sum"] += float(gate.float().mean().cpu())
                d["gate_count"] += 1

    def _viapt_context(self, l, hist_pre, hist_post, batch=None, ref=None):
        """Return one dp-dimensional causal context for ViaPT hybrids."""
        if not hist_pre:
            if ref is None:
                ref = next(self.parameters())
            return ref.new_zeros(batch or 1, self.pre.dp)
        a_local = hist_pre[-1]
        pre_bus = getattr(self.pre, "bus", None)
        d_pre = pre_bus.mix_in(hist_pre[:-1], l) if pre_bus is not None else None
        d_pre = a_local if d_pre is None else d_pre
        if self.vpt_ctx == "postbus":
            post_bus = getattr(self.post, "bus", None)
            d_post = post_bus.mix_in(hist_post, l) if post_bus is not None else None
            return self._pool_ctx(d_post, self.vpt_post_pool) if d_post is not None else a_local.mean(dim=1)
        if self.vpt_ctx in {"both", "dualbus_gated"}:
            post_bus = getattr(self.post, "bus", None)
            d_post = post_bus.mix_in(hist_post, l) if post_bus is not None else None
            c_post = self._pool_ctx(d_post, self.vpt_post_pool) if d_post is not None else self._pool_ctx(d_pre)
            return 0.5 * (self._pool_ctx(d_pre) + c_post)
        return self._pool_ctx(d_pre)

    def _attn_with_prompts(self, blk, l, xn, hist_pre, hist_post, e0=None,
                           prev_output=None, prev_delta=None):
        """VPT-deep: chèn M prompt vào attention rồi bỏ. raw=prompt học thẳng; context=sinh từ bus."""
        B = xn.shape[0]
        if self.viapt_controller is not None:
            base = self.raw_prompts.layer(l, B)
            context = (None if self.viapt_mode in {"static", "c1", "c2", "c3"}
                       else self._viapt_context(l, hist_pre, hist_post, batch=B, ref=xn))
            P, delta, viapt_info = self.viapt_controller(
                l, e0, base, context, prev_output=prev_output, prev_delta=prev_delta,
            )
            out = blk.attn(torch.cat([P, xn], dim=1))
            return out[:, self.vpt_len:, :], P, out[:, :self.vpt_len, :], delta, viapt_info
        if (not self._viapt_dynamic_active and self.raw_prompts is not None
                and self.vpt_mode == "context"):
            P = self.raw_prompts.layer(l, B)
            out = blk.attn(torch.cat([P, xn], dim=1))
            return out[:, self.vpt_len:, :], P, out[:, :self.vpt_len, :], None, None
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
            if self.vpt_base_mode == "semantic" and self.vpt_generator == "cross":
                # Cross mode consumes token K/V directly below; never apply the
                # legacy pooled pre/post fusion (especially forbidden for both).
                ctx = None
            elif self.vpt_ctx == "local":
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
                if self.vpt_dualbus_fusion == "true_mix":
                    # A single decoder sees the convex mixture, so W_gen cannot
                    # absorb gate scale independently for pre and post columns.
                    ctx = gate * c_pre + (1.0 - gate) * c_post
                else:
                    ctx = torch.cat([gate * c_pre, (1.0 - gate) * c_post], dim=-1)
            if self.vpt_base_mode == "semantic" and self.vpt_generator == "cross":
                if self.vpt_ctx == "prebus":
                    cross_tokens = a_local
                elif self.vpt_ctx == "dualbus_gated":
                    # G3/both is direct token-axis KV concatenation: no legacy
                    # pre/post fusion gate, projector, or residual alignment.
                    post_tokens = d_post if d_post is not None else torch.zeros_like(a_local)
                    cross_tokens = torch.cat([a_local, post_tokens], dim=1)
                else:
                    raise RuntimeError("cross generator source must be prebus|dualbus_gated")
                base = self.raw_prompts.layer(l, B)
                P, delta_d, attention_map, update_gate = self.semantic_cross_gen(l, base, cross_tokens)
                self._record_cross_generator_layer(P, delta_d, attention_map, update_gate)
            elif self.vpt_base_mode == "semantic":
                delta = self.semantic_pool_gen.W_gen[l](ctx).view(B, self.vpt_len, self.pre.dp)
                P = self.raw_prompts.layer(l, B) + self.semantic_pool_gen.up(delta)
                self._record_generator_layer(
                    P, delta, ctx, gate if self.vpt_ctx == "dualbus_gated" else None,
                    decoder=self.semantic_pool_gen,
                )
            else:
                delta = self.vpt_gen.W_gen[l](ctx).view(B, self.vpt_len, self.pre.dp)
                if self.vpt_gen.no_base:
                    P = self.vpt_gen.up(delta)
                else:
                    P = self.vpt_gen.up(self.vpt_gen.P_base[l].unsqueeze(0) + delta)
                self._record_generator_layer(P, delta, ctx, gate if self.vpt_ctx == "dualbus_gated" else None)
        out = blk.attn(torch.cat([P, xn], dim=1))               # (B, M+N, D)
        return out[:, self.vpt_len:, :], P, out[:, :self.vpt_len, :], None, None

    def _freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def freeze_adapters_for_prompt_training(self):
        """Freeze the learned backbone/adapters; train only prompt path + head."""
        for p in self.parameters():
            p.requires_grad = False
        prompt_modules = [
            getattr(self, name, None)
            for name in ("raw_prompts", "vpt_pool", "vpt_post_pool", "vpt_gen", "semantic_pool_gen", "vpt_gate",
                         "viapt_controller")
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

    def set_viapt_epoch(self, epoch):
        """Update explicit ViaPT and DA phase state at an epoch boundary."""
        self._viapt_epoch = int(epoch)
        if self.viapt_controller is not None:
            self.viapt_controller.set_epoch(epoch)
            self._viapt_dynamic_active = self.viapt_controller.dynamic_active
            self._viapt_memory_active = self.viapt_controller.memory_active
            self._viapt_da_active = self.viapt_controller.da_active
            return
        if self._viapt_phase_schedule == "one_phase":
            phase = 3
        elif self._viapt_phase_schedule == "e1":
            phase = 1 if epoch <= self._viapt_phase1_end else 2
        else:
            phase = 1 if epoch <= self._viapt_phase1_end else 2 if epoch <= self._viapt_phase2_end else 3
        self._viapt_dynamic_active = phase >= 2
        self._viapt_memory_active = phase >= (3 if self._viapt_phase_schedule == "e2" else 2)
        self._viapt_da_active = self._viapt_da_schedule == "always" or (
            self._viapt_da_schedule == "warmup" and epoch <= self._viapt_da_warmup_end
        )

    def viapt_kl_loss(self):
        if self.viapt_controller is None:
            return torch.zeros((), device=next(self.parameters()).device)
        return self.viapt_controller.kl_loss()

    def viapt_state_dict(self):
        return None if self.viapt_controller is None else self.viapt_controller.state_dict()

    def load_viapt_state_dict(self, state):
        if self.viapt_controller is not None and state is not None:
            self.viapt_controller.load_state_dict(state, strict=False)

    @torch.no_grad()
    def collect_viapt_pca_state(self, img):
        """Collect layer-0 post-MHSA prompt output for train-only PCA fitting."""
        if self.viapt_controller is None or not self.viapt_controller.needs_pca:
            return None
        self.viapt_controller.begin_forward()
        bb = self.backbone
        x = bb.patch_embed(img)
        batch = x.shape[0]
        e0 = x
        x = torch.cat([bb.cls_token.expand(batch, -1, -1), x], dim=1) + bb.pos_embed
        hist_pre, hist_post = [], []
        blk = bb.blocks[0]
        xn = blk.norm1(x)
        self.pre.layer(0, xn, hist_pre)
        base = self.raw_prompts.layer(0, batch)
        context = (None if self.viapt_mode in {"static", "c1", "c2", "c3"}
                   else self._viapt_context(0, hist_pre, hist_post, batch=batch, ref=xn))
        prompt, _, _ = self.viapt_controller(0, e0, base, context)
        out = blk.attn(torch.cat([prompt, xn], dim=1))[:, :self.vpt_len]
        if blk.ls1 is not None:
            out = blk.ls1(out)
        return out.detach().float()

    def forward(self, img):
        bb = self.backbone
        x = bb.patch_embed(img)                       # (B, 1000, dim)
        e0 = x
        b = x.shape[0]
        cls = bb.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1) + bb.pos_embed  # (B, 1001, dim)

        self._ml_cache = []
        if self.viapt_controller is not None:
            self.viapt_controller.begin_forward()
        hist_pre, hist_post = [], []
        final_prompt_output = None
        prev_prompt_output = None
        prev_delta = None
        for l, blk in enumerate(bb.blocks):
            xn = blk.norm1(x)
            active = self.use_adapter and (l in self._adapter_active)
            up_pre = self.pre.layer(l, xn, hist_pre) if active else 0
            vpt_here = self.use_vpt and (l in self._vpt_active)
            if self.vpt_mode == "context" and not active:
                vpt_here = False                                # context cần adapter (bus)
            prompt_out = None
            layer_delta = None
            if vpt_here:
                a, _P, prompt_out, layer_delta, _viapt_info = self._attn_with_prompts(
                    blk, l, xn, hist_pre, hist_post, e0=e0,
                    prev_output=prev_prompt_output, prev_delta=prev_delta,
                )
                if self.use_ml and self.training and (l in self._ml_active):
                    self._ml_cache.append((l, blk, xn, a))      # a = output SAU MHSA (saliency agg, §3.3)
            else:
                a = blk.attn(xn)
            if blk.ls1 is not None:
                a = blk.ls1(a)
                if prompt_out is not None:
                    prompt_out = blk.ls1(prompt_out)
            if prompt_out is not None:
                prev_prompt_output = prompt_out
                prev_delta = layer_delta
                if l == len(bb.blocks) - 1:
                    final_prompt_output = prompt_out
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
        if self.prompt_head_mode == "concat":
            if final_prompt_output is None:
                raise RuntimeError("concat prompt head requires active prompts in the final block")
            final_prompt_output = bb.norm(final_prompt_output)
            feat = torch.cat([feat.unsqueeze(1), final_prompt_output], dim=1).flatten(1)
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
        if self.viapt_controller is not None and not self._viapt_da_active:
            return torch.zeros((), device=labels.device)
        from .ext.vpt import proxy_anchor_loss
        pc = self.prompt_class_mask.to(labels.device)
        total, n = torch.zeros((), device=labels.device), 0
        for l, blk, xn, a in self._ml_cache:
            if self.ml_proxy == "raw" or self.vpt_base_mode == "semantic":
                proxy_embed = self.raw_prompts.prompt[l]             # (P,D), static per layer
            else:
                # Stable class anchor for context-VPT.  The full prompt used by
                # MHSA remains U(P_base + delta(x)); delta(x) is deliberately
                # excluded from the proxy identity.
                if self.vpt_gen.P_base is None:
                    raise RuntimeError("metric loss is invalid for no-base context VPT")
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

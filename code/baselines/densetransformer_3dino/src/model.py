"""DenseTransformer-v3 adapters wrapped around the native 3DINO ViT backbone.

This is the requested backbone-only experiment.  The frozen transformer is the
native 3DINO ViT-L (including LayerScale and native 3D patch pretraining), while
the two trainable bypass branches are instantiated directly from v3's
``UnifiedDenseAdapter`` with its legacy settings:

* pre = Conv3D + channel attention; post = Conv3D + spatial attention;
* full-history concat over all tokens;
* legacy two-stage down projection and one Conv3D;
* post-dropout bus tap and adapter dropout 0.3.

No EViKO-v4 DenseBranch implementation is used here.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from densetransformer.src.model import (
    RawDeepPrompts,
    UnifiedDenseAdapter,
    semantic_proxy_anchor_loss,
)
from eviko_conv.backbone import build_3dino_backbone, inspect_3dino_ckpt


class DenseTransformer3DINO(nn.Module):
    def __init__(self, pretrained_path: str, num_classes: int = 5,
                 conv_dim: int = 16, window: int | None = None,
                 dropout_adapter: float = 0.3,
                 dense_mix: str = "concat",
                 prompt_mode: str = "none",
                 num_prompts: int = 5,
                 guided_prompts: int | None = None,
                 use_prompt_ml: bool = False,
                 ml_beta: float = 0.05,
                 ml_lambda: float = 0.05,
                 ml_margin: float = 0.1,
                 ml_alpha: float = 32.0,
                 ml_pool: str = "mean",
                 ml_last_n: int = 1,
                 task_grad_to_prompt: bool = True,
                 last_prompt_to_head: bool = False):
        super().__init__()
        if dense_mix not in {"concat", "weighted_sum"}:
            raise ValueError(f"dense_mix must be concat|weighted_sum, got {dense_mix}")
        meta = inspect_3dino_ckpt(pretrained_path)
        self.backbone, _ = build_3dino_backbone(
            pretrained_path,
            in_ch=1,
            patch=(12, 16, 16),
            num_patches=1000,
            frame_patch=12,
        )
        self.dim = int(meta["dim"])
        self.depth = int(meta["depth"])
        self.num_classes = int(num_classes)
        # v3 has window=depth=12, i.e. all earlier layers.  Preserve that
        # semantic invariant after swapping to the 24-block 3DINO backbone.
        self.window = self.depth if window is None or int(window) <= 0 else int(window)
        self.dense_mix = dense_mix
        if self.window > self.depth:
            raise ValueError(f"window={self.window} exceeds backbone depth={self.depth}")

        common = dict(
            D=self.dim,
            conv_dim=conv_dim,
            window_size=self.window,
            dropout_adapter=dropout_adapter,
            channel_reduction_ratio=2,
            spatial_kernel_size=7,
            use_pre_activation=True,
            use_post_activation=False,
            patch_size=(10, 10, 10),
            dense_mix=dense_mix,
            dense_token_scope="all",
            down_style="legacy_two_stage",
            conv_style="single",
            activation_style="legacy",
            bus_tap="post_dropout",
        )
        self.pre_adapters = nn.ModuleList([
            UnifiedDenseAdapter(mode="conv_channel", **common)
            for _ in range(self.depth)
        ])
        self.post_adapters = nn.ModuleList([
            UnifiedDenseAdapter(mode="conv_spatial", **common)
            for _ in range(self.depth)
        ])
        if dense_mix == "weighted_sum":
            # Same learned, zero-initialized (therefore initially uniform after
            # softmax) full-history mixer as DenseTransformer-v3.
            self.pre_dense_W = nn.Parameter(torch.zeros(self.depth, self.depth))
            self.post_dense_W = nn.Parameter(torch.zeros(self.depth, self.depth))
        else:
            self.register_parameter("pre_dense_W", None)
            self.register_parameter("post_dense_W", None)
        self.head = nn.Linear(self.dim, num_classes)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        # IMPORTANT: prompt parameters are intentionally constructed only after
        # adapters, dense weights, and head.  Seed-42 shared tensors therefore
        # remain identical to the audited prompt-free decision-4 anchor.
        if prompt_mode not in {"none", "davpt"}:
            raise ValueError(f"prompt_mode must be none|davpt, got {prompt_mode}")
        if num_prompts < 1:
            raise ValueError("num_prompts must be positive")
        guided = num_prompts if guided_prompts is None else int(guided_prompts)
        if not 1 <= guided <= min(num_prompts, num_classes):
            raise ValueError(
                "guided_prompts must be in [1, min(num_prompts, num_classes)], "
                f"got guided={guided}, prompts={num_prompts}, classes={num_classes}"
            )
        if use_prompt_ml and prompt_mode == "none":
            raise ValueError("semantic ML requires prompt_mode=davpt")
        if ml_pool != "mean":
            raise ValueError("3DINO W24 sweep fixes ml_pool=mean")
        if not 1 <= int(ml_last_n) <= self.depth:
            raise ValueError(f"ml_last_n must be in [1,{self.depth}], got {ml_last_n}")

        self.prompt_mode = prompt_mode
        self.num_prompts = int(num_prompts)
        self.guided_prompts = guided
        self.use_prompt_ml = bool(use_prompt_ml)
        self.ml_beta = float(ml_beta)
        self.ml_lambda = float(ml_lambda)
        self.ml_margin = float(ml_margin)
        self.ml_alpha = float(ml_alpha)
        self.ml_pool = ml_pool
        self.ml_last_n = int(ml_last_n)
        self._ml_active = set(range(self.depth - self.ml_last_n, self.depth))
        self.task_grad_to_prompt = bool(task_grad_to_prompt)
        self.last_prompt_to_head = bool(last_prompt_to_head)
        self.raw_prompts = (
            RawDeepPrompts(self.depth, self.num_prompts, self.dim)
            if self.prompt_mode == "davpt" else None
        )
        initial_mapping = torch.zeros(self.guided_prompts, num_classes, dtype=torch.bool)
        for class_idx in range(num_classes):
            prompt_idx = min(
                class_idx * self.guided_prompts // num_classes,
                self.guided_prompts - 1,
            )
            initial_mapping[prompt_idx, class_idx] = True
        self.register_buffer("prompt_class_mask", initial_mapping)
        self.register_buffer(
            "semantic_centers", torch.zeros(self.guided_prompts, self.dim)
        )
        self.register_buffer("semantic_centers_valid", torch.tensor(False))
        self.register_buffer(
            "_semantic_sum", torch.zeros(num_classes, self.dim), persistent=False
        )
        self.register_buffer(
            "_semantic_count", torch.zeros(num_classes), persistent=False
        )
        self._ml_cache = []
        self._last_cls = None

        # Frozen 3DINO is reconstructed from pretrained_path on every process;
        # checkpoints store only adapters/head plus optimizer/scheduler state.
        self.checkpoint_trainable_only = True

        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self.backbone.eval()
            self.pre_adapters.train()
            self.post_adapters.train()
            self.head.train()
            if self.raw_prompts is not None:
                self.raw_prompts.train()
        return self

    def prompt_parameters(self):
        """Raw-prompt parameters affected by the task-gradient surgery."""
        if self.raw_prompts is None:
            return []
        return [p for p in self.raw_prompts.parameters() if p.requires_grad]

    def adapter_parameters(self):
        """Trainable feature-path parameters used for ML gradient diagnostics."""
        params = [
            p for module in (self.pre_adapters, self.post_adapters)
            for p in module.parameters() if p.requires_grad
        ]
        for p in (self.pre_dense_W, self.post_dense_W):
            if p is not None and p.requires_grad:
                params.append(p)
        return params

    @staticmethod
    def _weighted_history(history: list, layer_idx: int, weights: torch.Tensor):
        if layer_idx == 0 or not history:
            return None
        n = len(history)
        alpha = torch.softmax(weights[layer_idx, :n], dim=0)
        mixed = alpha[0] * history[0]
        for previous_idx in range(1, n):
            mixed = mixed + alpha[previous_idx] * history[previous_idx]
        return mixed

    @torch.no_grad()
    def reset_semantic_stats(self):
        self._semantic_sum.zero_()
        self._semantic_count.zero_()

    @torch.no_grad()
    def accumulate_semantic_stats(self, labels):
        if not self.use_prompt_ml or self._last_cls is None:
            return
        features = self._last_cls.float()
        for class_idx in range(self.num_classes):
            selected = labels == class_idx
            if selected.any():
                self._semantic_sum[class_idx].add_(features[selected].sum(dim=0))
                self._semantic_count[class_idx].add_(selected.sum())

    @torch.no_grad()
    def refresh_prompt_mapping(self):
        if not self.use_prompt_ml or not bool((self._semantic_count > 0).all()):
            return
        reps = F.normalize(
            self._semantic_sum / self._semantic_count.unsqueeze(1), dim=-1
        )
        if self.guided_prompts == self.num_classes:
            assignments = torch.arange(self.num_classes, device=reps.device)
            centers = reps
        else:
            if bool(self.semantic_centers_valid):
                centers = F.normalize(self.semantic_centers.float(), dim=-1)
            else:
                chosen = [0]
                while len(chosen) < self.guided_prompts:
                    distance = 1.0 - reps @ reps[chosen].t()
                    nearest = distance.min(dim=1).values
                    nearest[torch.tensor(chosen, device=reps.device)] = -1
                    chosen.append(int(nearest.argmax()))
                centers = reps[chosen]
            for _ in range(25):
                assignments = torch.argmax(reps @ centers.t(), dim=1)
                updated = []
                for prompt_idx in range(self.guided_prompts):
                    members = reps[assignments == prompt_idx]
                    updated.append(
                        F.normalize(members.mean(dim=0), dim=0)
                        if members.numel() else centers[prompt_idx]
                    )
                new_centers = torch.stack(updated)
                if torch.allclose(new_centers, centers, atol=1e-5, rtol=1e-4):
                    centers = new_centers
                    break
                centers = new_centers
        mapping = torch.zeros_like(self.prompt_class_mask)
        mapping[assignments, torch.arange(self.num_classes, device=reps.device)] = True
        self.prompt_class_mask.copy_(mapping)
        self.semantic_centers.copy_(centers.to(self.semantic_centers.dtype))
        self.semantic_centers_valid.fill_(True)

    def ml_loss_components(self, labels):
        """Return raw and weighted DA-VPT terms, averaged across guided blocks."""
        zero = torch.zeros((), device=labels.device, dtype=torch.float32)
        result = {
            "patch_raw": zero,
            "cls_raw": zero,
            "patch_weighted": zero,
            "cls_weighted": zero,
            "total": zero,
            "guided_layers": len(self._ml_cache),
        }
        if not self.use_prompt_ml or not self._ml_cache:
            return result
        patch_total, cls_total = zero, zero
        for proxy_q, token_features in self._ml_cache:
            cls_features = token_features[:, 0]
            patch_samples = token_features[:, 1:].mean(dim=1)
            patch_total = patch_total + semantic_proxy_anchor_loss(
                proxy_q[:self.guided_prompts], patch_samples, labels,
                self.prompt_class_mask, self.ml_margin, self.ml_alpha,
            )
            cls_total = cls_total + semantic_proxy_anchor_loss(
                proxy_q[:self.guided_prompts], cls_features, labels,
                self.prompt_class_mask, self.ml_margin, self.ml_alpha,
            )
        count = len(self._ml_cache)
        patch_raw = patch_total / count
        cls_raw = cls_total / count
        patch_weighted = self.ml_beta * patch_raw
        cls_weighted = self.ml_lambda * cls_raw
        return {
            "patch_raw": patch_raw,
            "cls_raw": cls_raw,
            "patch_weighted": patch_weighted,
            "cls_weighted": cls_weighted,
            "total": patch_weighted + cls_weighted,
            "guided_layers": count,
        }

    def ml_loss(self, labels):
        return self.ml_loss_components(labels)["total"]

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        bb = self.backbone
        x = bb.patch_embed(image)
        batch = x.shape[0]
        x = torch.cat([bb.cls_token.expand(batch, -1, -1), x], dim=1)
        x = x + bb.pos_embed

        history_pre, history_post = [], []
        self._ml_cache = []
        final_prompt_output = None
        for layer_idx, block in enumerate(bb.blocks):
            x_norm = block.norm1(x)
            dense_pre = (
                self._weighted_history(history_pre, layer_idx, self.pre_dense_W)
                if self.dense_mix == "weighted_sum" else None
            )
            a_pre, up_pre = self.pre_adapters[layer_idx](
                x_norm, history_pre, dense_in=dense_pre
            )
            history_pre.append(a_pre)

            if self.raw_prompts is None:
                attention = block.attn(x_norm)
            else:
                raw_prompt = self.raw_prompts.layer(layer_idx, batch)
                # The v3 Attention normalizes the concatenated prompt+tokens
                # internally. Native 3DINO receives already-normalized tokens,
                # so apply the same frozen norm to raw prompts explicitly.
                norm_prompt = block.norm1(raw_prompt)
                prompted_attention = block.attn(torch.cat([norm_prompt, x_norm], dim=1))
                prompt_attention = prompted_attention[:, :self.num_prompts]
                attention = prompted_attention[:, self.num_prompts:]
                if self.use_prompt_ml and layer_idx in self._ml_active:
                    proxy_qkv = block.attn.qkv(norm_prompt[0])
                    proxy_q = proxy_qkv[..., :self.dim]
                    self._ml_cache.append((proxy_q, attention))
                if layer_idx == self.depth - 1:
                    final_prompt_output = prompt_attention
            if block.ls1 is not None:
                attention = block.ls1(attention)
                if final_prompt_output is not None and layer_idx == self.depth - 1:
                    final_prompt_output = block.ls1(final_prompt_output)
            x = x + attention + up_pre

            x_norm2 = block.norm2(x)
            dense_post = (
                self._weighted_history(history_post, layer_idx, self.post_dense_W)
                if self.dense_mix == "weighted_sum" else None
            )
            a_post, up_post = self.post_adapters[layer_idx](
                x_norm2, history_post, dense_in=dense_post
            )
            history_post.append(a_post)

            mlp = block.mlp(x_norm2)
            if block.ls2 is not None:
                mlp = block.ls2(mlp)
            x = x + mlp + up_post

            if len(history_pre) > self.window:
                history_pre = history_pre[-self.window:]
            if len(history_post) > self.window:
                history_post = history_post[-self.window:]

        x = bb.norm(x)
        self._last_cls = x[:, 0].detach()
        pooled = x[:, 0]
        if self.last_prompt_to_head:
            if final_prompt_output is None:
                raise RuntimeError("last_prompt_to_head requires prompt_mode=davpt")
            final_prompt_output = bb.norm(final_prompt_output)
            pooled = torch.cat([pooled.unsqueeze(1), final_prompt_output], dim=1).mean(dim=1)
        return self.head(pooled)


def build_model(cfg):
    kwargs = cfg.model_kwargs or {}
    return DenseTransformer3DINO(
        pretrained_path=cfg.pretrained_path,
        num_classes=cfg.num_classes,
        conv_dim=int(kwargs.get("conv_dim", 16)),
        window=kwargs.get("window"),
        dropout_adapter=float(kwargs.get("dropout_adapter", 0.3)),
        dense_mix=str(kwargs.get("dense_mix", "concat")),
        prompt_mode=str(kwargs.get("prompt_mode", "none")),
        num_prompts=int(kwargs.get("num_prompts", 5)),
        guided_prompts=kwargs.get("guided_prompts"),
        use_prompt_ml=bool(kwargs.get("use_prompt_ml", False)),
        ml_beta=float(kwargs.get("ml_beta", 0.05)),
        ml_lambda=float(kwargs.get("ml_lambda", 0.05)),
        ml_margin=float(kwargs.get("ml_margin", 0.1)),
        ml_alpha=float(kwargs.get("ml_alpha", 32.0)),
        ml_pool=str(kwargs.get("ml_pool", "mean")),
        ml_last_n=int(kwargs.get("ml_last_n", 1)),
        task_grad_to_prompt=bool(kwargs.get("task_grad_to_prompt", True)),
        last_prompt_to_head=bool(kwargs.get("last_prompt_to_head", False)),
    )

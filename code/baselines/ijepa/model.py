"""Protocol-faithful downstream adapters for the local I-JEPA checkpoint.

The checkpoint is the official-style patch-only ViT-B encoder trained on MRI.
It has no CLS token, so this module deliberately keeps the token stream at
1,000 patch tokens and uses the official downstream mean pool.  The frozen
``target_encoder`` branch is used for every queue entry; the online encoder is
not silently substituted.

DenseBus is implemented here rather than reusing the historical CLS-aware
adapter.  This keeps the exact 10x10x10 patch geometry and avoids inventing a
synthetic CLS token.  For DA-VPT, raw prompts are concatenated only for MHSA
and removed immediately afterwards, preserving the patch-only backbone.  The
DA-VPT metric term therefore has a patch/global mean component; a CLS term is
explicitly not applicable to this I-JEPA architecture.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from densetransformer.src.model import (
    ChannelAttention3D,
    QuickGELU,
    RawDeepPrompts,
    SpatialAttention3D,
    semantic_proxy_anchor_loss,
)


IJepaDim = 768
IJepaDepth = 12
IJepaHeads = 12
IJepaMlpDim = 3072
IJepaPatch = (12, 16, 16)
IJepaGrid = (10, 10, 10)
IJepaNumPatches = 1000


class IJEPAAttention(nn.Module):
    """Official I-JEPA MHSA parameter layout with memory-safe SDPA."""

    def __init__(self, dim: int = IJepaDim, heads: int = IJepaHeads):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.heads = int(heads)
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(
            batch, tokens, 3, self.heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended.transpose(1, 2).reshape(batch, tokens, dim)
        return self.proj(attended)


class IJEPAFeedForward(nn.Module):
    """The checkpoint's GELU MLP with timm-compatible fc1/fc2 names."""

    def __init__(self, dim: int = IJepaDim, hidden_dim: int = IJepaMlpDim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class IJEPABlock(nn.Module):
    """Pre-LN ViT block; residuals are assembled by the wrapper for adapters."""

    def __init__(
        self,
        dim: int = IJepaDim,
        heads: int = IJepaHeads,
        mlp_dim: int = IJepaMlpDim,
    ):
        super().__init__()
        # The official I-JEPA ViT uses eps=1e-6.  This is part of the loader
        # contract: changing it would make a nominally identical checkpoint a
        # different downstream backbone.
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = IJEPAAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = IJEPAFeedForward(dim, mlp_dim)


class IJEPAEncoder(nn.Module):
    """Patch-only I-JEPA ViT-B encoder, keyed exactly like the checkpoint."""

    def __init__(
        self,
        dim: int = IJepaDim,
        depth: int = IJepaDepth,
        heads: int = IJepaHeads,
        mlp_dim: int = IJepaMlpDim,
        in_ch: int = 1,
        patch: tuple[int, int, int] = IJepaPatch,
        num_patches: int = IJepaNumPatches,
    ):
        super().__init__()
        self.dim = int(dim)
        self.depth = int(depth)
        self.num_patches = int(num_patches)
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv3d(
            in_ch, dim, kernel_size=patch, stride=patch
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, dim))
        self.blocks = nn.ModuleList(
            [IJEPABlock(dim, heads, mlp_dim) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed.proj(x)
        x = x.flatten(2).transpose(1, 2)
        if x.shape[1] != self.num_patches:
            raise RuntimeError(
                "I-JEPA input produced an unexpected number of patch tokens: "
                f"{x.shape[1]} != {self.num_patches}; expected input grid "
                f"{IJepaGrid} for patch={IJepaPatch}"
            )
        x = x + self.pos_embed
        for block in self.blocks:
            x = x + block.attn(block.norm1(x))
            x = x + block.mlp(block.norm2(x))
        return self.norm(x)


def load_ijepa_target_encoder(
    model: IJEPAEncoder, checkpoint_path: str, source_branch: str = "target_encoder"
) -> dict[str, Any]:
    """Load one exact nested I-JEPA branch and return a provenance audit."""

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"I-JEPA checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    if not isinstance(checkpoint, dict) or source_branch not in checkpoint:
        keys = list(checkpoint)[:20] if isinstance(checkpoint, dict) else type(checkpoint)
        raise RuntimeError(
            f"I-JEPA checkpoint has no {source_branch!r} branch; top-level keys={keys}"
        )
    source = checkpoint[source_branch]
    if not isinstance(source, dict):
        raise RuntimeError(f"I-JEPA branch {source_branch!r} is not a state dict")
    normalized = {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in source.items()
    }
    expected = set(model.state_dict())
    actual = set(normalized)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise RuntimeError(
            "I-JEPA architecture/checkpoint mismatch: "
            f"missing={missing[:8]} unexpected={unexpected[:8]}"
        )
    model.load_state_dict(normalized, strict=True)
    return {
        "checkpoint_path": os.path.abspath(checkpoint_path),
        "source_branch": source_branch,
        "source_key_count": len(source),
        "loaded_key_count": len(normalized),
        "missing_keys": [],
        "unexpected_keys": [],
        "checkpoint_top_level_keys": sorted(checkpoint.keys()),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_format": "pytorch-zip-nested-state-dict",
        "architecture": {
            "dim": IJepaDim,
            "depth": IJepaDepth,
            "heads": IJepaHeads,
            "mlp_dim": IJepaMlpDim,
            "patch": IJepaPatch,
            "grid": IJepaGrid,
            "num_patches": IJepaNumPatches,
            "has_cls_token": False,
            "layer_norm_eps": 1e-6,
        },
    }


class PatchDenseAdapter(nn.Module):
    """CLS-free equivalent of the audited legacy two-stage DenseBus adapter."""

    def __init__(
        self,
        dim: int = IJepaDim,
        conv_dim: int = 16,
        window: int = 12,
        dropout: float = 0.3,
        mode: str = "conv_channel",
        dense_mix: str = "concat",
    ):
        super().__init__()
        if mode not in {"conv_channel", "conv_spatial"}:
            raise ValueError(f"unsupported I-JEPA adapter mode: {mode}")
        if dense_mix not in {"concat", "weighted_sum"}:
            raise ValueError(f"unsupported I-JEPA adapter dense_mix: {dense_mix}")
        if window < 1:
            raise ValueError("I-JEPA DenseBus window must be positive")
        self.dim = int(dim)
        self.conv_dim = int(conv_dim)
        self.window = int(window)
        self.mode = mode
        self.dense_mix = dense_mix
        input_dim = dim + window * conv_dim if dense_mix == "concat" else dim
        self.down = nn.Linear(input_dim, 2 * conv_dim)
        self.reduce_to_conv = nn.Linear(2 * conv_dim, conv_dim)
        self.down_act = QuickGELU()
        self.conv3d = nn.Conv3d(conv_dim, conv_dim, kernel_size=3, padding=1)
        self.channel_attn = (
            ChannelAttention3D(conv_dim, reduction_ratio=2)
            if mode == "conv_channel"
            else None
        )
        self.spatial_attn = (
            SpatialAttention3D(kernel_size=7)
            if mode == "conv_spatial"
            else None
        )
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(conv_dim, dim)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.down.bias)
        nn.init.xavier_uniform_(self.reduce_to_conv.weight)
        nn.init.zeros_(self.reduce_to_conv.bias)
        nn.init.xavier_uniform_(self.conv3d.weight)
        nn.init.zeros_(self.conv3d.bias)
        # Identity at initialization, exactly as the audited DenseTransformer
        # adapter.  The bypass learns only after an optimizer step.
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def _previous_concat(
        self, x_norm: torch.Tensor, history: list[torch.Tensor]
    ) -> torch.Tensor:
        use = history[-self.window:]
        missing = self.window - len(use)
        if missing:
            zeros = [
                x_norm.new_zeros(
                    x_norm.shape[0], x_norm.shape[1], self.conv_dim
                )
                for _ in range(missing)
            ]
            use = zeros + use
        return torch.cat(use, dim=-1)

    def _transform(self, reduced: torch.Tensor) -> torch.Tensor:
        batch, tokens, channels = reduced.shape
        grid = reduced.reshape(batch, *IJepaGrid, channels).permute(0, 4, 1, 2, 3)
        # ``activation_style=legacy`` + ``use_pre_activation=True`` in the
        # audited DenseTransformer adapter applies QuickGELU both before the
        # Conv3D and between Conv3D and CBAM.  Keep that placement for the
        # patch-only equivalent.
        grid = QuickGELU()(grid)
        grid = self.conv3d(grid)
        grid = QuickGELU()(grid)
        if self.channel_attn is not None:
            grid = self.channel_attn(grid)
        if self.spatial_attn is not None:
            grid = self.spatial_attn(grid)
        return grid.permute(0, 2, 3, 4, 1).reshape(batch, tokens, channels)

    def forward(
        self,
        x_norm: torch.Tensor,
        history: list[torch.Tensor],
        dense_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x_norm.shape[1] != IJepaNumPatches:
            raise RuntimeError(f"I-JEPA DenseBus expected 1000 tokens, got {x_norm.shape[1]}")
        if self.dense_mix == "concat":
            cat = torch.cat([x_norm, self._previous_concat(x_norm, history)], dim=-1)
        else:
            cat = x_norm
        reduced = self.reduce_to_conv(self.down_act(self.down(cat)))
        if dense_in is not None:
            reduced = reduced + dense_in
        bus = self._transform(reduced)
        bus = self.dropout(bus)
        return bus, self.up(bus)


class IJEPAForClassification(nn.Module):
    """Frozen target-encoder I-JEPA downstream classifier."""

    def __init__(
        self,
        pretrained_path: str,
        num_classes: int = 5,
        conv_dim: int = 16,
        window: int = 12,
        dropout_adapter: float = 0.3,
        dense_mix: str = "concat",
        adapter_mode: str = "densebus",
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
    ):
        super().__init__()
        if dense_mix not in {"concat", "weighted_sum"}:
            raise ValueError("I-JEPA dense_mix must be concat|weighted_sum")
        if adapter_mode not in {"densebus", "none"}:
            raise ValueError("I-JEPA adapter_mode must be densebus|none")
        if prompt_mode not in {"none", "davpt"}:
            raise ValueError("I-JEPA prompt_mode must be none|davpt")
        if prompt_mode == "none" and use_prompt_ml:
            raise ValueError("I-JEPA semantic ML requires prompt_mode=davpt")
        if ml_pool != "mean":
            raise ValueError("I-JEPA DA-VPT uses the protocol mean pool")
        if int(num_prompts) < 1:
            raise ValueError("num_prompts must be positive")

        self.dim = IJepaDim
        self.depth = IJepaDepth
        self.num_classes = int(num_classes)
        self.window = int(window)
        self.dense_mix = dense_mix
        self.adapter_mode = adapter_mode
        self.use_adapters = adapter_mode == "densebus"
        self.prompt_mode = prompt_mode
        self.num_prompts = int(num_prompts)
        self.guided_prompts = (
            self.num_prompts if guided_prompts is None else int(guided_prompts)
        )
        if not 1 <= self.guided_prompts <= min(self.num_prompts, self.num_classes):
            raise ValueError("guided_prompts must cover at least one valid class prompt")
        self.use_prompt_ml = bool(use_prompt_ml)
        self.ml_beta = float(ml_beta)
        self.ml_lambda = float(ml_lambda)
        self.ml_margin = float(ml_margin)
        self.ml_alpha = float(ml_alpha)
        self.ml_pool = ml_pool
        self.ml_last_n = int(ml_last_n)
        if not 1 <= self.ml_last_n <= self.depth:
            raise ValueError(f"ml_last_n must be in [1,{self.depth}]")
        self._ml_active = set(range(self.depth - self.ml_last_n, self.depth))
        self.task_grad_to_prompt = bool(task_grad_to_prompt)

        self.encoder = IJEPAEncoder()
        self.pretrain_load_audit = load_ijepa_target_encoder(
            self.encoder, pretrained_path, source_branch="target_encoder"
        )
        self.pretrained_path = os.path.abspath(pretrained_path)

        self.pre_adapters = nn.ModuleList()
        self.post_adapters = nn.ModuleList()
        if self.use_adapters:
            if self.window < 1:
                raise ValueError("DenseBus requires window >= 1")
            self.pre_adapters.extend(
                PatchDenseAdapter(
                    dim=self.dim,
                    conv_dim=conv_dim,
                    window=self.window,
                    dropout=dropout_adapter,
                    mode="conv_channel",
                    dense_mix=dense_mix,
                )
                for _ in range(self.depth)
            )
            self.post_adapters.extend(
                PatchDenseAdapter(
                    dim=self.dim,
                    conv_dim=conv_dim,
                    window=self.window,
                    dropout=dropout_adapter,
                    mode="conv_spatial",
                    dense_mix=dense_mix,
                )
                for _ in range(self.depth)
            )
        if self.use_adapters and dense_mix == "weighted_sum":
            self.pre_dense_W = nn.Parameter(torch.zeros(self.depth, self.depth))
            self.post_dense_W = nn.Parameter(torch.zeros(self.depth, self.depth))
        else:
            self.register_parameter("pre_dense_W", None)
            self.register_parameter("post_dense_W", None)

        self.head = nn.Linear(self.dim, num_classes)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.raw_prompts = (
            RawDeepPrompts(self.depth, self.num_prompts, self.dim)
            if prompt_mode == "davpt"
            else None
        )

        mapping = torch.zeros(self.guided_prompts, num_classes, dtype=torch.bool)
        for class_idx in range(num_classes):
            prompt_idx = min(
                class_idx * self.guided_prompts // num_classes,
                self.guided_prompts - 1,
            )
            mapping[prompt_idx, class_idx] = True
        self.register_buffer("prompt_class_mask", mapping)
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
        self._ml_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._last_pooled: torch.Tensor | None = None
        self.checkpoint_trainable_only = True
        self.protocol_notes = {
            "backbone_source": "target_encoder",
            "has_cls_token": False,
            "downstream_pool": "mean_over_1000_patch_tokens_after_final_norm",
            "densebus_scope": "patch_only",
            "davpt_cls_metric_term": "not_applicable_no_cls",
            "davpt_ml_lambda_requested": self.ml_lambda,
        }
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        # The target encoder is frozen and must not acquire train-mode behavior
        # if a future checkpoint adds dropout-like modules.
        self.encoder.eval()
        if mode:
            self.pre_adapters.train()
            self.post_adapters.train()
            self.head.train()
            if self.raw_prompts is not None:
                self.raw_prompts.train()
        return self

    def prompt_parameters(self):
        if self.raw_prompts is None:
            return []
        return [p for p in self.raw_prompts.parameters() if p.requires_grad]

    def adapter_parameters(self):
        params = [
            p
            for module in (self.pre_adapters, self.post_adapters)
            for p in module.parameters()
            if p.requires_grad
        ]
        for parameter in (self.pre_dense_W, self.post_dense_W):
            if parameter is not None and parameter.requires_grad:
                params.append(parameter)
        return params

    def dense_scalar_parameters(self):
        return []

    def set_dense_scalar_schedule(self, epoch: int, total_epochs: int):
        return None

    @staticmethod
    def _weighted_history(
        history: list[torch.Tensor], layer_idx: int, weights: torch.Tensor
    ) -> torch.Tensor | None:
        if layer_idx == 0 or not history:
            return None
        alpha = torch.softmax(weights[layer_idx, : len(history)], dim=0)
        mixed = alpha[0] * history[0]
        for index in range(1, len(history)):
            mixed = mixed + alpha[index] * history[index]
        return mixed

    @torch.no_grad()
    def reset_semantic_stats(self):
        self._semantic_sum.zero_()
        self._semantic_count.zero_()

    @torch.no_grad()
    def accumulate_semantic_stats(self, labels):
        if not self.use_prompt_ml or self._last_pooled is None:
            return
        features = self._last_pooled.float()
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
            centers = (
                F.normalize(self.semantic_centers.float(), dim=-1)
                if bool(self.semantic_centers_valid)
                else reps[: self.guided_prompts]
            )
            for _ in range(25):
                assignments = torch.argmax(reps @ centers.t(), dim=1)
                updated = []
                for prompt_idx in range(self.guided_prompts):
                    members = reps[assignments == prompt_idx]
                    updated.append(
                        F.normalize(members.mean(dim=0), dim=0)
                        if members.numel()
                        else centers[prompt_idx]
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
        patch_total = zero
        for proxy_q, patch_attention in self._ml_cache:
            patch_samples = patch_attention.mean(dim=1)
            patch_total = patch_total + semantic_proxy_anchor_loss(
                proxy_q[: self.guided_prompts],
                patch_samples,
                labels,
                self.prompt_class_mask,
                self.ml_margin,
                self.ml_alpha,
            )
        patch_raw = patch_total / len(self._ml_cache)
        patch_weighted = self.ml_beta * patch_raw
        # I-JEPA has no CLS token.  Do not manufacture one merely to make the
        # generic DA-VPT logger look symmetric; protocol_notes records this
        # explicit structural adaptation.
        return {
            "patch_raw": patch_raw,
            "cls_raw": zero,
            "patch_weighted": patch_weighted,
            "cls_weighted": zero,
            "total": patch_weighted,
            "guided_layers": len(self._ml_cache),
        }

    def ml_loss(self, labels):
        return self.ml_loss_components(labels)["total"]

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self.encoder.patch_embed.proj(image)
        x = x.flatten(2).transpose(1, 2)
        if x.shape[1] != IJepaNumPatches:
            raise RuntimeError(f"I-JEPA expects 1000 patch tokens, got {x.shape[1]}")
        x = x + self.encoder.pos_embed
        history_pre: list[torch.Tensor] = []
        history_post: list[torch.Tensor] = []
        self._ml_cache = []
        for layer_idx, block in enumerate(self.encoder.blocks):
            x_norm = block.norm1(x)
            if self.use_adapters:
                if self.dense_mix == "weighted_sum":
                    dense_pre = self._weighted_history(
                        history_pre, layer_idx, self.pre_dense_W
                    )
                else:
                    dense_pre = None
                bus_pre, up_pre = self.pre_adapters[layer_idx](
                    x_norm, history_pre, dense_in=dense_pre
                )
                history_pre.append(bus_pre)
            else:
                up_pre = 0.0

            if self.raw_prompts is None:
                attention = block.attn(x_norm)
            else:
                raw_prompt = self.raw_prompts.layer(layer_idx, x.shape[0])
                norm_prompt = block.norm1(raw_prompt)
                prompted = block.attn(torch.cat([norm_prompt, x_norm], dim=1))
                prompt_attention = prompted[:, : self.num_prompts]
                attention = prompted[:, self.num_prompts :]
                if self.use_prompt_ml and layer_idx in self._ml_active:
                    proxy_q = block.attn.qkv(norm_prompt[0])[..., : self.dim]
                    self._ml_cache.append((proxy_q, attention))

            x = x + attention + up_pre
            x_norm2 = block.norm2(x)
            if self.use_adapters:
                if self.dense_mix == "weighted_sum":
                    dense_post = self._weighted_history(
                        history_post, layer_idx, self.post_dense_W
                    )
                else:
                    dense_post = None
                bus_post, up_post = self.post_adapters[layer_idx](
                    x_norm2, history_post, dense_in=dense_post
                )
                history_post.append(bus_post)
            else:
                up_post = 0.0
            x = x + block.mlp(x_norm2) + up_post

            if self.use_adapters:
                history_pre = history_pre[-self.window :]
                history_post = history_post[-self.window :]

        x = self.encoder.norm(x)
        pooled = x.mean(dim=1)
        self._last_pooled = pooled.detach()
        return self.head(pooled)


def build_model(cfg):
    kwargs = cfg.model_kwargs or {}
    return IJEPAForClassification(
        pretrained_path=cfg.pretrained_path,
        num_classes=cfg.num_classes,
        conv_dim=int(kwargs.get("conv_dim", 16)),
        window=int(kwargs.get("window", 12)),
        dropout_adapter=float(kwargs.get("dropout_adapter", 0.3)),
        dense_mix=str(kwargs.get("dense_mix", "concat")),
        adapter_mode=str(kwargs.get("adapter_mode", "densebus")),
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
    )

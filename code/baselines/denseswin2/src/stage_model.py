"""Stage-level Swin PEFT model for the 20GB ViT-L/Swin campaign.

The historical ``denseswin2`` path attaches adapters to every Swin block.  The
campaign agreed to a different unit of comparison: one pre adapter, one post
adapter, one DenseBus update, and one prompt update per Swin stage.  This file
keeps the pretrained encoder and windowed attention intact while making that
stage-level boundary explicit.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from densetransformer.src.model import semantic_proxy_anchor_loss
from .model import (
    ChannelAttention3D,
    QuickGELU,
    SpatialAttention3D,
)
from swin.src.model import SwinTransformer as SupremSwinViTEncoder


def create_suprem_swin_encoder():
    """Build the SuPreM SwinUNETR encoder used by the pretrained checkpoint.

    The segmentation decoder is intentionally absent.  The encoder definition
    is shared with the Swin baseline and uses the checkpoint's four 2-block
    stages; it must not be replaced with the older denseswin2 (2,2,6,2) trunk.
    """
    return SupremSwinViTEncoder(
        in_chans=1,
        embed_dim=48,
        window_size=(7, 7, 7),
        patch_size=(2, 2, 2),
        depths=(2, 2, 2, 2),
        num_heads=(3, 6, 12, 24),
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        use_checkpoint=False,
        spatial_dims=3,
        downsample="merging",
        use_v2=False,
    )


class StageDenseAdapter(nn.Module):
    """A v3-style Conv/attention adapter whose history unit is a stage."""

    def __init__(self, channels: int, conv_dim: int, window: int, mode: str, dropout: float):
        super().__init__()
        if mode not in {"conv_channel", "conv_spatial"}:
            raise ValueError(f"stage adapter mode must be conv_channel|conv_spatial, got {mode}")
        self.channels = int(channels)
        self.conv_dim = int(conv_dim)
        self.window = int(window)
        self.mode = mode
        self.down = nn.Conv3d(channels + window * conv_dim, conv_dim * 2, kernel_size=1)
        self.reduce = nn.Conv3d(conv_dim * 2, conv_dim, kernel_size=1)
        self.conv = nn.Conv3d(conv_dim, conv_dim, kernel_size=3, padding=1)
        self.channel = ChannelAttention3D(conv_dim, reduction_ratio=2) if mode == "conv_channel" else None
        self.spatial = SpatialAttention3D(kernel_size=7) if mode == "conv_spatial" else None
        self.up = nn.Conv3d(conv_dim, channels, kernel_size=1)
        self.dropout = nn.Dropout3d(float(dropout))
        self.act = QuickGELU()
        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.down.bias)
        nn.init.xavier_uniform_(self.reduce.weight)
        nn.init.zeros_(self.reduce.bias)
        nn.init.xavier_uniform_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def _history(self, x, previous):
        current = x.shape[2:]
        previous = list(previous)[-self.window:]
        values = []
        for item in previous:
            if item.shape[2:] != current:
                item = F.interpolate(item.detach(), size=current, mode="trilinear", align_corners=False)
            values.append(item)
        while len(values) < self.window:
            values.insert(0, x.new_zeros(x.shape[0], self.conv_dim, *current))
        return values

    def forward(self, x, previous, dense_in=None):
        history = self._history(x, previous)
        reduced_input = torch.cat([x, *history], dim=1)
        z = self.reduce(self.act(self.down(reduced_input)))
        if dense_in is not None:
            if dense_in.shape[2:] != z.shape[2:]:
                dense_in = F.interpolate(dense_in.detach(), size=z.shape[2:], mode="trilinear", align_corners=False)
            z = z + dense_in
        z = self.act(self.conv(z))
        if self.channel is not None:
            z = self.channel(z)
        if self.spatial is not None:
            z = self.spatial(z)
        bus = self.dropout(z)
        return bus, self.up(bus)


class StageSwinClassifier(nn.Module):
    """Frozen SuPreM Swin encoder with stage-level EViKO components."""

    def __init__(
        self,
        pretrained_path: str,
        num_classes: int = 5,
        conv_dim: int = 8,
        window: int = 4,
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
        task_grad_to_prompt: bool = True,
    ):
        super().__init__()
        if dense_mix not in {"concat", "weighted_sum"}:
            raise ValueError("stage-level Swin supports dense_mix=concat|weighted_sum")
        if prompt_mode not in {"none", "davpt", "dvpt"}:
            raise ValueError("stage-level Swin prompt_mode must be none|davpt|dvpt")
        if prompt_mode == "dvpt" and use_prompt_ml:
            raise ValueError("stage-level DVPT cannot use DA-VPT metric guidance")
        if prompt_mode == "davpt" and num_prompts != 5:
            raise ValueError("stage-level DA-VPT B2 uses five prompts")

        self.backbone = create_suprem_swin_encoder()
        self._load_suprem(pretrained_path)
        self.pretrained_path = str(pretrained_path)
        self.num_classes = int(num_classes)
        self.num_stages = 4
        self.stage_in = [48, 96, 192, 384]
        self.stage_out = [96, 192, 384, 768]
        self.conv_dim = int(conv_dim)
        self.window = int(window)
        self.dense_mix = dense_mix
        self.prompt_mode = prompt_mode
        self.num_prompts = int(num_prompts)
        self.guided_prompts = int(guided_prompts if guided_prompts is not None else num_prompts)
        self.use_prompt_ml = bool(use_prompt_ml)
        self.ml_beta = float(ml_beta)
        self.ml_lambda = float(ml_lambda)
        self.ml_margin = float(ml_margin)
        self.ml_alpha = float(ml_alpha)
        self.task_grad_to_prompt = bool(task_grad_to_prompt)
        self._ml_cache = []
        self._last_cls = None

        self.pre_adapters = nn.ModuleList([
            StageDenseAdapter(c, conv_dim, window, "conv_channel", dropout_adapter)
            for c in self.stage_in
        ])
        self.post_adapters = nn.ModuleList([
            StageDenseAdapter(c, conv_dim, window, "conv_spatial", dropout_adapter)
            for c in self.stage_out
        ])
        if dense_mix == "weighted_sum":
            self.pre_dense_W = nn.Parameter(torch.zeros(4, 4))
            self.post_dense_W = nn.Parameter(torch.zeros(4, 4))
        else:
            self.register_parameter("pre_dense_W", None)
            self.register_parameter("post_dense_W", None)

        prompt_count = 50 if prompt_mode == "dvpt" else 5
        self.prompt_banks = nn.ParameterList([
            nn.Parameter(torch.randn(prompt_count, c) * (c ** -0.5))
            for c in self.stage_out
        ])
        self.prompt_gate = nn.Parameter(torch.tensor(0.1))
        if prompt_mode == "none":
            for parameter in self.prompt_banks.parameters():
                parameter.requires_grad = False
            self.prompt_gate.requires_grad = False
        self.prompt_class_mask = torch.eye(num_classes, dtype=torch.bool)
        self.register_buffer("prompt_class_mask_buffer", self.prompt_class_mask, persistent=False)
        self.head = nn.Linear(self.stage_out[-1], num_classes)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.checkpoint_trainable_only = True

    def _load_suprem(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        source = checkpoint.get("net", checkpoint.get("state_dict", checkpoint))
        target = self.backbone.state_dict()
        loaded = 0
        loaded_target_keys = set()
        for key, value in source.items():
            candidates = [key]
            if "backbone.swinViT." in key:
                candidates.insert(0, key.replace("module.backbone.swinViT.", ""))
                candidates.insert(0, key.replace("backbone.swinViT.", ""))
            for candidate in candidates:
                if candidate in target and tuple(target[candidate].shape) == tuple(value.shape):
                    target[candidate] = value
                    loaded_target_keys.add(candidate)
                    loaded += 1
                    break
        if loaded < 100:
            raise RuntimeError(f"SuPreM checkpoint load is incomplete: matched {loaded} tensors")
        parameter_names = set(dict(self.backbone.named_parameters()))
        missing_parameters = sorted(parameter_names - loaded_target_keys)
        if missing_parameters:
            raise RuntimeError(
                "SuPreM checkpoint does not cover the complete frozen encoder: "
                f"loaded_tensors={loaded}/{len(target)} "
                f"missing_parameters={len(missing_parameters)} "
                f"sample={missing_parameters[:12]}"
            )
        self.backbone.load_state_dict(target, strict=False)
        self.pretrain_load_audit = {
            "checkpoint": str(path),
            "loaded_tensor_count": int(loaded),
            "target_state_tensor_count": len(target),
            "missing_parameter_count": 0,
            "backbone_random_fallback": False,
            "encoder": "swin.src.model.SwinTransformer",
            "block_depths": [2, 2, 2, 2],
            "decoder_used": False,
            "loader": "suprem_swinvit_shape_checked",
        }

    @staticmethod
    def _weighted(history, stage, weights):
        if not history:
            return None
        n = len(history)
        alpha = torch.softmax(weights[stage, :n], dim=0)
        result = history[0]
        if result.shape[2:] != history[-1].shape[2:]:
            result = result
        result = alpha[0] * result
        for index in range(1, n):
            item = history[index]
            if item.shape[2:] != result.shape[2:]:
                item = F.interpolate(item.detach(), size=result.shape[2:], mode="trilinear", align_corners=False)
            result = result + alpha[index] * item
        return result

    def _dense_input(self, history, stage, weights, target):
        if self.dense_mix != "weighted_sum" or not history:
            return None
        mixed = self._weighted(history, stage, weights)
        if mixed is not None and mixed.shape[2:] != target.shape[2:]:
            mixed = F.interpolate(mixed.detach(), size=target.shape[2:], mode="trilinear", align_corners=False)
        return mixed

    def _prompt_context(self, feature, stage):
        bank = self.prompt_banks[stage]
        pooled = feature.mean(dim=(2, 3, 4))
        scores = F.normalize(pooled.float(), dim=-1) @ F.normalize(bank.float(), dim=-1).t()
        weights = torch.softmax(scores, dim=-1)
        context = (weights @ bank.float()).to(dtype=feature.dtype)
        if self.prompt_mode == "davpt":
            self._ml_cache.append((bank, pooled))
        return context, pooled

    def forward(self, image):
        x = self.backbone.pos_drop(self.backbone.patch_embed(image))
        pre_history, post_history = [], []
        self._ml_cache = []
        final_context = None
        pre_weights = self.pre_dense_W
        post_weights = self.post_dense_W
        for stage in range(self.num_stages):
            dense_pre = self._dense_input(pre_history, stage, pre_weights, x)
            bus_pre, residual_pre = self.pre_adapters[stage](x, pre_history, dense_pre)
            x = x + residual_pre
            pre_history.append(bus_pre)
            x = (self.backbone.layers1[0] if stage == 0 else
                 self.backbone.layers2[0] if stage == 1 else
                 self.backbone.layers3[0] if stage == 2 else
                 self.backbone.layers4[0])(x.contiguous())
            dense_post = self._dense_input(post_history, stage, post_weights, x)
            bus_post, residual_post = self.post_adapters[stage](x, post_history, dense_post)
            x = x + residual_post
            post_history.append(bus_post)
            if self.prompt_mode != "none":
                final_context, _ = self._prompt_context(x, stage)
                x = x + self.prompt_gate.tanh() * final_context[:, :, None, None, None]
            if len(pre_history) > self.window:
                pre_history = pre_history[-self.window:]
            if len(post_history) > self.window:
                post_history = post_history[-self.window:]

        # Match the established Swin consumer: normalize the final stage only
        # for pooling, while keeping raw stage features for the next stage.
        x = self.backbone.proj_out(x, normalize=True)
        pooled = x.mean(dim=(2, 3, 4))
        self._last_cls = pooled.detach()
        if final_context is not None:
            final_context = F.layer_norm(final_context, (final_context.shape[-1],))
            pooled = pooled + self.prompt_gate.tanh() * final_context.to(pooled.dtype)
        return self.head(pooled)

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self.backbone.eval()
        return self

    def prompt_parameters(self):
        return list(self.prompt_banks.parameters()) if self.prompt_mode == "davpt" else []

    def adapter_parameters(self):
        return [p for name, p in self.named_parameters() if p.requires_grad and "prompt_banks" not in name]

    def dense_scalar_parameters(self):
        return [p for p in (self.pre_dense_W, self.post_dense_W) if p is not None]

    def reset_semantic_stats(self):
        return None

    def accumulate_semantic_stats(self, labels):
        return None

    def refresh_prompt_mapping(self):
        return None

    def ml_loss_components(self, labels):
        zero = labels.new_zeros((), dtype=torch.float32)
        if not self.use_prompt_ml or not self._ml_cache:
            return {"patch_raw": zero, "cls_raw": zero, "patch_weighted": zero,
                    "cls_weighted": zero, "total": zero, "guided_layers": 0}
        raw = zero
        for bank, pooled in self._ml_cache[-1:]:
            raw = raw + semantic_proxy_anchor_loss(
                bank, pooled, labels, self.prompt_class_mask_buffer,
                self.ml_margin, self.ml_alpha,
            )
        raw = raw / max(1, len(self._ml_cache[-1:]))
        weighted = (self.ml_beta + self.ml_lambda) * raw
        return {"patch_raw": raw, "cls_raw": raw, "patch_weighted": self.ml_beta * raw,
                "cls_weighted": self.ml_lambda * raw, "total": weighted,
                "guided_layers": 1}

    def ml_loss(self, labels):
        return self.ml_loss_components(labels)["total"]

    def get_model_summary(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return {"model_config": {"stage_level": True, "dense_mix": self.dense_mix,
                                  "prompt_mode": self.prompt_mode},
                "adapter_stats": {"total_params": total, "adapter_params": trainable,
                                   "adapter_ratio": trainable / max(1, total)}}


def build_model(cfg):
    kwargs = cfg.model_kwargs or {}
    return StageSwinClassifier(
        pretrained_path=cfg.pretrained_path,
        num_classes=cfg.num_classes,
        conv_dim=int(kwargs.get("conv_dim", 8)),
        window=int(kwargs.get("window", 4)),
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
        task_grad_to_prompt=bool(kwargs.get("task_grad_to_prompt", True)),
    )

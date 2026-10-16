"""ImageNet ViT-L/16 PEFT branches combined with the DA-VPT B2 recipe."""

from __future__ import annotations

import torch
from torch import nn

from baselines.densetransformer.src.model import (
    UnifiedVisionTransformer,
    semantic_proxy_anchor_loss,
)
from baselines.densetransformer_3dino.src.native_peft import (
    AdaptFormerAdapter,
    ConvPassAdapter,
    NativeEVPPromptGenerator,
    SSFBlockParams,
    _LoRAQKV,
    _apply_ssf,
    _init_ssf,
)


SUPPORTED_METHODS = ("adaptformer", "convpass", "evp_fft", "lora", "ssf")


class ViTLPEFTDAVPTB2(UnifiedVisionTransformer):
    """One feature-space PEFT branch plus five raw DA-VPT B2 prompts."""

    def __init__(self, pretrained_path: str, method: str, num_classes: int = 5) -> None:
        if method not in SUPPORTED_METHODS:
            raise ValueError(f"method must be one of {SUPPORTED_METHODS}, got {method!r}")
        super().__init__(
            image_size=160,
            image_patch_size=16,
            frames=120,
            frame_patch_size=12,
            num_classes=num_classes,
            dim=1024,
            depth=24,
            heads=16,
            mlp_dim=4096,
            pool="cls",
            channels=1,
            dim_head=64,
            dropout=0.0,
            emb_dropout=0.0,
            pretrain_path=pretrained_path,
            freeze_vit=True,
            conv_dim=16,
            window=0,
            adapter_mode="identity",
            pre_adapter_mode="identity",
            post_adapter_mode="identity",
            dense_mix="weighted_sum",
            pos_embed_strategy="original",
            patch_embed_strategy="center_weighted",
            patch_rgb_reduce="sum",
            visual_prompt_strategy="none",
            prompt_mode="davpt",
            num_prompts=5,
            guided_prompts=5,
            use_prompt_ml=True,
            ml_beta=0.05,
            ml_lambda=0.05,
            ml_pool="mean",
            ml_layers="last1",
            task_grad_to_prompt=True,
            last_prompt_to_head=False,
            head_type="softmax",
        )
        self.peft_method = method
        self.method_name = f"vitl_{method}_davpt_b2"
        self._hybrid_ml_cache: list[tuple[torch.Tensor, torch.Tensor]] = []

        if method == "lora":
            for layer in self.transformer.layers:
                attention = layer[1]
                attention.to_qkv = _LoRAQKV(attention.to_qkv, self.dim, rank=4, alpha=4)
        elif method == "adaptformer":
            self.peft_adapters = nn.ModuleList(
                [AdaptFormerAdapter(self.dim, down_dim=64) for _ in range(self.transformer.depth)]
            )
        elif method == "convpass":
            grid_size = tuple(int(value) for value in self.patch_size)
            self.convpass_pre = nn.ModuleList(
                [ConvPassAdapter(self.dim, 16, grid_size) for _ in range(self.transformer.depth)]
            )
            self.convpass_post = nn.ModuleList(
                [ConvPassAdapter(self.dim, 16, grid_size) for _ in range(self.transformer.depth)]
            )
        elif method == "evp_fft":
            patch = (self.frame_patch_size, self.image_patch_size, self.image_patch_size)
            self.peft_generator = NativeEVPPromptGenerator(
                self.dim, self.transformer.depth, self.dim // 4, patch, freq_nums=0.25
            )
        elif method == "ssf":
            scale, shift = _init_ssf(self.dim)
            self.ssf_patch_scale, self.ssf_patch_shift = scale, shift
            scale, shift = _init_ssf(self.dim)
            self.ssf_final_scale, self.ssf_final_shift = scale, shift
            self.ssf_blocks = nn.ModuleList(
                [SSFBlockParams(self.dim, 4096) for _ in range(self.transformer.depth)]
            )

        # Freeze every pretrained and v3-control tensor, then enable only the
        # classifier, DA-VPT prompts, and this run's selected PEFT parameters.
        for parameter in self.parameters():
            parameter.requires_grad = False
        for module in (self.transformer.raw_prompts, self.mlp_head):
            for parameter in module.parameters():
                parameter.requires_grad = True
        if method == "lora":
            for layer in self.transformer.layers:
                qkv = layer[1].to_qkv
                for module in (qkv.a_q, qkv.b_q, qkv.a_v, qkv.b_v):
                    for parameter in module.parameters():
                        parameter.requires_grad = True
        elif method == "adaptformer":
            for parameter in self.peft_adapters.parameters():
                parameter.requires_grad = True
        elif method == "convpass":
            for module in (self.convpass_pre, self.convpass_post):
                for parameter in module.parameters():
                    parameter.requires_grad = True
        elif method == "evp_fft":
            for parameter in self.peft_generator.parameters():
                parameter.requires_grad = True
        elif method == "ssf":
            for module in (self.ssf_blocks,):
                for parameter in module.parameters():
                    parameter.requires_grad = True
            for parameter in (
                self.ssf_patch_scale, self.ssf_patch_shift,
                self.ssf_final_scale, self.ssf_final_shift,
            ):
                parameter.requires_grad = True

    def _ssf_attention(self, attention: nn.Module, x: torch.Tensor,
                       params: SSFBlockParams) -> torch.Tensor:
        normalized = _apply_ssf(
            attention.norm(x), params.scale_norm1, params.shift_norm1
        )
        qkv = _apply_ssf(
            attention.to_qkv(normalized), params.scale_qkv, params.shift_qkv
        )
        batch, tokens, _ = qkv.shape
        qkv = qkv.reshape(
            batch, tokens, 3, attention.heads, self.dim // attention.heads
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        weights = attention.attend((q @ k.transpose(-1, -2)) * attention.scale)
        weights = attention.dropout(weights)
        attended = (weights @ v).transpose(1, 2).reshape(batch, tokens, self.dim)
        projected = attention.to_out[0](attended)
        projected = _apply_ssf(projected, params.scale_attn_proj, params.shift_attn_proj)
        return attention.to_out[1](projected)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        patches = self.conv_proj(image).flatten(2).transpose(1, 2)
        batch = patches.shape[0]
        x = torch.cat([self.cls_token.expand(batch, -1, -1), patches], dim=1)
        x = self.dropout(x + self.pos_embedding[:, :x.shape[1]])

        evp_prompts = (
            self.peft_generator(image, patches) if self.peft_method == "evp_fft" else None
        )
        if self.peft_method == "ssf":
            scaled_patches = _apply_ssf(
                x[:, 1:], self.ssf_patch_scale, self.ssf_patch_shift
            )
            x = torch.cat([x[:, :1], scaled_patches], dim=1)

        transformer = self.transformer
        transformer._ml_cache = []
        self._hybrid_ml_cache = []
        for layer_idx, (_, attention, _, feed_forward) in enumerate(transformer.layers):
            if evp_prompts is not None:
                x = torch.cat([x[:, :1], x[:, 1:] + evp_prompts[layer_idx]], dim=1)

            raw_prompt = transformer.raw_prompts.layer(layer_idx, batch)
            combined = torch.cat([raw_prompt, x], dim=1)
            if self.peft_method == "ssf":
                params = self.ssf_blocks[layer_idx]
                prompted_attention = self._ssf_attention(attention, combined, params)
                proxy_q = attention.to_qkv(
                    _apply_ssf(
                        attention.norm(raw_prompt[0]),
                        params.scale_norm1,
                        params.shift_norm1,
                    )
                )[..., :self.dim]
            else:
                prompted_attention = attention(combined)
                proxy_q = attention.to_qkv(attention.norm(raw_prompt[0]))[..., :self.dim]

            attention_output = prompted_attention[:, self.transformer.num_prompts:]
            if transformer.use_prompt_ml and layer_idx in transformer._ml_active:
                self._hybrid_ml_cache.append((proxy_q, attention_output))

            residual = attention_output
            if self.peft_method == "convpass":
                residual = residual + self.convpass_pre[layer_idx](attention.norm(x))
            x = x + residual

            if self.peft_method == "ssf":
                x_norm = _apply_ssf(
                    feed_forward.norm(x), params.scale_norm2, params.shift_norm2
                )
                hidden = _apply_ssf(
                    feed_forward.net[0](x_norm), params.scale_mlp_fc1,
                    params.shift_mlp_fc1,
                )
                hidden = feed_forward.net[1](hidden)
                hidden = feed_forward.net[2](hidden)
                mlp = _apply_ssf(
                    feed_forward.net[3](hidden), params.scale_mlp_fc2,
                    params.shift_mlp_fc2,
                )
                mlp = feed_forward.net[4](mlp)
            else:
                x_norm = feed_forward.norm(x)
                mlp = feed_forward(x)
                if self.peft_method == "adaptformer":
                    mlp = mlp + self.peft_adapters[layer_idx](x)
                elif self.peft_method == "convpass":
                    mlp = mlp + self.convpass_post[layer_idx](x_norm)
            x = x + mlp

        x = transformer.norm(x)
        if self.peft_method == "ssf":
            x = _apply_ssf(x, self.ssf_final_scale, self.ssf_final_shift)
        self._last_cls = x[:, 0].detach()
        return self.mlp_head(x[:, 0])

    def ml_loss_components(self, labels: torch.Tensor) -> dict[str, torch.Tensor | int]:
        zero = labels.new_zeros((), dtype=torch.float32)
        result = {
            "patch_raw": zero, "cls_raw": zero,
            "patch_weighted": zero, "cls_weighted": zero,
            "total": zero, "guided_layers": len(self._hybrid_ml_cache),
        }
        if not self.use_prompt_ml or not self._hybrid_ml_cache:
            return result
        transformer = self.transformer
        patch_total, cls_total = zero, zero
        for proxy_q, token_features in self._hybrid_ml_cache:
            cls_features = token_features[:, 0]
            patch_features = token_features[:, 1:]
            if transformer.ml_pool == "mean":
                patch_samples, patch_labels = patch_features.mean(dim=1), labels
            else:
                batch, patches, dim = patch_features.shape
                patch_samples = patch_features.reshape(batch * patches, dim)
                patch_labels = labels.repeat_interleave(patches)
            patch_raw = zero
            cls_raw = zero
            if transformer.ml_beta > 0:
                patch_raw = semantic_proxy_anchor_loss(
                    proxy_q, patch_samples, patch_labels,
                    transformer.prompt_class_mask, transformer.ml_margin,
                    transformer.ml_alpha,
                )
            if transformer.ml_lambda > 0:
                cls_raw = semantic_proxy_anchor_loss(
                    proxy_q, cls_features, labels, transformer.prompt_class_mask,
                    transformer.ml_margin, transformer.ml_alpha,
                )
            patch_total = patch_total + patch_raw
            cls_total = cls_total + cls_raw
        count = len(self._hybrid_ml_cache)
        patch_raw, cls_raw = patch_total / count, cls_total / count
        patch_weighted = transformer.ml_beta * patch_raw
        cls_weighted = transformer.ml_lambda * cls_raw
        return {
            "patch_raw": patch_raw,
            "cls_raw": cls_raw,
            "patch_weighted": patch_weighted,
            "cls_weighted": cls_weighted,
            "total": patch_weighted + cls_weighted,
            "guided_layers": count,
        }

    def ml_loss(self, labels: torch.Tensor) -> torch.Tensor:
        return self.ml_loss_components(labels)["total"]


def build_model(cfg):
    method = str((cfg.model_kwargs or {}).get("hybrid_method", ""))
    return ViTLPEFTDAVPTB2(
        pretrained_path=cfg.pretrained_path,
        method=method,
        num_classes=cfg.num_classes,
    )

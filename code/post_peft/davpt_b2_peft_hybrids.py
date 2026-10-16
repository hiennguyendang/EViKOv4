"""Native 3DINO PEFT branches combined with the DA-VPT B2 prompt objective.

Feature-space PEFT branches (LoRA, AdaptFormer, EVP-FFT and SSF) compose with
the five raw B2 prompts. VPT and DVPT are intentionally excluded because they
add a second prompt-token mechanism to DA-VPT's own deep prompts.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from densetransformer_3dino.src.model import DenseTransformer3DINO
from densetransformer_3dino.src.native_peft import (
    AdaptFormerAdapter,
    NativeEVPPromptGenerator,
    SSFBlockParams,
    _LoRAQKV,
    _apply_ssf,
)


SUPPORTED_METHODS = ("lora", "adaptformer", "evp_fft", "ssf")


class DAVPTB2PEFTHybrid(DenseTransformer3DINO):
    """Attach one feature PEFT branch to native 3DINO + DA-VPT B2."""

    def __init__(self, pretrained_path: str, method: str, num_classes: int = 5):
        if method not in SUPPORTED_METHODS:
            raise ValueError(f"method must be one of {SUPPORTED_METHODS}, got {method!r}")
        super().__init__(
            pretrained_path=pretrained_path,
            num_classes=num_classes,
            window=24,
            dense_mix="weighted_sum",
            prompt_mode="davpt",
            num_prompts=5,
            guided_prompts=5,
            use_prompt_ml=True,
            ml_beta=0.05,
            ml_lambda=0.05,
            ml_pool="mean",
            ml_last_n=1,
            task_grad_to_prompt=True,
            last_prompt_to_head=False,
            prompt_head_mode="cls",
            adapter_mode="none",
        )
        self.peft_method = method
        self.method_name = f"3dino_{method}_davpt_b2"

        if method == "lora":
            for block in self.backbone.blocks:
                block.attn.qkv = _LoRAQKV(block.attn.qkv, self.dim, rank=4, alpha=4)
        elif method == "adaptformer":
            self.peft_adapters = nn.ModuleList(
                [AdaptFormerAdapter(self.dim, down_dim=64) for _ in range(self.depth)]
            )
        elif method == "evp_fft":
            patch = tuple(int(value) for value in self.backbone.patch_embed.proj.kernel_size)
            self.peft_generator = NativeEVPPromptGenerator(
                self.dim, self.depth, self.dim // 4, patch, freq_nums=0.25
            )
        elif method == "ssf":
            scale, shift = self._ssf_pair(self.dim)
            self.ssf_patch_scale, self.ssf_patch_shift = scale, shift
            scale, shift = self._ssf_pair(self.dim)
            self.ssf_final_scale, self.ssf_final_shift = scale, shift
            mlp_dim = int(self.backbone.blocks[0].mlp.fc1.out_features)
            self.ssf_blocks = nn.ModuleList(
                [SSFBlockParams(self.dim, mlp_dim) for _ in range(self.depth)]
            )

    @staticmethod
    def _ssf_pair(width: int) -> tuple[nn.Parameter, nn.Parameter]:
        scale = nn.Parameter(torch.ones(width))
        shift = nn.Parameter(torch.zeros(width))
        nn.init.normal_(scale, mean=1.0, std=0.02)
        nn.init.normal_(shift, mean=0.0, std=0.02)
        return scale, shift

    def adapter_parameters(self):
        parameters = list(super().adapter_parameters())
        if self.peft_method == "adaptformer":
            modules = (self.peft_adapters,)
        elif self.peft_method == "evp_fft":
            modules = (self.peft_generator,)
        elif self.peft_method == "ssf":
            modules = (self.ssf_blocks,)
            parameters.extend((self.ssf_patch_scale, self.ssf_patch_shift,
                               self.ssf_final_scale, self.ssf_final_shift))
        elif self.peft_method == "lora":
            modules = ()
            modules = tuple(block.attn.qkv for block in self.backbone.blocks)
        else:  # pragma: no cover - validated in __init__
            modules = ()
        for module in modules:
            parameters.extend(p for p in module.parameters() if p.requires_grad)
        return parameters

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        backbone = self.backbone
        patch_embeddings = backbone.patch_embed(image)
        batch = patch_embeddings.shape[0]
        evp_prompts = (
            self.peft_generator(image, patch_embeddings)
            if self.peft_method == "evp_fft" else None
        )
        cls = backbone.cls_token.expand(batch, -1, -1)
        x = torch.cat([cls, patch_embeddings], dim=1) + backbone.pos_embed
        if self.peft_method == "ssf":
            patch = _apply_ssf(x[:, 1:], self.ssf_patch_scale, self.ssf_patch_shift)
            x = torch.cat([x[:, :1], patch], dim=1)

        self._ml_cache = []
        for layer_idx, block in enumerate(backbone.blocks):
            if evp_prompts is not None:
                x = torch.cat([x[:, :1], x[:, 1:] + evp_prompts[layer_idx]], dim=1)
            if self.peft_method == "ssf":
                params = self.ssf_blocks[layer_idx]
                x_norm = _apply_ssf(
                    block.norm1(x), params.scale_norm1, params.shift_norm1
                )
                raw_prompt = self.raw_prompts.layer(layer_idx, batch)
                norm_prompt = _apply_ssf(
                    block.norm1(raw_prompt), params.scale_norm1, params.shift_norm1
                )
                combined = torch.cat([norm_prompt, x_norm], dim=1)
                qkv = _apply_ssf(
                    block.attn.qkv(combined), params.scale_qkv, params.shift_qkv
                )
                shaped = qkv.reshape(
                    batch, combined.shape[1], 3, block.attn.heads, block.attn.head_dim
                ).permute(2, 0, 3, 1, 4)
                q, k, v = shaped.unbind(0)
                prompted_attention = F.scaled_dot_product_attention(q, k, v)
                prompted_attention = prompted_attention.transpose(1, 2).reshape(
                    batch, combined.shape[1], self.dim
                )
                prompted_attention = _apply_ssf(
                    block.attn.proj(prompted_attention), params.scale_attn_proj,
                    params.shift_attn_proj,
                )
                proxy_q = qkv[0, :self.num_prompts, :self.dim]
            else:
                x_norm = block.norm1(x)
                raw_prompt = self.raw_prompts.layer(layer_idx, batch)
                norm_prompt = block.norm1(raw_prompt)
                combined = torch.cat([norm_prompt, x_norm], dim=1)
                prompted_attention = block.attn(combined)
                proxy_qkv = block.attn.qkv(norm_prompt[0])
                proxy_q = proxy_qkv[..., :self.dim]

            if self.use_prompt_ml and layer_idx in self._ml_active:
                self._ml_cache.append((proxy_q, prompted_attention[:, self.num_prompts:]))
            attention = prompted_attention[:, self.num_prompts:]
            if block.ls1 is not None:
                attention = block.ls1(attention)
            x = x + attention

            if self.peft_method == "ssf":
                x_norm2 = _apply_ssf(
                    block.norm2(x), params.scale_norm2, params.shift_norm2
                )
                hidden = _apply_ssf(
                    block.mlp.fc1(x_norm2), params.scale_mlp_fc1,
                    params.shift_mlp_fc1,
                )
                hidden = block.mlp.act(hidden)
                mlp = _apply_ssf(
                    block.mlp.fc2(hidden), params.scale_mlp_fc2,
                    params.shift_mlp_fc2,
                )
            else:
                x_norm2 = block.norm2(x)
                mlp = block.mlp(x_norm2)
                if self.peft_method == "adaptformer":
                    mlp = mlp + self.peft_adapters[layer_idx](x)
            if block.ls2 is not None:
                mlp = block.ls2(mlp)
            x = x + mlp

        if self.peft_method == "ssf":
            x = _apply_ssf(
                backbone.norm(x), self.ssf_final_scale, self.ssf_final_shift
            )
        else:
            x = backbone.norm(x)
        self._last_cls = x[:, 0].detach()
        return self.head(x[:, 0])


def build_model(cfg):
    kwargs = cfg.model_kwargs or {}
    return DAVPTB2PEFTHybrid(
        pretrained_path=cfg.pretrained_path,
        method=str(kwargs.get("peft_method", "")),
        num_classes=cfg.num_classes,
    )

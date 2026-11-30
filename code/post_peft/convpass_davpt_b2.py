"""Native 3DINO Convpass + DA-VPT B2 project hybrid."""

from __future__ import annotations

import torch
from torch import nn

from densetransformer_3dino.src.model import DenseTransformer3DINO
from densetransformer_3dino.src.native_peft import ConvpassAdapter


class ConvpassDAVPTB2(DenseTransformer3DINO):
    """Convpass pre/post residuals with the fixed five-prompt DA-VPT B2 loss."""

    method_name = "3dino_convpass_davpt_b2"

    def __init__(self, pretrained_path: str, num_classes: int = 5, conv_dim: int = 16):
        super().__init__(
            pretrained_path=pretrained_path,
            num_classes=num_classes,
            conv_dim=conv_dim,
            window=24,
            dense_mix="weighted_sum",  # recorded B2 profile; DenseBus is disabled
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
        grid = round(self.backbone.num_patches ** (1 / 3))
        if grid ** 3 != self.backbone.num_patches:
            raise ValueError("native Convpass requires a cubic patch grid")
        grid_size = (grid, grid, grid)
        self.convpass_pre = nn.ModuleList(
            [ConvpassAdapter(self.dim, conv_dim, grid_size) for _ in range(self.depth)]
        )
        self.convpass_post = nn.ModuleList(
            [ConvpassAdapter(self.dim, conv_dim, grid_size) for _ in range(self.depth)]
        )

    def adapter_parameters(self):
        params = super().adapter_parameters()
        params.extend(
            parameter
            for module in (self.convpass_pre, self.convpass_post)
            for parameter in module.parameters()
            if parameter.requires_grad
        )
        return params

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        backbone = self.backbone
        x = backbone.patch_embed(image)
        batch = x.shape[0]
        x = torch.cat([backbone.cls_token.expand(batch, -1, -1), x], dim=1)
        x = x + backbone.pos_embed
        self._ml_cache = []
        final_prompt_output = None

        for layer_idx, block in enumerate(backbone.blocks):
            x_norm = block.norm1(x)
            raw_prompt = self.raw_prompts.layer(layer_idx, batch)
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
                if layer_idx == self.depth - 1:
                    final_prompt_output = block.ls1(final_prompt_output)
            x = x + attention + self.convpass_pre[layer_idx](x_norm)

            x_norm2 = block.norm2(x)
            mlp = block.mlp(x_norm2)
            if block.ls2 is not None:
                mlp = block.ls2(mlp)
            x = x + mlp + self.convpass_post[layer_idx](x_norm2)

        x = backbone.norm(x)
        self._last_cls = x[:, 0].detach()
        return self.head(x[:, 0])


def build_model(cfg):
    return ConvpassDAVPTB2(
        pretrained_path=cfg.pretrained_path,
        num_classes=cfg.num_classes,
        conv_dim=int((cfg.model_kwargs or {}).get("conv_dim", 16)),
    )

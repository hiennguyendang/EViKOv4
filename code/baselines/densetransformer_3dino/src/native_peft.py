"""SSF and ConvPass on the native 3DINO ViT-L/24 backbone.

The older ``baselines/ssf`` and ``baselines/convpass`` models implement an
inflated ViT-B and materialize attention matrices.  This module keeps their
adapter ideas but executes the native 3DINO blocks and SDPA attention so the
requested R1 runs are actually 3DINO runs.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from eviko_conv.backbone import build_3dino_backbone, inspect_3dino_ckpt


def _init_ssf(dim: int) -> tuple[nn.Parameter, nn.Parameter]:
    scale = nn.Parameter(torch.ones(dim))
    shift = nn.Parameter(torch.zeros(dim))
    nn.init.normal_(scale, mean=1.0, std=0.02)
    nn.init.normal_(shift, mean=0.0, std=0.02)
    return scale, shift


def _apply_ssf(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    return x * scale + shift


class SSFBlockParams(nn.Module):
    """SSF scale/shift parameters for one native 3DINO transformer block."""

    def __init__(self, dim: int, mlp_dim: int) -> None:
        super().__init__()
        for name, width in (
            ("norm1", dim),
            ("qkv", dim * 3),
            ("attn_proj", dim),
            ("norm2", dim),
            ("mlp_fc1", mlp_dim),
            ("mlp_fc2", dim),
        ):
            scale, shift = _init_ssf(width)
            setattr(self, f"scale_{name}", scale)
            setattr(self, f"shift_{name}", shift)


class Native3DINOBase(nn.Module):
    """Shared frozen-backbone setup and native tokenization."""

    method_name = "native_3dino_peft"

    def __init__(self, pretrained_path: str, num_classes: int = 5) -> None:
        super().__init__()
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
        self.mlp_dim = int(meta["mlp_dim"])
        self.num_classes = int(num_classes)
        self.head = nn.Linear(self.dim, num_classes)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def _tokens(self, image: torch.Tensor) -> torch.Tensor:
        patches = self.backbone.patch_embed(image)
        batch = patches.shape[0]
        tokens = torch.cat(
            [self.backbone.cls_token.expand(batch, -1, -1), patches], dim=1
        )
        return tokens + self.backbone.pos_embed

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self.backbone.eval()
            self.head.train()
        return self

    def _native_attention(self, block: nn.Module, x_norm: torch.Tensor) -> torch.Tensor:
        attention = block.attn
        batch, tokens, dim = x_norm.shape
        qkv = attention.qkv(x_norm)
        qkv = qkv.reshape(batch, tokens, 3, attention.heads, attention.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        output = F.scaled_dot_product_attention(q, k, v)
        output = output.transpose(1, 2).reshape(batch, tokens, dim)
        return attention.proj(output)

    def _finish(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone.norm(tokens)[:, 0])


class Native3DINOSSF(Native3DINOBase):
    """SSF PEFT with scale/shift around native attention and MLP operations."""

    method_name = "3dino_ssf"

    def __init__(self, pretrained_path: str, num_classes: int = 5) -> None:
        super().__init__(pretrained_path, num_classes)
        scale, shift = _init_ssf(self.dim)
        self.patch_scale, self.patch_shift = scale, shift
        scale, shift = _init_ssf(self.dim)
        self.final_scale, self.final_shift = scale, shift
        self.blocks_ssf = nn.ModuleList(
            [SSFBlockParams(self.dim, self.mlp_dim) for _ in range(self.depth)]
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self._tokens(image)
        patch_tokens = _apply_ssf(x[:, 1:], self.patch_scale, self.patch_shift)
        x = torch.cat([x[:, :1], patch_tokens], dim=1)
        for block, params in zip(self.backbone.blocks, self.blocks_ssf):
            x_norm = _apply_ssf(
                block.norm1(x), params.scale_norm1, params.shift_norm1
            )
            qkv = block.attn.qkv(x_norm)
            qkv = _apply_ssf(qkv, params.scale_qkv, params.shift_qkv)
            batch, tokens, _ = qkv.shape
            qkv = qkv.reshape(batch, tokens, 3, block.attn.heads, block.attn.head_dim)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            attention = F.scaled_dot_product_attention(q, k, v)
            attention = attention.transpose(1, 2).reshape(batch, tokens, self.dim)
            attention = _apply_ssf(
                block.attn.proj(attention), params.scale_attn_proj, params.shift_attn_proj
            )
            if block.ls1 is not None:
                attention = block.ls1(attention)
            x = x + attention

            x_norm2 = _apply_ssf(
                block.norm2(x), params.scale_norm2, params.shift_norm2
            )
            hidden = _apply_ssf(
                block.mlp.fc1(x_norm2), params.scale_mlp_fc1, params.shift_mlp_fc1
            )
            hidden = block.mlp.act(hidden)
            mlp = _apply_ssf(
                block.mlp.fc2(hidden), params.scale_mlp_fc2, params.shift_mlp_fc2
            )
            if block.ls2 is not None:
                mlp = block.ls2(mlp)
            x = x + mlp

        x = _apply_ssf(self.backbone.norm(x), self.final_scale, self.final_shift)
        return self.head(x[:, 0])


class ConvPassAdapter(nn.Module):
    """3D convolutional bypass with a separate CLS and patch spatial path."""

    def __init__(self, dim: int, conv_dim: int, grid_size: tuple[int, int, int]) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.conv_dim = conv_dim
        self.adapter_down = nn.Linear(dim, conv_dim)
        self.adapter_conv = nn.Conv3d(conv_dim, conv_dim, kernel_size=3, padding=1)
        self.adapter_up = nn.Linear(conv_dim, dim)
        nn.init.xavier_uniform_(self.adapter_down.weight)
        nn.init.zeros_(self.adapter_down.bias)
        nn.init.xavier_uniform_(self.adapter_conv.weight)
        nn.init.zeros_(self.adapter_conv.bias)
        # Match the existing ConvPass implementation: the up projection starts
        # at zero while the bottleneck/conv weights use Xavier initialization.
        nn.init.zeros_(self.adapter_up.weight)
        nn.init.zeros_(self.adapter_up.bias)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = x.shape
        expected = math.prod(self.grid_size)
        if tokens != expected + 1:
            raise ValueError(
                f"ConvPass expected {expected + 1} tokens for grid {self.grid_size}, "
                f"got {tokens}"
            )
        down = self.act(self.adapter_down(x))
        gd, gh, gw = self.grid_size
        patch = down[:, 1:].reshape(batch, gd, gh, gw, self.conv_dim)
        patch = patch.permute(0, 4, 1, 2, 3)
        patch = self.adapter_conv(patch)
        patch = patch.permute(0, 2, 3, 4, 1).reshape(batch, expected, self.conv_dim)
        cls = down[:, :1].reshape(batch, 1, 1, 1, self.conv_dim).permute(0, 4, 1, 2, 3)
        cls = self.adapter_conv(cls)
        cls = cls.permute(0, 2, 3, 4, 1).reshape(batch, 1, self.conv_dim)
        return self.adapter_up(self.dropout(self.act(torch.cat([cls, patch], dim=1))))


class Native3DINOConvPass(Native3DINOBase):
    """ConvPass pre/post bypasses around native 3DINO attention and MLP."""

    method_name = "3dino_convpass"

    def __init__(self, pretrained_path: str, num_classes: int = 5, conv_dim: int = 16) -> None:
        super().__init__(pretrained_path, num_classes)
        grid = round(self.backbone.num_patches ** (1 / 3))
        if grid ** 3 != self.backbone.num_patches:
            raise ValueError("native ConvPass requires a cubic patch grid")
        grid_size = (grid, grid, grid)
        self.pre_adapters = nn.ModuleList(
            [ConvPassAdapter(self.dim, conv_dim, grid_size) for _ in range(self.depth)]
        )
        self.post_adapters = nn.ModuleList(
            [ConvPassAdapter(self.dim, conv_dim, grid_size) for _ in range(self.depth)]
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self._tokens(image)
        for block, pre_adapter, post_adapter in zip(
            self.backbone.blocks, self.pre_adapters, self.post_adapters
        ):
            x_norm = block.norm1(x)
            attention = self._native_attention(block, x_norm)
            if block.ls1 is not None:
                attention = block.ls1(attention)
            x = x + attention + pre_adapter(x_norm)

            x_norm2 = block.norm2(x)
            mlp = block.mlp(x_norm2)
            if block.ls2 is not None:
                mlp = block.ls2(mlp)
            x = x + mlp + post_adapter(x_norm2)
        return self._finish(x)


def build_ssf_model(cfg):
    return Native3DINOSSF(cfg.pretrained_path, num_classes=cfg.num_classes)


def build_convpass_model(cfg):
    return Native3DINOConvPass(
        cfg.pretrained_path,
        num_classes=cfg.num_classes,
        conv_dim=cfg.model_kwargs.get("conv_dim", 16),
    )

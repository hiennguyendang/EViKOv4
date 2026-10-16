"""Standard PEFT methods on the native 3DINO ViT-L/24 backbone.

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


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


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
        self.pretrain_load_audit = dict(
            getattr(self.backbone, "pretrain_load_audit", {})
        )
        audit = self.pretrain_load_audit
        if not audit or audit.get("backbone_random_fallback", True):
            raise RuntimeError("native 3DINO PEFT requires an audited pretrained backbone")
        if audit.get("missing_keys") or audit.get("unexpected_keys"):
            raise RuntimeError(
                "native 3DINO checkpoint did not load cleanly: "
                f"missing={audit.get('missing_keys', [])[:8]} "
                f"unexpected={audit.get('unexpected_keys', [])[:8]}"
            )
        if int(audit.get("loaded_target_key_count", 0)) <= 0:
            raise RuntimeError("native 3DINO loader did not report loaded backbone keys")
        self.dim = int(meta["dim"])
        self.depth = int(meta["depth"])
        self.mlp_dim = int(meta["mlp_dim"])
        self.num_classes = int(num_classes)
        self.head = nn.Linear(self.dim, num_classes)
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        # Checkpoints can reconstruct the frozen backbone from pretrained_path;
        # persist only trainable PEFT parameters, which also keeps resume files small.
        self.checkpoint_trainable_only = True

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
        self.act = QuickGELU()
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
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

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


class Native3DINODeepVPT(Native3DINOBase):
    """Deep VPT with the repository's prompt bottleneck and replacement rule."""

    method_name = "3dino_vpt_deep"

    def __init__(
        self,
        pretrained_path: str,
        num_classes: int = 5,
        num_prompts: int = 8,
        prompt_dim: int = 64,
        prompt_dropout: float = 0.0,
    ) -> None:
        super().__init__(pretrained_path, num_classes)
        self.num_prompts = int(num_prompts)
        self.prompt_dim = int(prompt_dim)
        self.prompt_proj = nn.Linear(self.prompt_dim, self.dim)
        nn.init.xavier_uniform_(self.prompt_proj.weight)
        nn.init.zeros_(self.prompt_proj.bias)
        self.prompt_dropout = nn.Dropout(float(prompt_dropout))
        self.deep_prompt_embeddings = nn.Parameter(
            torch.zeros(self.depth, self.num_prompts, self.prompt_dim)
        )
        nn.init.xavier_uniform_(self.deep_prompt_embeddings)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self._tokens(image)
        batch = x.shape[0]
        for index, block in enumerate(self.backbone.blocks):
            prompts = self.prompt_proj(
                self.deep_prompt_embeddings[index].expand(batch, -1, -1)
            )
            prompts = self.prompt_dropout(prompts)
            # The first layer starts with CLS+patches. Later layers discard the
            # previous prompt tokens while retaining all image patches.
            patch_tokens = x[:, 1:] if index == 0 else x[:, 1 + self.num_prompts :]
            x = torch.cat([x[:, :1], prompts, patch_tokens], dim=1)
            attention = self._native_attention(block, block.norm1(x))
            if block.ls1 is not None:
                attention = block.ls1(attention)
            x = x + attention
            mlp = block.mlp(block.norm2(x))
            if block.ls2 is not None:
                mlp = block.ls2(mlp)
            x = x + mlp
        return self._finish(x)


class _LoRAQKV(nn.Module):
    """Frozen native QKV projection with low-rank Q and V residuals."""

    def __init__(self, qkv: nn.Module, dim: int, rank: int, alpha: int) -> None:
        super().__init__()
        if rank <= 0 or alpha <= 0:
            raise ValueError("LoRA rank and alpha must be positive")
        self.qkv = qkv
        self.dim = int(dim)
        self.scale = float(alpha // rank)
        self.a_q = nn.Linear(dim, rank, bias=False)
        self.b_q = nn.Linear(rank, dim, bias=False)
        self.a_v = nn.Linear(dim, rank, bias=False)
        self.b_v = nn.Linear(rank, dim, bias=False)
        nn.init.kaiming_uniform_(self.a_q.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.a_v.weight, a=math.sqrt(5))
        nn.init.zeros_(self.b_q.weight)
        nn.init.zeros_(self.b_v.weight)
        for parameter in self.qkv.parameters():
            parameter.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(x)
        delta_q = self.b_q(self.a_q(x)) * self.scale
        delta_v = self.b_v(self.a_v(x)) * self.scale
        q = qkv[..., : self.dim] + delta_q
        k = qkv[..., self.dim : 2 * self.dim]
        v = qkv[..., 2 * self.dim :] + delta_v
        return torch.cat([q, k, v], dim=-1)


class Native3DINOLoRA(Native3DINOBase):
    """LoRA on Q/V projections of every native 3DINO attention block."""

    method_name = "3dino_lora"

    def __init__(self, pretrained_path: str, num_classes: int = 5,
                 rank: int = 4, alpha: int = 4) -> None:
        super().__init__(pretrained_path, num_classes)
        for block in self.backbone.blocks:
            block.attn.qkv = _LoRAQKV(block.attn.qkv, self.dim, rank, alpha)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self._tokens(image)
        for block in self.backbone.blocks:
            attention = self._native_attention(block, block.norm1(x))
            if block.ls1 is not None:
                attention = block.ls1(attention)
            x = x + attention
            mlp = block.mlp(block.norm2(x))
            if block.ls2 is not None:
                mlp = block.ls2(mlp)
            x = x + mlp
        return self._finish(x)


class AdaptFormerAdapter(nn.Module):
    """AdaptFormer branch: pre-normalized bottleneck, ReLU, zero-up init."""

    def __init__(self, dim: int, down_dim: int = 64) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, down_dim)
        self.act = nn.ReLU()
        self.up = nn.Linear(down_dim, dim)
        self.dropout = 0.0
        self.scale = 1.0
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.act(self.down(self.norm(x)))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.up(hidden) * self.scale


class Native3DINOAdaptFormer(Native3DINOBase):
    method_name = "3dino_adaptformer"

    def __init__(self, pretrained_path: str, num_classes: int = 5,
                 down_dim: int = 64) -> None:
        super().__init__(pretrained_path, num_classes)
        self.adapters = nn.ModuleList(
            [AdaptFormerAdapter(self.dim, down_dim) for _ in range(self.depth)]
        )
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self._tokens(image)
        for block, adapter in zip(self.backbone.blocks, self.adapters):
            attention = self._native_attention(block, block.norm1(x))
            if block.ls1 is not None:
                attention = block.ls1(attention)
            x = x + attention
            adapter_output = adapter(x)
            mlp = block.mlp(block.norm2(x))
            if block.ls2 is not None:
                mlp = block.ls2(mlp)
            x = x + mlp + adapter_output
        return self._finish(x)


class _DVPTShareMLP(nn.Module):
    """Port of the current DVPT shared prompt-to-token MLP."""

    def __init__(self, dim: int, num_prompts: int, latent_dim: int = 20) -> None:
        super().__init__()
        self.num_prompts = int(num_prompts)
        self.scale = dim ** -0.5
        self.down = nn.Linear(dim, latent_dim)
        self.up = nn.Linear(latent_dim, dim)
        self.prompt_gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        quick_gelu = x * torch.sigmoid(1.702 * x)
        low = self.down(quick_gelu)
        prompts = low[:, : self.num_prompts]
        cls = low[:, self.num_prompts : self.num_prompts + 1]
        tokens = low[:, self.num_prompts + 1 :]
        weights = torch.softmax((prompts @ tokens.transpose(-2, -1)) * self.scale, dim=-1)
        prompt_out = weights @ tokens
        low_out = torch.cat([prompt_out, cls, tokens], dim=1)
        return self.up(low_out) * self.prompt_gate


class Native3DINODVPT(Native3DINOBase):
    """DVPT with 50 prepended prompts and per-block shared-MLP context updates."""

    method_name = "3dino_dvpt"

    def __init__(self, pretrained_path: str, num_classes: int = 5,
                 num_prompts: int = 50, latent_dim: int = 20) -> None:
        super().__init__(pretrained_path, num_classes)
        self.num_prompts = int(num_prompts)
        scale = self.dim ** -0.5
        self.prompt_positional_embedding = nn.Parameter(
            scale * torch.randn(1, self.num_prompts, self.dim)
        )
        self.prompt_embeddings = nn.Parameter(
            torch.randn(1, self.num_prompts, self.dim)
        )
        self.prompt_updates = nn.ModuleList(
            [_DVPTShareMLP(self.dim, self.num_prompts, latent_dim) for _ in range(self.depth)]
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        image_tokens = self._tokens(image)
        batch = image_tokens.shape[0]
        prompts = self.prompt_embeddings.expand(batch, -1, -1)
        prompts = prompts + self.prompt_positional_embedding
        x = torch.cat([prompts, image_tokens], dim=1)
        for block, prompt_update in zip(self.backbone.blocks, self.prompt_updates):
            attention = self._native_attention(block, block.norm1(x))
            if block.ls1 is not None:
                attention = block.ls1(attention)
            x = x + attention
            update = prompt_update(x)
            mlp = block.mlp(block.norm2(x))
            if block.ls2 is not None:
                mlp = block.ls2(mlp)
            x = x + mlp + update
        pooled = self.backbone.norm(x[:, : self.num_prompts + 1]).mean(dim=1)
        return self.head(pooled)


class NativeEVPPromptGenerator(nn.Module):
    """EVP's high-pass FFT and per-layer token prompt generator for 3DINO."""

    def __init__(self, dim: int, depth: int, rank: int, patch: tuple[int, int, int],
                 freq_nums: float = 0.25) -> None:
        super().__init__()
        self.dim = int(dim)
        self.depth = int(depth)
        self.rank = int(rank)
        self.freq_nums = float(freq_nums)
        self.embedding_generator = nn.Linear(self.dim, self.rank)
        self.prompt_patch_embed = nn.Conv3d(
            1, self.rank, kernel_size=patch, stride=patch
        )
        self.layer_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(self.rank, self.rank), nn.GELU())
            for _ in range(self.depth)
        ])
        self.shared_mlp = nn.Linear(self.rank, self.dim)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _high_pass_fft(self, image: torch.Tensor) -> torch.Tensor:
        _, _, _, height, width = image.shape
        line = int((height * width * self.freq_nums) ** 0.5 // 2)
        mask = torch.zeros_like(image)
        if line > 0:
            mask[..., height // 2 - line : height // 2 + line,
                 width // 2 - line : width // 2 + line] = 1
        transformed = torch.fft.fftshift(torch.fft.fft2(image, norm="forward"), dim=(-2, -1))
        transformed = transformed * (1 - mask)
        inverse = torch.fft.ifft2(
            torch.fft.ifftshift(transformed, dim=(-2, -1)), norm="forward"
        ).real
        return inverse.abs()

    def forward(self, image: torch.Tensor, patch_embeddings: torch.Tensor) -> list[torch.Tensor]:
        embedding_features = self.embedding_generator(patch_embeddings)
        handcrafted = self.prompt_patch_embed(self._high_pass_fft(image))
        handcrafted = handcrafted.flatten(2).transpose(1, 2)
        if handcrafted.shape[1] != embedding_features.shape[1]:
            raise RuntimeError(
                f"EVP FFT patch count mismatch: {handcrafted.shape[1]} vs "
                f"{embedding_features.shape[1]}"
            )
        combined = handcrafted + embedding_features
        return [
            self.shared_mlp(layer_mlp(combined))
            for layer_mlp in self.layer_mlps
        ]


class Native3DINOEVPFFT(Native3DINOBase):
    method_name = "3dino_evp_fft"

    def __init__(self, pretrained_path: str, num_classes: int = 5,
                 scale_factor: int = 4, freq_nums: float = 0.25) -> None:
        super().__init__(pretrained_path, num_classes)
        if scale_factor < 1 or scale_factor > self.dim:
            raise ValueError("EVP scale_factor must be in [1, dim]")
        patch = tuple(int(value) for value in self.backbone.patch_embed.proj.kernel_size)
        self.prompt_generator = NativeEVPPromptGenerator(
            self.dim, self.depth, self.dim // int(scale_factor), patch, freq_nums
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        patch_embeddings = self.backbone.patch_embed(image)
        prompts = self.prompt_generator(image, patch_embeddings)
        batch = patch_embeddings.shape[0]
        cls = self.backbone.cls_token.expand(batch, -1, -1)
        x = torch.cat([cls, patch_embeddings], dim=1) + self.backbone.pos_embed
        for block, prompt in zip(self.backbone.blocks, prompts):
            x = torch.cat([x[:, :1], x[:, 1:] + prompt], dim=1)
            attention = self._native_attention(block, block.norm1(x))
            if block.ls1 is not None:
                attention = block.ls1(attention)
            x = x + attention
            mlp = block.mlp(block.norm2(x))
            if block.ls2 is not None:
                mlp = block.ls2(mlp)
            x = x + mlp
        return self._finish(x)


def _kwargs(cfg):
    return cfg.model_kwargs or {}


def build_vpt_model(cfg):
    kwargs = _kwargs(cfg)
    return Native3DINODeepVPT(
        cfg.pretrained_path,
        num_classes=cfg.num_classes,
        num_prompts=int(kwargs.get("num_prompts", 8)),
        prompt_dim=int(kwargs.get("prompt_dim", 64)),
        prompt_dropout=float(kwargs.get("prompt_dropout", 0.0)),
    )


def build_lora_model(cfg):
    kwargs = _kwargs(cfg)
    return Native3DINOLoRA(
        cfg.pretrained_path,
        num_classes=cfg.num_classes,
        rank=int(kwargs.get("lora_r", 4)),
        alpha=int(kwargs.get("lora_alpha", 4)),
    )


def build_adaptformer_model(cfg):
    kwargs = _kwargs(cfg)
    return Native3DINOAdaptFormer(
        cfg.pretrained_path,
        num_classes=cfg.num_classes,
        down_dim=int(kwargs.get("adapter_down_dim", 64)),
    )


def build_dvpt_model(cfg):
    kwargs = _kwargs(cfg)
    return Native3DINODVPT(
        cfg.pretrained_path,
        num_classes=cfg.num_classes,
        num_prompts=int(kwargs.get("num_prompts", 50)),
        latent_dim=int(kwargs.get("latent_dim", 20)),
    )


def build_evp_fft_model(cfg):
    kwargs = _kwargs(cfg)
    return Native3DINOEVPFFT(
        cfg.pretrained_path,
        num_classes=cfg.num_classes,
        scale_factor=int(kwargs.get("scale_factor", 4)),
        freq_nums=float(kwargs.get("freq_nums", 0.25)),
    )

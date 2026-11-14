"""DenseTransformer (biến thể DenseNet+Transformer của nhóm) — trích nguyên văn từ code/densetransformer.ipynb.

Kiến trúc: ViT-B 3D (vit_base_patch16_224_in21k inflate 2D->3D) + "Unified Dense Adapter"
(PEFT). Mỗi block Transformer có 1 pre-adapter (trước Attention) và 1 post-adapter (trước FFN);
adapter down-project -> Conv3D / Channel-Attn / Spatial-Attn (CBAM) -> up-project, có dense
connections theo cửa sổ `window`. Backbone ViT được FREEZE (`freeze_vit=True`), chỉ train adapter
+ mlp_head + pos_embed_temporal/adapters (giống notebook).

Cấu hình mặc định KHỚP notebook: `config = run_ablation_study(ablation_id=11)` ->
adapter_mode='conv_only', pre_adapter_mode='conv_channel', post_adapter_mode='conv_spatial';
create_model dùng pos_embed_strategy='original', patch_embed_strategy='center_weighted',
visual_prompt_strategy='none', conv_dim=16, window=12, dropout_adapter=0.3.

`build_model(cfg)`:
  - num_classes = cfg.num_classes
  - pretrain_path  = cfg.pretrained_path (ViT-B in21k, inflate 2D->3D center-weighted)
  - mọi hyperparam khác đọc từ cfg.model_kwargs (default = giá trị thật notebook).
"""

import math
from collections.abc import Mapping

import torch
from torch import nn
import torch.nn.functional as F

from einops import rearrange, repeat


# ============== Configuration Switches ==============

class AdapterConfig:
    """
    Configuration switches for ablation study on 2D→3D adaptation strategies
    """
    # Positional Embedding Strategies
    POS_EMBED_ORIGINAL = 'original'           # Original trilinear interpolation
    POS_EMBED_DECOMPOSED = 'decomposed'       # Spatial + Temporal decomposition
    POS_EMBED_DECOMPOSED_ADAPTED = 'decomposed_adapted'  # Decomposed + Adapter

    # Patch Embedding Strategies
    PATCH_EMBED_REPLICATE = 'replicate'       # Original: mean + replicate
    PATCH_EMBED_CENTER = 'center_weighted'    # Center-weighted Gaussian inflation
    PATCH_EMBED_ADAPTED = 'adapted'           # With learnable adapter

    # Visual Prompting
    VISUAL_PROMPT_NONE = 'none'
    VISUAL_PROMPT_DEPTH = 'depth'             # Depth-aware prompts
    VISUAL_PROMPT_FULL = 'full'               # Full 3D prompts

    @staticmethod
    def get_default_config():
        return {
            'pos_embed_strategy': AdapterConfig.POS_EMBED_DECOMPOSED,
            'patch_embed_strategy': AdapterConfig.PATCH_EMBED_CENTER,
            'visual_prompt_strategy': AdapterConfig.VISUAL_PROMPT_NONE,
            'use_pos_adapter': True,
            'use_patch_adapter': True,
            'num_visual_prompts': 10,
            'pos_adapter_reduction': 8,
            'patch_adapter_reduction': 4,
        }


# ============== Helper Functions ==============

def pair(t):
    return t if isinstance(t, tuple) else (t, t)


# ============== Basic Modules ==============

class QuickGELU(nn.Module):
    """Fast approximation of GELU activation"""
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(self.norm(x))


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        # Avoid materializing [B, heads, tokens, tokens] for ViT-L/16 3D.
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout.p if self.training else 0.0,
        )
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


# ============== NEW: 2D→3D Adaptation Modules ==============

class DepthPositionAdapter(nn.Module):
    """
    Lightweight adapter to inject depth-aware positional information.
    Addresses the issue of frozen interpolated positional embeddings lacking depth awareness.
    """
    def __init__(self, dim, num_depth_patches, reduction_ratio=8):
        super().__init__()
        self.num_depth = num_depth_patches
        self.dim = dim

        # Learnable depth-specific embeddings (parameter efficient)
        self.depth_embed = nn.Parameter(torch.zeros(1, num_depth_patches, dim))
        nn.init.trunc_normal_(self.depth_embed, std=0.02)

        # Low-rank adapter for position refinement
        hidden_dim = max(dim // reduction_ratio, 1)
        self.pos_adapter = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
        self.scale = nn.Parameter(torch.ones(1) * 0.1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, pos_embed, patch_size):
        """
        Args:
            pos_embed: (1, N+1, dim) - interpolated positional embedding (with CLS)
            patch_size: (D, H, W)
        Returns:
            adapted_pos: (1, N+1, dim) - depth-adapted positional embedding
        """
        D, H, W = patch_size
        cls_pos, patch_pos = pos_embed[:, :1], pos_embed[:, 1:]

        # Reshape to 3D grid
        patch_pos = patch_pos.reshape(1, D, H, W, -1)

        # Add depth-specific embedding (broadcast over H, W)
        depth_embed = self.depth_embed.view(1, D, 1, 1, self.dim)
        patch_pos = patch_pos + depth_embed

        # Refine with low-rank adapter
        patch_pos = patch_pos + self.scale * self.pos_adapter(patch_pos)

        patch_pos = patch_pos.reshape(1, D * H * W, -1)
        return torch.cat([cls_pos, patch_pos], dim=1)


class PatchEmbedAdapter(nn.Module):
    """
    Adapter for 2D→3D patch embedding with learnable depth kernel.
    Replaces naive replication with learnable depth-wise processing.
    """
    def __init__(self, dim, depth_kernel_size=3, reduction_ratio=4):
        super().__init__()
        self.dim = dim
        hidden_dim = max(dim // reduction_ratio, 1)

        # Learnable 1D depth convolution (depthwise for parameter efficiency)
        self.depth_conv = nn.Conv1d(
            dim, dim,
            kernel_size=depth_kernel_size,
            padding=depth_kernel_size // 2,
            groups=dim  # Depthwise → parameter efficient
        )

        # Channel mixing with bottleneck
        self.channel_adapter = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
        self.scale = nn.Parameter(torch.zeros(1))

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.depth_conv.weight)
        if self.depth_conv.bias is not None:
            nn.init.zeros_(self.depth_conv.bias)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, patch_size):
        """
        Args:
            x: (B, N, dim) - patch embeddings after conv_proj (without CLS)
            patch_size: (D, H, W)
        Returns:
            adapted_x: (B, N, dim) - depth-adapted patch embeddings
        """
        B, N, C = x.shape
        D, H, W = patch_size

        # Reshape to 3D: (B, D, H*W, C)
        x_3d = x.reshape(B, D, H * W, C)

        # Apply depth-wise convolution along depth dimension
        # Reshape: (B, H*W, C, D) -> (B*H*W, C, D) for Conv1d
        x_depth = x_3d.permute(0, 2, 3, 1).reshape(B * H * W, C, D)
        x_depth = self.depth_conv(x_depth)
        # Reshape back: (B, H*W, C, D) -> (B, D, H*W, C) -> (B, N, C)
        x_depth = x_depth.reshape(B, H * W, C, D).permute(0, 3, 1, 2)
        x_depth = x_depth.reshape(B, N, C)

        # Channel adaptation
        adapted = self.channel_adapter(x_depth)

        return x + self.scale * adapted


class Visual3DPrompt(nn.Module):
    """
    Learnable visual prompts injected at input level.
    Inspired by VPT (Visual Prompt Tuning) adapted for 3D medical imaging.
    """
    def __init__(self, dim, num_prompts=10, patch_size=(8, 14, 14), prompt_mode='depth'):
        """
        Args:
            dim: Embedding dimension
            num_prompts: Number of prompt tokens
            patch_size: (D, H, W) patch dimensions
            prompt_mode: 'depth' for depth-aware, 'full' for standard prompts
        """
        super().__init__()
        self.num_prompts = num_prompts
        self.dim = dim
        self.prompt_mode = prompt_mode
        D, H, W = patch_size

        if prompt_mode == 'depth':
            # Depth-aware prompts: different prompts for different depth ranges
            self.depth_prompts = nn.Parameter(torch.zeros(1, num_prompts, dim))
            nn.init.trunc_normal_(self.depth_prompts, std=0.02)

            # Prompt position indicator (which depth slices to attend to)
            self.depth_gate = nn.Sequential(
                nn.Linear(dim, D),
                nn.Softmax(dim=-1)
            )
        else:  # 'full'
            # Standard learnable prompts
            self.prompts = nn.Parameter(torch.zeros(1, num_prompts, dim))
            nn.init.trunc_normal_(self.prompts, std=0.02)

        # Prompt projection (optional refinement)
        self.prompt_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.prompt_proj.weight)
        nn.init.zeros_(self.prompt_proj.bias)

    def forward(self, x):
        """
        Args:
            x: (B, N, dim) - patch tokens (without CLS)
        Returns:
            prompted_x: (B, N + num_prompts, dim)
        """
        B = x.shape[0]

        if self.prompt_mode == 'depth':
            prompts = self.depth_prompts.expand(B, -1, -1)
        else:
            prompts = self.prompts.expand(B, -1, -1)

        # Optional: refine prompts
        prompts = prompts + self.prompt_proj(prompts)

        return torch.cat([prompts, x], dim=1)

    def get_num_prompts(self):
        return self.num_prompts


class PromptAttentionPool(nn.Module):
    """Pool patch-wise pre-adapter bus features into one context vector."""

    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x):
        # Exclude CLS: the context prompt is conditioned on image patches.
        patches = x[:, 1:] if x.shape[1] > 1 else x
        weights = torch.softmax(self.score(patches), dim=1)
        return (weights * patches).sum(dim=1)


class PrebusPromptGenerator(nn.Module):
    """Per-layer P_base + patient-conditioned delta, with a private up projection."""

    def __init__(self, depth, bus_dim, model_dim, num_prompts):
        super().__init__()
        self.num_prompts = num_prompts
        self.bus_dim = bus_dim
        self.P_base = nn.Parameter(torch.empty(depth, num_prompts, bus_dim))
        nn.init.trunc_normal_(self.P_base, std=0.02)
        self.generators = nn.ModuleList(
            [nn.Linear(bus_dim, num_prompts * bus_dim) for _ in range(depth)]
        )
        for layer in self.generators:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        # "noshare": this projection is not an adapter up-projection.
        self.up = nn.Linear(bus_dim, model_dim)
        nn.init.xavier_uniform_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, layer_idx, context):
        batch = context.shape[0]
        delta = self.generators[layer_idx](context).view(
            batch, self.num_prompts, self.bus_dim
        )
        return self.up(self.P_base[layer_idx].unsqueeze(0) + delta)

    def base_prompt(self, layer_idx):
        return self.up(self.P_base[layer_idx])


class RawDeepPrompts(nn.Module):
    """Independent VPT-Deep prompts for every Transformer layer."""

    def __init__(self, depth, num_prompts, dim):
        super().__init__()
        self.prompt = nn.Parameter(torch.empty(depth, num_prompts, dim))
        nn.init.trunc_normal_(self.prompt, std=0.02)

    def layer(self, layer_idx, batch):
        return self.prompt[layer_idx].unsqueeze(0).expand(batch, -1, -1)


class DVPTShareMLP(nn.Module):
    """Vanilla DVPT prompt-to-token update used by the ViT-L campaign."""

    def __init__(self, dim, num_prompts, latent_dim=20):
        super().__init__()
        self.num_prompts = int(num_prompts)
        self.down = nn.Linear(dim, latent_dim)
        self.up = nn.Linear(latent_dim, dim)
        self.scale = nn.Parameter(torch.tensor(dim ** -0.5))
        self.prompt_gate = nn.Parameter(torch.zeros(1))
        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.down.bias)
        nn.init.xavier_uniform_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, tokens):
        low = self.down(tokens)
        prompts = low[:, :self.num_prompts]
        cls = low[:, self.num_prompts:self.num_prompts + 1]
        patches = low[:, self.num_prompts + 1:]
        weights = torch.softmax((prompts @ patches.transpose(-2, -1)) * self.scale, dim=-1)
        prompt_out = weights @ patches
        return self.up(torch.cat([prompt_out, cls, patches], dim=1)) * self.prompt_gate


class AdaptFormerAdapter(nn.Module):
    """AdaptFormer residual branch ported from the native 3DINO PEFT path."""

    def __init__(self, dim, down_dim=64):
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

    def forward(self, x):
        hidden = self.act(self.down(self.norm(x)))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.up(hidden) * self.scale


class ConvPassAdapter(nn.Module):
    """3D ConvPass branch ported from the native 3DINO PEFT implementation."""

    def __init__(self, dim, conv_dim, grid_size):
        super().__init__()
        self.grid_size = tuple(int(value) for value in grid_size)
        self.conv_dim = int(conv_dim)
        self.adapter_down = nn.Linear(dim, self.conv_dim)
        self.adapter_conv = nn.Conv3d(self.conv_dim, self.conv_dim, kernel_size=3, padding=1)
        self.adapter_up = nn.Linear(self.conv_dim, dim)
        nn.init.xavier_uniform_(self.adapter_down.weight)
        nn.init.zeros_(self.adapter_down.bias)
        nn.init.xavier_uniform_(self.adapter_conv.weight)
        nn.init.zeros_(self.adapter_conv.bias)
        nn.init.zeros_(self.adapter_up.weight)
        nn.init.zeros_(self.adapter_up.bias)
        self.act = QuickGELU()
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        batch, tokens, _ = x.shape
        expected = math.prod(self.grid_size)
        if tokens != expected + 1:
            raise ValueError(
                f"ConvPass expected {expected + 1} CLS+patch tokens for grid "
                f"{self.grid_size}, got {tokens}"
            )
        down = self.act(self.adapter_down(x))
        gd, gh, gw = self.grid_size
        patch = down[:, 1:].reshape(batch, gd, gh, gw, self.conv_dim)
        patch = self.adapter_conv(patch.permute(0, 4, 1, 2, 3))
        patch = patch.permute(0, 2, 3, 4, 1).reshape(batch, expected, self.conv_dim)
        cls = down[:, :1].reshape(batch, 1, 1, 1, self.conv_dim)
        cls = self.adapter_conv(cls.permute(0, 4, 1, 2, 3))
        cls = cls.permute(0, 2, 3, 4, 1).reshape(batch, 1, self.conv_dim)
        joined = torch.cat([cls, patch], dim=1)
        return self.adapter_up(self.dropout(self.act(joined)))


def semantic_proxy_anchor_loss(proxies, samples, labels, prompt_class_mask,
                               margin=0.1, alpha=32.0):
    """Proxy-Anchor where one prompt may represent a cluster of several classes."""
    proxies = F.normalize(proxies.float(), dim=-1)
    samples = F.normalize(samples.float(), dim=-1)
    cosine = proxies @ samples.t()
    positive = prompt_class_mask[:, labels].to(dtype=cosine.dtype)
    negative = 1.0 - positive
    pos_term = torch.log1p(
        (torch.exp(-alpha * (cosine - margin)) * positive).sum(dim=1)
    )
    neg_term = torch.log1p(
        (torch.exp(alpha * (cosine + margin)) * negative).sum(dim=1)
    )
    has_positive = positive.bool().any(dim=1)
    pos_loss = (
        pos_term[has_positive].mean()
        if has_positive.any()
        else proxies.new_zeros(())
    )
    return pos_loss + neg_term.mean()


# ============== Attention Modules for Adapter ==============

class ChannelAttention3D(nn.Module):
    """Channel Attention Module for 3D features"""
    def __init__(self, in_channels, reduction_ratio=2):
        super().__init__()
        reduced_channels = max(in_channels // reduction_ratio, 1)

        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)

        self.mlp = nn.Sequential(
            nn.Conv3d(in_channels, reduced_channels, 1, bias=False),
            QuickGELU(),
            nn.Conv3d(reduced_channels, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        attention = self.sigmoid(avg_out + max_out)
        return x * attention


class SpatialAttention3D(nn.Module):
    """Spatial Attention Module for 3D features"""
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv3d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.conv.weight)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_descriptor = torch.cat([avg_out, max_out], dim=1)
        attention = self.sigmoid(self.conv(spatial_descriptor))
        return x * attention


class CBAM3D(nn.Module):
    """Convolutional Block Attention Module (CBAM) for 3D"""
    def __init__(self, in_channels, reduction_ratio=2, spatial_kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention3D(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention3D(spatial_kernel_size)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


# ============== Unified Dense Adapter ==============

class UnifiedDenseAdapter(nn.Module):
    """
    Unified Dense Adapter with configurable attention mechanisms for ablation study.

    Supports window=0 for disabling dense connections.
    """

    VALID_MODES = [
        'conv_only',
        'channel_only',
        'spatial_only',
        'conv_channel',
        'conv_spatial',
        'channel_spatial',
        'conv_channel_spatial',
        'cbam_only',
        'conv_cbam',
    ]

    def __init__(
        self,
        D: int = 768,
        conv_dim: int = 16,
        window_size: int = 12,
        dropout_adapter: float = 0.1,
        mode: str = 'conv_only',
        channel_reduction_ratio: int = 2,
        spatial_kernel_size: int = 7,
        use_pre_activation: bool = True,
        use_post_activation: bool = False,
        conv_kernel_size: int = 3,
        patch_size: tuple = (10, 10, 10),
        dense_mix: str = 'concat',
        dense_token_scope: str = 'all',
        down_style: str = 'legacy_two_stage',
        conv_style: str = 'single',
        activation_style: str = 'legacy',
        bus_tap: str = 'post_dropout',
    ):
        super().__init__()

        assert mode in self.VALID_MODES, f"Invalid mode: {mode}. Choose from {self.VALID_MODES}"
        assert window_size >= 0, f"window_size must be >= 0, got {window_size}"
        assert dense_mix in {'concat', 'weighted_sum', 'mean'}
        assert dense_token_scope in {'all', 'patch'}
        assert down_style in {'legacy_two_stage', 'single'}
        assert conv_style in {'single', 'multiscale'}
        assert activation_style in {'legacy', 'v4'}
        assert bus_tap in {'post_dropout', 'pre_dropout'}

        self.D = D
        self.conv_dim = conv_dim
        self.window = window_size
        self.mode = mode
        self.patch_size = patch_size
        self.use_pre_activation = use_pre_activation
        self.use_post_activation = use_post_activation
        self.dense_mix = dense_mix
        self.dense_token_scope = dense_token_scope
        self.down_style = down_style
        self.conv_style = conv_style
        self.activation_style = activation_style
        self.bus_tap = bus_tap

        # ===== Down Projection =====
        # Adapt input dimension based on whether dense connections are used
        self.use_dense_connections = window_size > 0
        self.mid_dim = conv_dim * 2

        if self.use_dense_connections and dense_mix == 'concat':
            input_dim = D + self.window * conv_dim
        else:
            input_dim = D

        self.down_act = QuickGELU()
        if down_style == 'legacy_two_stage':
            self.down = nn.Linear(input_dim, self.mid_dim)
            self.reduce_to_conv = nn.Linear(self.mid_dim, conv_dim)
        else:
            self.down = nn.Linear(input_dim, conv_dim)
            self.reduce_to_conv = nn.Identity()

        # ===== Feature Transformation Modules =====
        self._build_transformation_modules(
            conv_dim, conv_kernel_size,
            channel_reduction_ratio, spatial_kernel_size
        )

        # ===== Up Projection =====
        self.up = nn.Linear(conv_dim, D)
        self.dropout = nn.Dropout(dropout_adapter)

        if use_pre_activation:
            self.pre_act = QuickGELU()
        if use_post_activation:
            self.post_act = QuickGELU()

        self._init_weights()

    def _build_transformation_modules(
        self,
        conv_dim: int,
        conv_kernel_size: int,
        channel_reduction_ratio: int,
        spatial_kernel_size: int
    ):
        """Build transformation modules based on mode"""

        if self._uses_conv():
            padding = conv_kernel_size // 2
            if self.conv_style == 'single':
                self.conv3d = nn.Conv3d(
                    conv_dim, conv_dim,
                    kernel_size=conv_kernel_size,
                    padding=padding
                )
            else:
                self.conv3d = nn.ModuleList([
                    nn.Conv3d(
                        conv_dim, conv_dim,
                        kernel_size=conv_kernel_size,
                        padding=padding * dilation,
                        dilation=dilation,
                    )
                    for dilation in (1, 2, 3)
                ])
            for conv in (
                self.conv3d if isinstance(self.conv3d, nn.ModuleList) else [self.conv3d]
            ):
                nn.init.xavier_uniform_(conv.weight)
                if conv.bias is not None:
                    nn.init.zeros_(conv.bias)
        else:
            self.conv3d = None

        if self._uses_channel_attention():
            self.channel_attn = ChannelAttention3D(
                conv_dim,
                reduction_ratio=channel_reduction_ratio
            )
        else:
            self.channel_attn = None

        if self._uses_spatial_attention():
            self.spatial_attn = SpatialAttention3D(
                kernel_size=spatial_kernel_size
            )
        else:
            self.spatial_attn = None

    def _uses_conv(self) -> bool:
        return self.mode in [
            'conv_only', 'conv_channel', 'conv_spatial',
            'conv_channel_spatial', 'conv_cbam'
        ]

    def _uses_channel_attention(self) -> bool:
        return self.mode in [
            'channel_only', 'conv_channel', 'channel_spatial',
            'conv_channel_spatial', 'cbam_only', 'conv_cbam'
        ]

    def _uses_spatial_attention(self) -> bool:
        return self.mode in [
            'spatial_only', 'conv_spatial', 'channel_spatial',
            'conv_channel_spatial', 'cbam_only', 'conv_cbam'
        ]

    def _init_weights(self):
        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.down.bias)
        if isinstance(self.reduce_to_conv, nn.Linear):
            nn.init.xavier_uniform_(self.reduce_to_conv.weight)
            nn.init.zeros_(self.reduce_to_conv.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def _prepare_prev_adapters(self, x_norm: torch.Tensor, prev_as: list, B: int, N: int) -> torch.Tensor:
        """Prepare previous adapter outputs with padding if necessary"""
        if not self.use_dense_connections:
            return None  # No dense connections

        use = prev_as[-self.window:]
        if self.dense_token_scope == 'patch':
            full = []
            for item in use:
                item_full = x_norm.new_zeros(B, N, self.conv_dim)
                item_full[:, 1:, :] = item
                full.append(item_full)
            use = full
        if len(use) < self.window:
            pad_n = self.window - len(use)
            pad = [x_norm.new_zeros(B, N, self.conv_dim)] * pad_n
            use = pad + use

        return torch.cat(use, dim=-1)

    def _apply_dense_sum(
        self,
        reduced: torch.Tensor,
        dense_in: torch.Tensor,
        dense_self_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if dense_self_weight is not None:
            reduced = reduced * dense_self_weight
        if dense_in is None:
            return reduced
        if self.dense_token_scope == 'patch':
            reduced = reduced.clone()
            reduced[:, 1:, :] = reduced[:, 1:, :] + dense_in
            return reduced
        return reduced + dense_in

    def _run_conv(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.conv3d, nn.ModuleList):
            return sum((conv(x) for conv in self.conv3d), start=torch.zeros_like(x))
        return self.conv3d(x)

    def _reshape_to_3d(self, x: torch.Tensor, B: int) -> tuple:
        """Reshape sequence to 3D spatial format"""
        D, H, W = self.patch_size

        cls = x[:, :1, :].reshape(B, self.conv_dim, 1, 1, 1)
        patches = x[:, 1:, :].reshape(B, D, H, W, self.conv_dim)
        patches = patches.permute(0, 4, 1, 2, 3)

        return cls, patches

    def _reshape_to_sequence(self, cls: torch.Tensor, patches: torch.Tensor, B: int) -> torch.Tensor:
        """Reshape 3D spatial format back to sequence"""
        D, H, W = self.patch_size

        cls_seq = cls.reshape(B, 1, self.conv_dim)
        patches_seq = patches.permute(0, 2, 3, 4, 1).reshape(B, D * H * W, self.conv_dim)

        return torch.cat([cls_seq, patches_seq], dim=1)

    def _apply_transformation(self, x: torch.Tensor) -> torch.Tensor:
        """Apply transformation based on mode"""
        legacy_activation = self.activation_style == 'legacy'
        if legacy_activation and self.use_pre_activation and hasattr(self, 'pre_act'):
            x = self.pre_act(x)

        if self.mode == 'conv_only':
            x = self._run_conv(x)
        elif self.mode == 'channel_only':
            x = self.channel_attn(x)
        elif self.mode == 'spatial_only':
            x = self.spatial_attn(x)
        elif self.mode == 'conv_channel':
            x = self._run_conv(x)
            if legacy_activation and self.use_pre_activation and hasattr(self, 'pre_act'):
                x = self.pre_act(x)
            x = self.channel_attn(x)
        elif self.mode == 'conv_spatial':
            x = self._run_conv(x)
            if legacy_activation and self.use_pre_activation and hasattr(self, 'pre_act'):
                x = self.pre_act(x)
            x = self.spatial_attn(x)
        elif self.mode in ['channel_spatial', 'cbam_only']:
            x = self.channel_attn(x)
            x = self.spatial_attn(x)
        elif self.mode in ['conv_channel_spatial', 'conv_cbam']:
            x = self._run_conv(x)
            if legacy_activation and self.use_pre_activation and hasattr(self, 'pre_act'):
                x = self.pre_act(x)
            x = self.channel_attn(x)
            x = self.spatial_attn(x)

        if legacy_activation and self.use_post_activation and hasattr(self, 'post_act'):
            x = self.post_act(x)

        return x

    def forward(self, x_norm: torch.Tensor, prev_as: list, dense_in=None,
                dense_self_weight=None) -> tuple:
        """
        Forward pass of the unified adapter

        Args:
            x_norm: Normalized input features (B, N, D)
            prev_as: List of previous adapter outputs (ignored if window=0)

        Returns:
            a_l: Current adapter output (B, N, conv_dim) for dense connections (None if window=0)
            up: Up-projected residual (B, N, D) to add to main stream
        """
        B, N, D = x_norm.shape

        # 1. Prepare input (with or without dense connections)
        if self.use_dense_connections and self.dense_mix == 'concat':
            prev = self._prepare_prev_adapters(x_norm, prev_as, B, N)
            cat = torch.cat([x_norm, prev], dim=-1)
        else:
            cat = x_norm

        # 2. Down-project
        if self.down_style == 'legacy_two_stage':
            down = self.down_act(self.down(cat))
            reduced = self.reduce_to_conv(down)
        else:
            reduced = self.down_act(self.down(cat))
        if self.dense_mix in {'weighted_sum', 'mean'}:
            reduced = self._apply_dense_sum(reduced, dense_in, dense_self_weight)

        # 4. Reshape to 3D for spatial operations
        cls, patches = self._reshape_to_3d(reduced, B)

        # 5. Apply transformation
        patches_transformed = self._apply_transformation(patches)
        cls_transformed = self._apply_transformation(cls)

        # 6. Reshape back to sequence
        a_raw = self._reshape_to_sequence(cls_transformed, patches_transformed, B)
        a_drop = self.dropout(a_raw)

        # 7. Up-project for residual connection
        up = self.up(a_drop)

        # Return None for a_l if not using dense connections (for memory efficiency)
        if not self.use_dense_connections:
            return None, up

        a_bus = a_raw if self.bus_tap == 'pre_dropout' else a_drop
        if self.dense_token_scope == 'patch':
            a_bus = a_bus[:, 1:, :]
        return a_bus, up

    def get_config(self) -> dict:
        return {
            'mode': self.mode,
            'D': self.D,
            'conv_dim': self.conv_dim,
            'window_size': self.window,
            'use_dense_connections': self.use_dense_connections,
            'dense_mix': self.dense_mix,
            'dense_token_scope': self.dense_token_scope,
            'down_style': self.down_style,
            'conv_style': self.conv_style,
            'activation_style': self.activation_style,
            'bus_tap': self.bus_tap,
            'uses_conv': self._uses_conv(),
            'uses_channel_attention': self._uses_channel_attention(),
            'uses_spatial_attention': self._uses_spatial_attention(),
        }

    def count_parameters(self) -> dict:
        counts = {}
        counts['down_proj'] = sum(p.numel() for p in [self.down.weight, self.down.bias])
        counts['reduce'] = sum(p.numel() for p in self.reduce_to_conv.parameters())

        if self.conv3d is not None:
            counts['conv3d'] = sum(p.numel() for p in self.conv3d.parameters())
        if self.channel_attn is not None:
            counts['channel_attn'] = sum(p.numel() for p in self.channel_attn.parameters())
        if self.spatial_attn is not None:
            counts['spatial_attn'] = sum(p.numel() for p in self.spatial_attn.parameters())

        counts['up_proj'] = sum(p.numel() for p in [self.up.weight, self.up.bias])
        counts['total'] = sum(counts.values())
        return counts


# ============== Unified Dense Transformer ==============

class UnifiedDenseTransformer(nn.Module):
    """Dense Transformer with configurable adapter modes"""
    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        conv_dim: int,
        window: int = 4,
        dropout: float = 0.,
        dropout_adapter: float = 0.1,
        adapter_mode: str = 'conv_only',
        channel_reduction_ratio: int = 2,
        spatial_kernel_size: int = 7,
        use_pre_activation: bool = True,
        use_post_activation: bool = False,
        patch_size: tuple = (10, 10, 10),
        pre_adapter_mode: str = None,
        post_adapter_mode: str = None,
        dense_mix: str = 'concat',
        dense_token_scope: str = 'all',
        down_style: str = 'legacy_two_stage',
        conv_style: str = 'single',
        activation_style: str = 'legacy',
        bus_tap: str = 'post_dropout',
        dense_weight_init: str = 'legacy_uniform',
        dense_history_init_mass: float = 0.2,
        dense_history_decay: float = 0.8,
        prompt_mode: str = 'none',
        num_prompts: int = 5,
        guided_prompts: int = None,
        num_classes: int = 5,
        use_prompt_ml: bool = False,
        ml_beta: float = 0.05,
        ml_lambda: float = 0.05,
        ml_margin: float = 0.1,
        ml_alpha: float = 32.0,
        ml_pool: str = 'tokens',
        ml_layers: str = 'last1',
        last_prompt_to_head: bool = False,
        dvpt_num_prompts: int = 50,
        dvpt_latent_dim: int = 20,
        peft_mode: str = 'none',
        adaptformer_down_dim: int = 64,
        convpass_dim: int = 16,
    ):
        super().__init__()

        # Validate window size
        assert window >= 0, f"window must be >= 0, got {window}"
        assert window <= depth, f"window ({window}) must be <= depth ({depth})"

        self.depth = depth
        self.window = window
        self.use_dense_connections = window > 0
        self.dense_mix = dense_mix
        if dense_weight_init not in {'legacy_uniform', 'self_recency_softmax'}:
            raise ValueError(
                'dense_weight_init must be legacy_uniform|self_recency_softmax, '
                f'got {dense_weight_init}'
            )
        if not 0.0 < dense_history_init_mass < 1.0:
            raise ValueError('dense_history_init_mass must be in (0, 1)')
        if not 0.0 < dense_history_decay < 1.0:
            raise ValueError('dense_history_decay must be in (0, 1)')
        self.dense_weight_init = dense_weight_init
        self.dense_history_init_mass = float(dense_history_init_mass)
        self.dense_history_decay = float(dense_history_decay)
        assert prompt_mode in {'none', 'davpt', 'prebus_noshare', 'dvpt'}
        assert not use_prompt_ml or prompt_mode in {'davpt', 'prebus_noshare'}
        if prompt_mode != 'dvpt':
            assert num_prompts <= num_classes, (
                "guided prompts cannot exceed classes; add separate unguided prompts if needed"
            )
        if prompt_mode == 'dvpt':
            if use_prompt_ml or last_prompt_to_head:
                raise ValueError('DVPT cannot use DA-VPT metric guidance or prompt-to-head concat')
            if dvpt_num_prompts < 1 or dvpt_latent_dim < 1:
                raise ValueError('DVPT prompt count and latent dimension must be positive')
        self.prompt_mode = prompt_mode
        self.num_prompts = num_prompts
        self.num_classes = num_classes
        self.use_prompt_ml = bool(use_prompt_ml)
        self.guided_prompts = num_prompts if guided_prompts is None else int(guided_prompts)
        if self.use_prompt_ml and not 1 <= self.guided_prompts <= num_prompts:
            raise ValueError(
                f"guided_prompts must be in [1, num_prompts={num_prompts}], got {self.guided_prompts}"
            )
        self.ml_beta = ml_beta
        self.ml_lambda = ml_lambda
        self.ml_margin = ml_margin
        self.ml_alpha = ml_alpha
        if ml_pool not in {'tokens', 'mean'}:
            raise ValueError(f"ml_pool must be tokens|mean, got {ml_pool}")
        self.ml_pool = ml_pool
        if ml_layers == 'last1':
            self._ml_active = {depth - 1}
        elif ml_layers == 'last3':
            self._ml_active = set(range(max(0, depth - 3), depth))
        elif ml_layers == 'deep_quarter':
            self._ml_active = set(range(depth - max(1, depth // 4), depth))
        elif ml_layers == 'deep_third':
            self._ml_active = set(range(depth - max(1, depth // 3), depth))
        elif ml_layers == 'deep_half':
            self._ml_active = set(range(depth // 2, depth))
        else:
            raise ValueError(
                "ml_layers must be last1|last3|deep_quarter|deep_third|deep_half, "
                f"got {ml_layers}"
            )
        self.ml_layers = ml_layers
        self._ml_cache = []
        self.last_prompt_to_head = bool(last_prompt_to_head)
        self.last_prompt_output = None

        pre_mode = pre_adapter_mode if pre_adapter_mode is not None else adapter_mode
        post_mode = post_adapter_mode if post_adapter_mode is not None else adapter_mode
        if peft_mode not in {'none', 'adaptformer', 'convpass'}:
            raise ValueError(f"peft_mode must be none|adaptformer|convpass, got {peft_mode}")
        if peft_mode != 'none' and (
            pre_mode != 'identity' or post_mode != 'identity' or window != 0
        ):
            raise ValueError(
                "the standalone AdaptFormer/ConvPass ports require identity EViKO "
                "adapters and window=0"
            )
        self.peft_mode = peft_mode

        self.layers = nn.ModuleList([])

        for _ in range(depth):
            pre_adapter = nn.Identity() if pre_mode == 'identity' else UnifiedDenseAdapter(
                D=dim,
                conv_dim=conv_dim,
                window_size=window,
                dropout_adapter=dropout_adapter,
                mode=pre_mode,
                channel_reduction_ratio=channel_reduction_ratio,
                spatial_kernel_size=spatial_kernel_size,
                use_pre_activation=use_pre_activation,
                use_post_activation=use_post_activation,
                patch_size=patch_size,
                dense_mix=dense_mix,
                dense_token_scope=dense_token_scope,
                down_style=down_style,
                conv_style=conv_style,
                activation_style=activation_style,
                bus_tap=bus_tap,
            )

            post_adapter = nn.Identity() if post_mode == 'identity' else UnifiedDenseAdapter(
                D=dim,
                conv_dim=conv_dim,
                window_size=window,
                dropout_adapter=dropout_adapter,
                mode=post_mode,
                channel_reduction_ratio=channel_reduction_ratio,
                spatial_kernel_size=spatial_kernel_size,
                use_pre_activation=use_pre_activation,
                use_post_activation=use_post_activation,
                patch_size=patch_size,
                dense_mix=dense_mix,
                dense_token_scope=dense_token_scope,
                down_style=down_style,
                conv_style=conv_style,
                activation_style=activation_style,
                bus_tap=bus_tap,
            )

            attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
            ff = FeedForward(dim, mlp_dim, dropout=dropout)

            self.layers.append(nn.ModuleList([pre_adapter, attn, post_adapter, ff]))

        self.adaptformer_adapters = nn.ModuleList()
        self.convpass_pre_adapters = nn.ModuleList()
        self.convpass_post_adapters = nn.ModuleList()
        if peft_mode == 'adaptformer':
            if adaptformer_down_dim < 1:
                raise ValueError("adaptformer_down_dim must be positive")
            self.adaptformer_adapters = nn.ModuleList(
                [AdaptFormerAdapter(dim, adaptformer_down_dim) for _ in range(depth)]
            )
        elif peft_mode == 'convpass':
            if convpass_dim < 1:
                raise ValueError("convpass_dim must be positive")
            self.convpass_pre_adapters = nn.ModuleList(
                [ConvPassAdapter(dim, convpass_dim, patch_size) for _ in range(depth)]
            )
            self.convpass_post_adapters = nn.ModuleList(
                [ConvPassAdapter(dim, convpass_dim, patch_size) for _ in range(depth)]
            )

        self.norm = nn.LayerNorm(dim)
        if prompt_mode == 'davpt':
            self.raw_prompts = RawDeepPrompts(depth, num_prompts, dim)
            self.prompt_pool = None
            self.prompt_gen = None
        elif prompt_mode == 'prebus_noshare':
            self.raw_prompts = None
            self.prompt_pool = PromptAttentionPool(conv_dim)
            self.prompt_gen = PrebusPromptGenerator(depth, conv_dim, dim, num_prompts)
        else:
            self.raw_prompts = None
            self.prompt_pool = None
            self.prompt_gen = None
        self.dvpt_num_prompts = int(dvpt_num_prompts)
        self.dvpt_latent_dim = int(dvpt_latent_dim)
        if prompt_mode == 'dvpt':
            scale = dim ** -0.5
            self.dvpt_prompt_embeddings = nn.Parameter(
                torch.randn(1, self.dvpt_num_prompts, dim)
            )
            self.dvpt_prompt_positional_embedding = nn.Parameter(
                scale * torch.randn(1, self.dvpt_num_prompts, dim)
            )
            self.dvpt_prompt_updates = nn.ModuleList([
                DVPTShareMLP(dim, self.dvpt_num_prompts, self.dvpt_latent_dim)
                for _ in range(depth)
            ])
        else:
            self.dvpt_prompt_embeddings = None
            self.dvpt_prompt_positional_embedding = None
            self.dvpt_prompt_updates = nn.ModuleList()

        initial_mapping = torch.zeros(self.guided_prompts, num_classes, dtype=torch.bool)
        for class_idx in range(num_classes):
            initial_mapping[min(class_idx * self.guided_prompts // num_classes,
                                self.guided_prompts - 1),
                            class_idx] = True
        self.register_buffer('prompt_class_mask', initial_mapping)
        self.register_buffer('semantic_centers', torch.zeros(self.guided_prompts, dim))
        self.register_buffer('semantic_centers_valid', torch.tensor(False))
        if self.use_dense_connections and dense_mix == 'weighted_sum':
            self.pre_dense_W = nn.Parameter(torch.zeros(depth, depth))
            self.post_dense_W = nn.Parameter(torch.zeros(depth, depth))
            if dense_weight_init == 'self_recency_softmax':
                self.pre_dense_self_logit = nn.Parameter(torch.zeros(depth))
                self.post_dense_self_logit = nn.Parameter(torch.zeros(depth))
                self._init_self_recency_logits()
            else:
                self.register_parameter('pre_dense_self_logit', None)
                self.register_parameter('post_dense_self_logit', None)
        else:
            self.register_parameter('pre_dense_W', None)
            self.register_parameter('post_dense_W', None)
            self.register_parameter('pre_dense_self_logit', None)
            self.register_parameter('post_dense_self_logit', None)

        self.adapter_config = {
            'pre_adapter_mode': pre_mode,
            'post_adapter_mode': post_mode,
            'conv_dim': conv_dim,
            'window': window,
            'use_dense_connections': self.use_dense_connections,
            'dense_mix': dense_mix,
            'dense_weight_init': dense_weight_init,
            'dense_history_init_mass': self.dense_history_init_mass,
            'dense_history_decay': self.dense_history_decay,
            'dense_token_scope': dense_token_scope,
            'down_style': down_style,
            'conv_style': conv_style,
            'activation_style': activation_style,
            'bus_tap': bus_tap,
            'prompt_mode': prompt_mode,
            'num_prompts': num_prompts,
            'guided_prompts': self.guided_prompts,
            'use_prompt_ml': self.use_prompt_ml,
            'ml_guidance_layers': self.ml_layers,
            'ml_pool': self.ml_pool,
            'peft_mode': self.peft_mode,
            'adaptformer_down_dim': int(adaptformer_down_dim),
            'convpass_dim': int(convpass_dim),
        }
        self.adapters_disabled = pre_mode == 'identity' and post_mode == 'identity'
        if (pre_mode == 'identity') != (post_mode == 'identity'):
            raise ValueError('identity mode must disable both pre and post adapters')
        if self.adapters_disabled and self.use_dense_connections:
            raise ValueError('identity adapter mode requires window=0')

    def _init_self_recency_logits(self):
        """Initialize self/history probabilities exactly, without random logits."""
        eps = self.dense_history_init_mass
        log_decay = math.log(self.dense_history_decay)
        with torch.no_grad():
            for layer_idx in range(1, self.depth):
                n = layer_idx
                # history[0] is oldest and history[n - 1] is most recent.
                history_logits = torch.arange(
                    n - 1, -1, -1,
                    device=self.pre_dense_W.device,
                    dtype=self.pre_dense_W.dtype,
                ) * log_decay
                self.pre_dense_W[layer_idx, :n].copy_(history_logits)
                self.post_dense_W[layer_idx, :n].copy_(history_logits)
                self_logit = torch.logsumexp(history_logits, dim=0) + math.log((1.0 - eps) / eps)
                self.pre_dense_self_logit[layer_idx].copy_(self_logit)
                self.post_dense_self_logit[layer_idx].copy_(self_logit)

    @staticmethod
    def _weighted_history(history: list, layer_idx: int, W: torch.Tensor):
        if layer_idx == 0 or not history:
            return None
        n = len(history)
        weights = torch.softmax(W[layer_idx, :n], dim=0)
        mixed = weights[0] * history[0]
        for j in range(1, n):
            mixed = mixed + weights[j] * history[j]
        return mixed

    @staticmethod
    def _mean_history(history: list, layer_idx: int):
        """Fixed causal arithmetic mean of earlier buses; no learned scalars."""
        if layer_idx == 0 or not history:
            return None
        mixed = history[0]
        for previous in history[1:]:
            mixed = mixed + previous
        return mixed / len(history)

    def _weighted_history_with_self(self, history: list, layer_idx: int, W: torch.Tensor,
                                    self_logits: torch.Tensor):
        if layer_idx == 0 or not history:
            return None, None
        n = len(history)
        alpha = torch.softmax(
            torch.cat([self_logits[layer_idx:layer_idx + 1], W[layer_idx, :n]]), dim=0
        )
        self_weight, weights = alpha[:1], alpha[1:]
        mixed = weights[0] * history[0]
        for j in range(1, n):
            mixed = mixed + weights[j] * history[j]
        return mixed, self_weight

    @torch.no_grad()
    def update_prompt_mapping(self, class_representations):
        """K-means C class-level CLS representations into M semantic prompt groups."""
        reps = F.normalize(class_representations.float(), dim=-1)
        if self.guided_prompts == self.num_classes:
            # Exact low-C k-means solution: one class representation per cluster.
            # Keeping class order fixes otherwise arbitrary cluster-ID permutations.
            assignments = torch.arange(self.num_classes, device=reps.device)
            centers = reps
        else:
            if bool(self.semantic_centers_valid):
                centers = F.normalize(self.semantic_centers.float(), dim=-1)
            else:
                # Deterministic farthest-point initialization.
                chosen = [0]
                while len(chosen) < self.guided_prompts:
                    current = reps[chosen]
                    distance = 1.0 - reps @ current.t()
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
        """Return raw and weighted DA-VPT terms averaged over guided blocks.

        The train engine consumes these fields for audit logging.  Keeping the
        decomposition here ensures the log is the exact tensor computation
        used to form ``total``, rather than a post-hoc estimate.
        """
        zero = labels.new_zeros((), dtype=torch.float32)
        result = {
            'patch_raw': zero,
            'cls_raw': zero,
            'patch_weighted': zero,
            'cls_weighted': zero,
            'total': zero,
            'guided_layers': len(self._ml_cache),
        }
        if not self.use_prompt_ml or not self._ml_cache:
            return result
        patch_total, cls_total = zero, zero
        for attn, proxy_embed, token_features in self._ml_cache:
            # Use the actual normalized query projection of the frozen attention.
            proxy_q = attn.to_qkv(attn.norm(proxy_embed[:self.guided_prompts]))[..., :proxy_embed.shape[-1]]
            cls_features = token_features[:, 0]
            patch_features = token_features[:, 1:]
            batch, patches, dim = patch_features.shape
            patch_raw = proxy_q.new_zeros(())
            cls_raw = proxy_q.new_zeros(())
            if self.ml_beta > 0:
                if self.ml_pool == 'mean':
                    patch_samples = patch_features.mean(dim=1)
                    patch_labels = labels
                else:
                    patch_samples = patch_features.reshape(batch * patches, dim)
                    patch_labels = labels.repeat_interleave(patches)
                patch_raw = semantic_proxy_anchor_loss(
                    proxy_q,
                    patch_samples,
                    patch_labels,
                    self.prompt_class_mask,
                    self.ml_margin,
                    self.ml_alpha,
                )
            if self.ml_lambda > 0:
                cls_raw = semantic_proxy_anchor_loss(
                    proxy_q,
                    cls_features,
                    labels,
                    self.prompt_class_mask,
                    self.ml_margin,
                    self.ml_alpha,
                )
            patch_total = patch_total + patch_raw
            cls_total = cls_total + cls_raw
        count = len(self._ml_cache)
        patch_raw = patch_total / count
        cls_raw = cls_total / count
        patch_weighted = self.ml_beta * patch_raw
        cls_weighted = self.ml_lambda * cls_raw
        return {
            'patch_raw': patch_raw,
            'cls_raw': cls_raw,
            'patch_weighted': patch_weighted,
            'cls_weighted': cls_weighted,
            'total': patch_weighted + cls_weighted,
            'guided_layers': count,
        }

    def ml_loss(self, labels):
        """Backward-compatible scalar DA-VPT objective."""
        return self.ml_loss_components(labels)['total']

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prev_pre = [] if self.use_dense_connections else None
        prev_post = [] if self.use_dense_connections else None
        self._ml_cache = []
        self.last_prompt_output = None
        dvpt_prompts = None
        if self.prompt_mode == 'dvpt':
            dvpt_prompts = (
                self.dvpt_prompt_embeddings.expand(x.shape[0], -1, -1)
                + self.dvpt_prompt_positional_embedding
            )

        for layer_idx, (pre_ad, attn, post_ad, ff) in enumerate(self.layers):
            x_norm = (
                attn.norm(x)
                if (not self.adapters_disabled or self.peft_mode == 'convpass')
                else None
            )
            if self.adapters_disabled:
                a_pre, up_pre = None, 0.0
            else:
                # Pre-adapter branch
                if self.dense_mix == 'weighted_sum' and self.pre_dense_self_logit is not None:
                    dense_pre, dense_pre_self = self._weighted_history_with_self(
                        prev_pre, layer_idx, self.pre_dense_W, self.pre_dense_self_logit
                    )
                elif self.dense_mix == 'mean':
                    dense_pre = self._mean_history(prev_pre, layer_idx)
                    dense_pre_self = None
                else:
                    dense_pre = self._weighted_history(prev_pre, layer_idx, self.pre_dense_W) \
                        if self.dense_mix == 'weighted_sum' else None
                    dense_pre_self = None
                pre_kwargs = {'dense_in': dense_pre}
                if dense_pre_self is not None:
                    pre_kwargs['dense_self_weight'] = dense_pre_self
                a_pre, up_pre = pre_ad(x_norm, prev_pre if self.use_dense_connections else [], **pre_kwargs)

                if self.use_dense_connections and a_pre is not None:
                    prev_pre.append(a_pre)

            if self.peft_mode == 'convpass':
                up_pre = up_pre + self.convpass_pre_adapters[layer_idx](x_norm)

            # Attention. DVPT keeps its 50 prompt tokens in the sequence and
            # updates them after each block; DA-VPT keeps the existing raw
            # deep-prompt path unchanged.
            if self.prompt_mode == 'dvpt':
                prompted_out = attn(torch.cat([dvpt_prompts, x], dim=1))
                prompt_attention = prompted_out[:, :self.dvpt_num_prompts]
                attn_out = prompted_out[:, self.dvpt_num_prompts:]
            elif self.prompt_mode == 'davpt':
                prompt = self.raw_prompts.layer(layer_idx, x.shape[0])
            elif self.prompt_mode == 'prebus_noshare':
                prompt = self.prompt_gen(layer_idx, self.prompt_pool(a_pre))
            else:
                prompt = None

            if self.prompt_mode == 'dvpt':
                pass
            elif prompt is None:
                attn_out = attn(x)
            else:
                prompted_out = attn(torch.cat([prompt, x], dim=1))
                if self.last_prompt_to_head and layer_idx == self.depth - 1:
                    self.last_prompt_output = prompted_out[:, :self.num_prompts]
                attn_out = prompted_out[:, self.num_prompts:]
                if self.use_prompt_ml and layer_idx in self._ml_active:
                    proxy = (
                        self.raw_prompts.prompt[layer_idx]
                        if self.prompt_mode == 'davpt'
                        else self.prompt_gen.base_prompt(layer_idx)
                    )
                    self._ml_cache.append((attn, proxy, attn_out))
            x = x + attn_out + up_pre

            adaptformer_out = (
                self.adaptformer_adapters[layer_idx](x)
                if self.peft_mode == 'adaptformer' else 0.0
            )

            if dvpt_prompts is not None:
                dvpt_update = self.dvpt_prompt_updates[layer_idx](
                    torch.cat([dvpt_prompts, x], dim=1)
                )
                dvpt_prompts = (
                    dvpt_prompts
                    + prompt_attention
                    + dvpt_update[:, :self.dvpt_num_prompts]
                )
                x = x + dvpt_update[:, self.dvpt_num_prompts:]

            x_norm2 = (
                ff.norm(x)
                if (not self.adapters_disabled or self.peft_mode == 'convpass')
                else None
            )
            if self.adapters_disabled:
                up_post = 0.0
            else:
                # Post-adapter branch
                if self.dense_mix == 'weighted_sum' and self.post_dense_self_logit is not None:
                    dense_post, dense_post_self = self._weighted_history_with_self(
                        prev_post, layer_idx, self.post_dense_W, self.post_dense_self_logit
                    )
                elif self.dense_mix == 'mean':
                    dense_post = self._mean_history(prev_post, layer_idx)
                    dense_post_self = None
                else:
                    dense_post = self._weighted_history(prev_post, layer_idx, self.post_dense_W) \
                        if self.dense_mix == 'weighted_sum' else None
                    dense_post_self = None
                post_kwargs = {'dense_in': dense_post}
                if dense_post_self is not None:
                    post_kwargs['dense_self_weight'] = dense_post_self
                a_post, up_post = post_ad(x_norm2, prev_post if self.use_dense_connections else [], **post_kwargs)

                if self.use_dense_connections and a_post is not None:
                    prev_post.append(a_post)

            if self.peft_mode == 'convpass':
                up_post = up_post + self.convpass_post_adapters[layer_idx](x_norm2)

            # FFN
            ff_out = ff(x)
            x = x + ff_out + up_post + adaptformer_out

            if dvpt_prompts is not None:
                dvpt_prompts = dvpt_prompts + ff(dvpt_prompts)

            # Memory management
            if self.use_dense_connections:
                if len(prev_pre) > self.window:
                    prev_pre = prev_pre[-self.window:]
                if len(prev_post) > self.window:
                    prev_post = prev_post[-self.window:]

        if dvpt_prompts is not None:
            return self.norm(x), self.norm(dvpt_prompts)
        return self.norm(x)

    def get_adapter_stats(self) -> dict:
        total_params = 0
        adapter_params = 0

        for name, param in self.named_parameters():
            total_params += param.numel()
            if any(kw in name for kw in ['adapter', 'down', 'reduce', 'up', 'conv3d', 'channel_attn', 'spatial_attn']):
                adapter_params += param.numel()

        return {
            'total_params': total_params,
            'adapter_params': adapter_params,
            'adapter_ratio': adapter_params / total_params if total_params > 0 else 0,
            'config': self.adapter_config,
        }


# ============== Vision Transformer with Unified Adapter ==============

class UnifiedVisionTransformer(nn.Module):
    """
    Vision Transformer with Unified Dense Adapters and 2D→3D adaptation strategies.

    Supports multiple configurations via AdapterConfig switches.
    """
    def __init__(
        self,
        *,
        image_size,
        image_patch_size,
        frames,
        frame_patch_size,
        num_classes,
        dim,
        depth,
        heads,
        mlp_dim,
        pool='cls',
        channels=1,
        dim_head=64,
        dropout=0.,
        emb_dropout=0.,
        pretrain_path=None,
        freeze_vit=False,
        # Adapter configuration
        conv_dim=16,
        window=12,
        dropout_adapter=0.1,
        adapter_mode='conv_only',
        pre_adapter_mode=None,
        post_adapter_mode=None,
        channel_reduction_ratio=2,
        spatial_kernel_size=7,
        use_pre_activation=True,
        use_post_activation=False,
        dense_mix='concat',
        dense_token_scope='all',
        down_style='legacy_two_stage',
        conv_style='single',
        activation_style='legacy',
        bus_tap='post_dropout',
        dense_weight_init='legacy_uniform',
        dense_history_init_mass=0.2,
        dense_history_decay=0.8,
        # NEW: 2D→3D Adaptation Strategy Switches
        pos_embed_strategy='decomposed',      # 'original', 'decomposed', 'decomposed_adapted'
        patch_embed_strategy='center_weighted',  # 'replicate', 'center_weighted', 'adapted'
        patch_rgb_reduce='sum',
        visual_prompt_strategy='none',        # 'none', 'depth', 'full'
        num_visual_prompts=10,
        pos_adapter_reduction=8,
        patch_adapter_reduction=4,
        # Deep prompt ablations on the unchanged DenseTransformer/v3 base
        prompt_mode='none',                # none | davpt | prebus_noshare
        num_prompts=5,
        guided_prompts=None,
        use_prompt_ml=False,
        ml_beta=0.05,
        ml_lambda=0.05,
        ml_margin=0.1,
        ml_alpha=32.0,
        ml_pool='tokens',
        ml_layers='last1',
        task_grad_to_prompt=True,
        last_prompt_to_head=False,
        dvpt_num_prompts=50,
        dvpt_latent_dim=20,
        peft_mode='none',
        adaptformer_down_dim=64,
        convpass_dim=16,
        head_type='softmax',
    ):
        super().__init__()

        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(image_patch_size)

        assert image_height % patch_height == 0 and image_width % patch_width == 0
        assert frames % frame_patch_size == 0

        # Validate window size
        assert window >= 0, f"window must be >= 0, got {window}"
        assert window <= depth, f"window ({window}) must be <= depth ({depth})"

        num_patches = (image_height // patch_height) * (image_width // patch_width) * (frames // frame_patch_size)
        self.num_patches = num_patches
        self.image_size = image_size
        self.image_patch_size = image_patch_size
        self.frames = frames
        self.frame_patch_size = frame_patch_size
        self.dim = dim

        assert pool in {'cls', 'mean'}

        # Calculate patch dimensions
        patch_d = frames // frame_patch_size
        patch_h = image_height // patch_height
        patch_w = image_width // patch_width
        self.patch_size = (patch_d, patch_h, patch_w)

        # Store strategy switches
        self.pos_embed_strategy = pos_embed_strategy
        self.patch_embed_strategy = patch_embed_strategy
        assert patch_rgb_reduce in {'sum', 'mean'}
        self.patch_rgb_reduce = patch_rgb_reduce
        self.visual_prompt_strategy = visual_prompt_strategy

        # ===== Patch Embedding =====
        self.conv_proj = nn.Sequential(
            nn.Conv3d(
                channels, dim,
                kernel_size=(frame_patch_size, image_patch_size, image_patch_size),
                stride=(frame_patch_size, image_patch_size, image_patch_size),
            )
        )

        # ===== Positional Embedding (strategy-dependent) =====
        if pos_embed_strategy == 'original':
            # Original: single interpolated positional embedding
            self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
            self.pos_embed_spatial = None
            self.pos_embed_temporal = None
            self.pos_adapter = None
        elif pos_embed_strategy in ['decomposed', 'decomposed_adapted']:
            # Decomposed: separate spatial and temporal
            self.pos_embed_spatial = nn.Parameter(torch.zeros(1, patch_h * patch_w, dim))
            self.pos_embed_temporal = nn.Parameter(torch.zeros(1, patch_d, dim))
            self.pos_embedding = None

            if pos_embed_strategy == 'decomposed_adapted':
                self.pos_adapter = DepthPositionAdapter(
                    dim=dim,
                    num_depth_patches=patch_d,
                    reduction_ratio=pos_adapter_reduction
                )
            else:
                self.pos_adapter = None
        else:
            raise ValueError(f"Unknown pos_embed_strategy: {pos_embed_strategy}")

        # ===== Patch Embedding Adapter =====
        if patch_embed_strategy == 'adapted':
            self.patch_adapter = PatchEmbedAdapter(
                dim=dim,
                depth_kernel_size=3,
                reduction_ratio=patch_adapter_reduction
            )
        else:
            self.patch_adapter = None

        # ===== Visual Prompting =====
        if visual_prompt_strategy != 'none':
            self.visual_prompt = Visual3DPrompt(
                dim=dim,
                num_prompts=num_visual_prompts,
                patch_size=self.patch_size,
                prompt_mode=visual_prompt_strategy
            )
            # Adjust number of tokens for CLS position embedding
            self.num_prompt_tokens = num_visual_prompts
        else:
            self.visual_prompt = None
            self.num_prompt_tokens = 0

        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = UnifiedDenseTransformer(
            dim=dim,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            conv_dim=conv_dim,
            window=window,
            dropout=dropout,
            dropout_adapter=dropout_adapter,
            adapter_mode=adapter_mode,
            pre_adapter_mode=pre_adapter_mode,
            post_adapter_mode=post_adapter_mode,
            channel_reduction_ratio=channel_reduction_ratio,
            spatial_kernel_size=spatial_kernel_size,
            use_pre_activation=use_pre_activation,
            use_post_activation=use_post_activation,
            patch_size=self.patch_size,
            dense_mix=dense_mix,
            dense_token_scope=dense_token_scope,
            down_style=down_style,
            conv_style=conv_style,
            activation_style=activation_style,
            bus_tap=bus_tap,
            dense_weight_init=dense_weight_init,
            dense_history_init_mass=dense_history_init_mass,
            dense_history_decay=dense_history_decay,
            prompt_mode=prompt_mode,
            num_prompts=num_prompts,
            guided_prompts=guided_prompts,
            num_classes=num_classes,
            use_prompt_ml=use_prompt_ml,
            ml_beta=ml_beta,
            ml_lambda=ml_lambda,
            ml_margin=ml_margin,
            ml_alpha=ml_alpha,
            ml_pool=ml_pool,
            ml_layers=ml_layers,
            last_prompt_to_head=last_prompt_to_head,
            dvpt_num_prompts=dvpt_num_prompts,
            dvpt_latent_dim=dvpt_latent_dim,
            peft_mode=peft_mode,
            adaptformer_down_dim=adaptformer_down_dim,
            convpass_dim=convpass_dim,
        )

        self.pool = pool
        self.use_prompt_ml = bool(use_prompt_ml)
        self.task_grad_to_prompt = bool(task_grad_to_prompt)
        self.last_prompt_to_head = bool(last_prompt_to_head)
        if self.last_prompt_to_head and prompt_mode != 'davpt':
            raise ValueError('last_prompt_to_head requires prompt_mode=davpt')
        self.num_classes = num_classes
        self.register_buffer('_semantic_sum', torch.zeros(num_classes, dim), persistent=False)
        self.register_buffer('_semantic_count', torch.zeros(num_classes), persistent=False)
        self._last_cls = None
        self.to_latent = nn.Identity()
        head_dim = dim * (num_prompts + 1) if self.last_prompt_to_head else dim
        if head_type == 'softmax':
            self.mlp_head = nn.Linear(head_dim, num_classes)
        elif head_type == 'coral':
            from common.ordinal import CoralHead
            if self.last_prompt_to_head:
                raise ValueError('last_prompt_to_head is only defined for the softmax concat head')
            self.mlp_head = CoralHead(dim, num_classes)
        elif head_type == 'corn':
            from common.ordinal import CornHead
            if self.last_prompt_to_head:
                raise ValueError('last_prompt_to_head is only defined for the softmax concat head')
            self.mlp_head = CornHead(dim, num_classes)
        else:
            raise ValueError(f"head_type must be softmax|coral|corn, got {head_type}")
        self.head_type = head_type

        if pretrain_path is not None:
            self.load_pretrain(pretrain_path)
            print(f'Load pretrained {pretrain_path} successfully!')

        self.freeze_vit = freeze_vit
        if head_type == 'softmax':
            self.init_head_weights()

        if self.freeze_vit:
            self._freeze_pretrained_and_enable_adapters()
        self._prompt_only_stage2 = False

    def freeze_adapters_for_prompt_training(self):
        """Stage 2: keep the learned adapter representation fixed.

        Only DA-VPT prompts and the classifier head remain trainable.  This is
        intentionally stricter than merely freezing pre/post modules: no
        positional/patch adaptation can drift and confound the attribution.
        """
        for param in self.parameters():
            param.requires_grad = False
        if self.transformer.raw_prompts is not None:
            for param in self.transformer.raw_prompts.parameters():
                param.requires_grad = True
        if self.transformer.prompt_pool is not None:
            for param in self.transformer.prompt_pool.parameters():
                param.requires_grad = True
        if self.transformer.prompt_gen is not None:
            for param in self.transformer.prompt_gen.parameters():
                param.requires_grad = True
        for param in self.mlp_head.parameters():
            param.requires_grad = True
        self._prompt_only_stage2 = True

    def prompt_parameters(self):
        if self.transformer.raw_prompts is None:
            return []
        return [p for p in self.transformer.raw_prompts.parameters() if p.requires_grad]

    def adapter_parameters(self):
        parameters = []
        for layer in self.transformer.layers:
            for adapter in (layer[0], layer[2]):
                parameters.extend(p for p in adapter.parameters() if p.requires_grad)
        for module in (
            self.transformer.adaptformer_adapters,
            self.transformer.convpass_pre_adapters,
            self.transformer.convpass_post_adapters,
        ):
            parameters.extend(p for p in module.parameters() if p.requires_grad)
        for parameter in (
            self.transformer.pre_dense_W,
            self.transformer.post_dense_W,
            self.transformer.pre_dense_self_logit,
            self.transformer.post_dense_self_logit,
        ):
            if parameter is not None and parameter.requires_grad:
                parameters.append(parameter)
        return parameters

    def _freeze_pretrained_and_enable_adapters(self):
        """Freeze pretrained weights and enable only adapter parameters"""
        print("Freezing pretrained ViT components...")

        trainable_params = 0
        frozen_params = 0

        # Keywords for trainable adapter components
        adapter_keywords = [
            'adapter', 'down', 'reduce', 'up', 'gate',
            'conv3d', 'channel_attn', 'spatial_attn',
            'pre_act', 'post_act',
            'dense_W',
            'pos_embed_temporal',  # Temporal PE is learnable
            'pos_adapter',         # Position adapter
            'patch_adapter',       # Patch adapter
            'visual_prompt',       # Visual prompts
            'depth_prompts', 'prompt_proj', 'depth_gate',
            'raw_prompts', 'prompt_gen', 'prompt_pool',
            'dvpt',
            'adaptformer', 'convpass',
            'depth_embed', 'depth_conv', 'channel_adapter',
        ]

        for name, param in self.named_parameters():
            param.requires_grad = False
            frozen_params += param.numel()

            if any(keyword in name for keyword in adapter_keywords):
                param.requires_grad = True
                trainable_params += param.numel()
                frozen_params -= param.numel()

            elif 'mlp_head' in name:
                param.requires_grad = True
                trainable_params += param.numel()
                frozen_params -= param.numel()

        print(f"\n{'='*60}")
        print(f"Trainable parameters: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
        print(f"Frozen parameters: {frozen_params:,} ({frozen_params/1e6:.2f}M)")
        print(f"Trainable ratio: {100*trainable_params/(trainable_params+frozen_params):.2f}%")
        print(f"{'='*60}\n")

    def init_head_weights(self):
        nn.init.xavier_uniform_(self.mlp_head.weight)
        nn.init.zeros_(self.mlp_head.bias)
        print("Initialize head weight successfully!")

    def train(self, mode=True):
        """Override train mode to ensure frozen components stay in eval mode"""
        if mode:
            super().train(mode)
            if self.freeze_vit:
                self.transformer.eval()
                self.conv_proj.eval()
                self.dropout.eval()

                self.mlp_head.train()

                # Keep adapters in train mode
                if self.pos_adapter is not None:
                    self.pos_adapter.train()
                if self.patch_adapter is not None:
                    self.patch_adapter.train()
                if self.visual_prompt is not None:
                    self.visual_prompt.train()
                if self.transformer.raw_prompts is not None:
                    self.transformer.raw_prompts.train()
                if self.transformer.prompt_pool is not None:
                    self.transformer.prompt_pool.train()
                if self.transformer.prompt_gen is not None:
                    self.transformer.prompt_gen.train()
                self.transformer.adaptformer_adapters.train()
                self.transformer.convpass_pre_adapters.train()
                self.transformer.convpass_post_adapters.train()

                for layer in self.transformer.layers:
                    if self._prompt_only_stage2:
                        layer[0].eval()   # frozen pre/channel adapter
                        layer[2].eval()   # frozen post/spatial adapter
                    else:
                        layer[0].train()  # pre_adapter
                        layer[2].train()  # post_adapter
        else:
            super().train(False)
        return self

    @staticmethod
    def _convert_huggingface_vit_state(state, depth):
        """Convert a bare Hugging Face ViT-L state dict to timm-style keys.

        The conversion only renames tensors and concatenates the separate Q/K/V
        projections in their original order. It does not alter checkpoint values.
        """
        converted = {}
        used = set()

        def take(key):
            if key not in state:
                raise RuntimeError(f"missing Hugging Face ViT checkpoint key: {key}")
            used.add(key)
            return state[key]

        converted['cls_token'] = take('embeddings.cls_token')
        converted['pos_embed'] = take('embeddings.position_embeddings')
        converted['patch_embed.proj.weight'] = take('embeddings.patch_embeddings.projection.weight')
        converted['patch_embed.proj.bias'] = take('embeddings.patch_embeddings.projection.bias')
        converted['norm.weight'] = take('layernorm.weight')
        converted['norm.bias'] = take('layernorm.bias')

        for index in range(depth):
            source = f'encoder.layer.{index}.'
            target = f'blocks.{index}.'
            for source_suffix, target_suffix in (
                ('layernorm_before.weight', 'norm1.weight'),
                ('layernorm_before.bias', 'norm1.bias'),
                ('attention.output.dense.weight', 'attn.proj.weight'),
                ('attention.output.dense.bias', 'attn.proj.bias'),
                ('layernorm_after.weight', 'norm2.weight'),
                ('layernorm_after.bias', 'norm2.bias'),
                ('intermediate.dense.weight', 'mlp.fc1.weight'),
                ('intermediate.dense.bias', 'mlp.fc1.bias'),
                ('output.dense.weight', 'mlp.fc2.weight'),
                ('output.dense.bias', 'mlp.fc2.bias'),
            ):
                converted[target + target_suffix] = take(source + source_suffix)
            for parameter in ('weight', 'bias'):
                projections = [
                    take(source + f'attention.attention.{projection}.{parameter}')
                    for projection in ('query', 'key', 'value')
                ]
                converted[target + f'attn.qkv.{parameter}'] = torch.cat(projections, dim=0)

        pooler_keys = {'pooler.dense.weight', 'pooler.dense.bias'}
        omitted = {
            key: 'Hugging Face ViT pooler is unused by the CLS-token classifier'
            for key in sorted(set(state) & pooler_keys)
        }
        unexpected = sorted(set(state) - used - pooler_keys)
        if unexpected:
            raise RuntimeError(
                "unexpected keys in bare Hugging Face ViT checkpoint: "
                f"{unexpected[:20]}"
            )
        return converted, omitted

    def load_pretrain(self, pretrain_path):
        """Load and audit a bare timm or Hugging Face ViT state dict.

        The DenseTransformer attention projection deliberately has no QKV bias,
        whereas timm ViT checkpoints do.  Those source-only biases are the one
        allowed backbone omission; every parameter represented by this backbone
        must map to a shape-compatible target tensor.  Failing here is safer
        than silently training a randomly initialized ViT.
        """
        source_dict = torch.load(pretrain_path, map_location='cpu', weights_only=True)
        if not isinstance(source_dict, Mapping):
            raise RuntimeError(
                f"pretrained checkpoint must be a bare state_dict, got {type(source_dict).__name__}"
            )
        non_tensor = [key for key, value in source_dict.items() if not isinstance(value, torch.Tensor)]
        if non_tensor:
            raise RuntimeError(
                "pretrained checkpoint must be a bare tensor state_dict; "
                f"non-tensor top-level keys={non_tensor[:10]}"
            )
        source_key_count = len(source_dict)
        source_omitted_keys = {}
        if 'patch_embed.proj.weight' in source_dict:
            jax_dict = dict(source_dict)
            checkpoint_format = 'timm_bare_state_dict'
        elif 'embeddings.patch_embeddings.projection.weight' in source_dict:
            jax_dict, source_omitted_keys = self._convert_huggingface_vit_state(
                source_dict, len(self.transformer.layers)
            )
            checkpoint_format = 'huggingface_vit_bare_state_dict'
        else:
            raise RuntimeError(
                "unrecognized ViT checkpoint key layout; expected timm "
                "patch_embed.proj.weight or Hugging Face "
                "embeddings.patch_embeddings.projection.weight"
            )

        source_shapes = {key: tuple(value.shape) for key, value in jax_dict.items()}
        required_source_shapes = {
            'patch_embed.proj.weight': (self.dim, 3, self.image_patch_size, self.image_patch_size),
            'patch_embed.proj.bias': (self.dim,),
            'pos_embed': (1, 197, self.dim),
            'cls_token': (1, 1, self.dim),
            'norm.weight': (self.dim,),
            'norm.bias': (self.dim,),
        }
        for key, expected_shape in required_source_shapes.items():
            actual_shape = source_shapes.get(key)
            if actual_shape != expected_shape:
                raise RuntimeError(
                    f"pretrained source shape mismatch for {key}: "
                    f"expected {expected_shape}, got {actual_shape}"
                )

        expected_blocks = set(range(len(self.transformer.layers)))
        actual_blocks = {
            int(key.split('.')[1]) for key in jax_dict
            if key.startswith('blocks.') and len(key.split('.')) > 1 and key.split('.')[1].isdigit()
        }
        if actual_blocks != expected_blocks:
            raise RuntimeError(
                f"pretrained block indices mismatch: expected={sorted(expected_blocks)} "
                f"got={sorted(actual_blocks)}"
            )

        for block_idx in sorted(expected_blocks):
            block_shapes = {
                f'blocks.{block_idx}.norm1.weight': (self.dim,),
                f'blocks.{block_idx}.norm1.bias': (self.dim,),
                f'blocks.{block_idx}.attn.qkv.weight': (self.dim * 3, self.dim),
                f'blocks.{block_idx}.attn.qkv.bias': (self.dim * 3,),
                f'blocks.{block_idx}.attn.proj.weight': (self.dim, self.dim),
                f'blocks.{block_idx}.attn.proj.bias': (self.dim,),
                f'blocks.{block_idx}.norm2.weight': (self.dim,),
                f'blocks.{block_idx}.norm2.bias': (self.dim,),
                f'blocks.{block_idx}.mlp.fc1.weight': (self.transformer.layers[block_idx][3].net[0].out_features, self.dim),
                f'blocks.{block_idx}.mlp.fc1.bias': (self.transformer.layers[block_idx][3].net[0].out_features,),
                f'blocks.{block_idx}.mlp.fc2.weight': (self.dim, self.transformer.layers[block_idx][3].net[0].out_features),
                f'blocks.{block_idx}.mlp.fc2.bias': (self.dim,),
            }
            for key, expected_shape in block_shapes.items():
                actual_shape = source_shapes.get(key)
                if actual_shape != expected_shape:
                    raise RuntimeError(
                        f"pretrained source shape mismatch for {key}: "
                        f"expected {expected_shape}, got {actual_shape}"
                    )

        new_dict = {}
        mapped_source_keys = {}
        omitted_source_keys = dict(source_omitted_keys)

        def add_item(source_key, target_key, value):
            if target_key in new_dict:
                raise RuntimeError(f"duplicate pretrained mapping to {target_key}")
            new_dict[target_key] = value
            mapped_source_keys[target_key] = source_key

        def resize_pos_embed(posemb, new_h, new_w):
            """Resize 2D positional embedding to new spatial dimensions"""
            cls_tok = posemb[:, :1]
            grid_tok = posemb[:, 1:]

            old_size = int(grid_tok.shape[1] ** 0.5)
            grid_tok = grid_tok.reshape(1, old_size, old_size, -1).permute(0, 3, 1, 2)

            grid_tok = F.interpolate(
                grid_tok, size=(new_h, new_w),
                mode='bicubic', align_corners=False
            )
            grid_tok = grid_tok.permute(0, 2, 3, 1).reshape(1, new_h * new_w, -1)
            return cls_tok, grid_tok

        def interpolate_pos_embedding_3d(pre_pos_embed):
            """Original 3D interpolation method"""
            cls_token, pretrained_pos_embed = pre_pos_embed[:, :1, :], pre_pos_embed[:, 1:, :]
            old_num_patches = int(pretrained_pos_embed.shape[1] ** 0.5)
            pretrained_pos_embed = pretrained_pos_embed.reshape(1, old_num_patches, old_num_patches, -1).permute(0, 3, 1, 2)
            pretrained_pos_embed = pretrained_pos_embed.unsqueeze(2)
            new_size = round(self.num_patches ** (1/3))
            pretrained_pos_embed = F.interpolate(
                pretrained_pos_embed,
                size=(new_size, new_size, new_size),
                mode='trilinear',
                align_corners=False
            )
            pretrained_pos_embed = pretrained_pos_embed.permute(0, 2, 3, 4, 1).reshape(1, new_size*new_size*new_size, -1)
            return torch.cat([cls_token, pretrained_pos_embed], dim=1)

        def smart_kernel_inflation(patch_emb_weight, depth):
            """
            Center-weighted Gaussian inflation instead of uniform replication.

            Args:
                patch_emb_weight: (out_channels, in_channels, H, W) - 2D conv weight
                depth: target depth dimension

            Returns:
                kernel_3d: (out_channels, 1, depth, H, W) - 3D conv weight
            """
            # Match either the legacy notebook (sum) or v4 loader (mean).
            if self.patch_rgb_reduce == 'sum':
                patch_emb_weight = patch_emb_weight.sum(dim=1, keepdim=True)
            else:
                patch_emb_weight = patch_emb_weight.mean(dim=1, keepdim=True)

            out_channels = patch_emb_weight.shape[0]  # 768
            H, W = patch_emb_weight.shape[2], patch_emb_weight.shape[3]  # 16, 16

            # Initialize 3D kernel
            kernel_3d = torch.zeros(
                out_channels, 1, depth, H, W,
                dtype=patch_emb_weight.dtype,
                device=patch_emb_weight.device
            )

            # Gaussian-like distribution along depth (center-weighted)
            center = (depth - 1) / 2.0
            sigma = max(depth / 4.0, 1.0)  # Avoid division by zero

            total_weight = 0.0
            weights = []

            # Calculate Gaussian weights
            for d in range(depth):
                w = math.exp(-0.5 * ((d - center) / sigma) ** 2)
                weights.append(w)
                total_weight += w

            # Normalize weights and apply
            for d in range(depth):
                normalized_weight = weights[d] / total_weight
                # patch_emb_weight has shape (out_channels, 1, H, W)
                # kernel_3d[:, :, d, :, :] expects (out_channels, 1, H, W)
                kernel_3d[:, :, d, :, :] = patch_emb_weight * normalized_weight

            return kernel_3d

        def mean_kernel_replicate(patch_emb_weight, depth):
            """Original: mean + replicate"""
            if self.patch_rgb_reduce == 'sum':
                patch_emb_weight = patch_emb_weight.sum(dim=1, keepdim=True)
            else:
                patch_emb_weight = patch_emb_weight.mean(dim=1, keepdim=True)
            return patch_emb_weight.unsqueeze(2).repeat(1, 1, depth, 1, 1) / depth

        for key, value in jax_dict.items():
            if key == 'cls_token':
                add_item(key, key, value)
            elif 'norm1' in key:
                add_item(key, key.replace('blocks', 'transformer.layers').replace('norm1', '1.norm'), value)
            elif 'attn.qkv' in key:
                if key.endswith('.weight'):
                    add_item(key, key.replace('blocks', 'transformer.layers').replace('attn.qkv', '1.to_qkv'), value)
                elif key.endswith('.bias'):
                    omitted_source_keys[key] = 'DenseTransformer Attention.to_qkv has bias=False'
                else:
                    raise RuntimeError(f"unsupported QKV checkpoint key: {key}")
            elif 'attn.proj' in key:
                add_item(key, key.replace('blocks', 'transformer.layers').replace('attn.proj', '1.to_out.0'), value)
            elif 'norm2' in key:
                add_item(key, key.replace('blocks', 'transformer.layers').replace('norm2', '3.norm'), value)
            elif 'mlp.fc1' in key:
                add_item(key, key.replace('blocks', 'transformer.layers').replace('mlp.fc1', '3.net.0'), value)
            elif 'mlp.fc2' in key:
                add_item(key, key.replace('blocks', 'transformer.layers').replace('mlp.fc2', '3.net.3'), value)
            elif 'patch_embed.proj.weight' in key:
                d_kernel = self.conv_proj[0].kernel_size[0]
                if self.patch_embed_strategy == 'center_weighted':
                    weight_3d = smart_kernel_inflation(value, d_kernel)
                else:  # 'replicate' or 'adapted'
                    weight_3d = mean_kernel_replicate(value, d_kernel)
                add_item(key, 'conv_proj.0.weight', weight_3d)
            elif 'patch_embed.proj.bias' in key:
                add_item(key, 'conv_proj.0.bias', value)
            elif key == 'pos_embed':
                if self.pos_embed_strategy == 'original':
                    add_item(key, 'pos_embedding', interpolate_pos_embedding_3d(value))
                else:  # 'decomposed' or 'decomposed_adapted'
                    h = self.image_size // self.image_patch_size
                    w = h
                    cls_tok, spatial_grid = resize_pos_embed(value, h, w)
                    add_item(key, 'pos_embed_spatial', spatial_grid)
                    # ``cls_token`` is intentionally sourced from pos_embed for
                    # decomposed positional embeddings, replacing the source
                    # cls token mapping above.
                    new_dict['cls_token'] = cls_tok
                    mapped_source_keys['cls_token'] = key
                    # pos_embed_temporal is initialized to zeros (learnable)
            elif key == 'norm.weight':
                add_item(key, 'transformer.norm.weight', value)
            elif key == 'norm.bias':
                add_item(key, 'transformer.norm.bias', value)
            elif key.startswith('head.'):
                # ImageNet classifier dimensions are unrelated to the KL
                # five-way head and are never part of the frozen backbone.
                omitted_source_keys[key] = 'source ImageNet classifier is intentionally replaced by the KL head'
            else:
                raise RuntimeError(f"unmapped pretrained checkpoint key: {key}")

        incompatible = self.load_state_dict(new_dict, strict=False)

        required_targets = {
            'cls_token', 'conv_proj.0.weight', 'conv_proj.0.bias',
            'transformer.norm.weight', 'transformer.norm.bias',
        }
        if self.pos_embed_strategy == 'original':
            required_targets.add('pos_embedding')
        else:
            required_targets.add('pos_embed_spatial')
        for block_idx in sorted(expected_blocks):
            required_targets.update({
                f'transformer.layers.{block_idx}.1.norm.weight',
                f'transformer.layers.{block_idx}.1.norm.bias',
                f'transformer.layers.{block_idx}.1.to_qkv.weight',
                f'transformer.layers.{block_idx}.1.to_out.0.weight',
                f'transformer.layers.{block_idx}.1.to_out.0.bias',
                f'transformer.layers.{block_idx}.3.norm.weight',
                f'transformer.layers.{block_idx}.3.norm.bias',
                f'transformer.layers.{block_idx}.3.net.0.weight',
                f'transformer.layers.{block_idx}.3.net.0.bias',
                f'transformer.layers.{block_idx}.3.net.3.weight',
                f'transformer.layers.{block_idx}.3.net.3.bias',
            })
        missing_required = sorted(required_targets - set(mapped_source_keys))
        missing_backbone = sorted(set(incompatible.missing_keys) & required_targets)
        if missing_required or missing_backbone or incompatible.unexpected_keys:
            raise RuntimeError(
                "incomplete pretrained backbone load: "
                f"missing_mappings={missing_required[:10]} "
                f"missing_backbone={missing_backbone[:10]} "
                f"unexpected={incompatible.unexpected_keys[:10]}"
            )

        self.pretrain_load_audit = {
            'checkpoint_format': checkpoint_format,
            'source_key_count': source_key_count,
            'converted_state_key_count': len(jax_dict),
            'mapped_source_key_count': len(mapped_source_keys),
            'loaded_target_key_count': len(mapped_source_keys),
            'required_backbone_target_key_count': len(required_targets),
            'required_backbone_target_keys_loaded': len(required_targets),
            'source_shapes': {
                'patch_embed.proj.weight': source_shapes['patch_embed.proj.weight'],
                'pos_embed': source_shapes['pos_embed'],
                'block_count': len(actual_blocks),
            },
            'omitted_source_keys': omitted_source_keys,
            'missing_keys': list(incompatible.missing_keys),
            'missing_keys_explanation': (
                'These are DenseTransformer-only adapter tensors, semantic buffers, '
                'and the 5-way classifier head. They do not exist in the 2D ImageNet '
                'ViT checkpoint; no represented frozen-backbone target key is missing.'
            ),
            'unexpected_keys': list(incompatible.unexpected_keys),
            'unexpected_keys_explanation': (
                'An empty list is required. Any unexpected target key is treated as '
                'an incomplete pretrained-backbone load and raises before training.'
            ),
            'backbone_random_fallback': False,
            'patch_embed_strategy': self.patch_embed_strategy,
            'patch_rgb_reduce': self.patch_rgb_reduce,
        }

        # Initialize temporal embedding to zeros
        if hasattr(self, 'pos_embed_temporal') and self.pos_embed_temporal is not None:
            nn.init.zeros_(self.pos_embed_temporal)
            print("Initialized pos_embed_temporal to zeros")

    def forward(self, img):
        x = self.conv_proj(img)
        x = x.flatten(2).transpose(1, 2)
        b, n, _ = x.shape

        D, H, W = self.patch_size

        # Apply patch embedding adapter if enabled
        if self.patch_adapter is not None:
            x = self.patch_adapter(x, self.patch_size)

        # Apply visual prompts if enabled
        if self.visual_prompt is not None:
            x = self.visual_prompt(x)
            n = x.shape[1]  # Updated sequence length

        # Positional embedding (strategy-dependent)
        if self.pos_embed_strategy == 'original':
            cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=b)
            x = torch.cat((cls_tokens, x), dim=1)
            x += self.pos_embedding[:, :(n + 1)]
        else:  # 'decomposed' or 'decomposed_adapted'
            # Handle visual prompts in positional embedding
            if self.visual_prompt is not None:
                # Prompts are at the beginning, then patches
                prompt_tokens = x[:, :self.num_prompt_tokens]
                patch_tokens = x[:, self.num_prompt_tokens:]
            else:
                prompt_tokens = None
                patch_tokens = x

            # Reshape patches for decomposed positional embedding
            patch_tokens = rearrange(patch_tokens, 'b (d h w) c -> b d (h w) c', d=D, h=H, w=W)

            # Add spatial PE (broadcast over depth)
            patch_tokens = patch_tokens + self.pos_embed_spatial

            # Add temporal PE (broadcast over spatial)
            temp_pe = rearrange(self.pos_embed_temporal, '1 d c -> 1 d 1 c')
            patch_tokens = patch_tokens + temp_pe

            patch_tokens = rearrange(patch_tokens, 'b d hw c -> b (d hw) c')

            # Apply position adapter if enabled
            if self.pos_adapter is not None:
                # Create full positional embedding for adapter
                # Note: adapter expects (1, N+1, dim) format
                dummy_cls = torch.zeros(1, 1, self.dim, device=patch_tokens.device)
                full_pos = torch.cat([dummy_cls, patch_tokens.mean(0, keepdim=True)], dim=1)
                adapted_pos = self.pos_adapter(full_pos, self.patch_size)
                # Apply only the patch portion of adapted positional info
                patch_tokens = patch_tokens + adapted_pos[:, 1:] * 0.1  # Scale factor

            # Reconstruct sequence
            if prompt_tokens is not None:
                x = torch.cat([prompt_tokens, patch_tokens], dim=1)
            else:
                x = patch_tokens

            # Add CLS token
            cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=b)
            x = torch.cat((cls_tokens, x), dim=1)

        x = self.dropout(x)
        transformed = self.transformer(x)
        if self.transformer.prompt_mode == 'dvpt':
            x, dvpt_prompts = transformed
        else:
            x = transformed
        self._last_cls = x[:, 0].detach()

        if self.last_prompt_to_head:
            final_prompt_output = self.transformer.last_prompt_output
            if final_prompt_output is None:
                raise RuntimeError('last_prompt_to_head requires final deep prompt outputs')
            final_prompt_output = self.transformer.norm(final_prompt_output)
            x = torch.cat([x[:, 0], final_prompt_output.flatten(1)], dim=1)
        elif self.transformer.prompt_mode == 'dvpt':
            x = torch.cat([dvpt_prompts, x[:, :1]], dim=1).mean(dim=1)
        else:
            x = x.mean(dim=1) if self.pool == 'mean' else x[:, 0]
        x = self.to_latent(x)

        return self.mlp_head(x)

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
        if not self.use_prompt_ml:
            return
        if not bool((self._semantic_count > 0).all()):
            return
        representations = self._semantic_sum / self._semantic_count.unsqueeze(1)
        self.transformer.update_prompt_mapping(representations)

    def ml_loss(self, labels):
        return self.transformer.ml_loss(labels)

    def ml_loss_components(self, labels):
        return self.transformer.ml_loss_components(labels)

    def get_model_summary(self) -> dict:
        """Get comprehensive model summary for ablation study logging"""
        adapter_stats = self.transformer.get_adapter_stats()

        return {
            'model_config': {
                'image_size': self.image_size,
                'frames': self.frames,
                'num_patches': self.num_patches,
                'freeze_vit': self.freeze_vit,
            },
            'adapter_stats': adapter_stats,
            'adaptation_strategies': {
                'pos_embed_strategy': self.pos_embed_strategy,
                'patch_embed_strategy': self.patch_embed_strategy,
                'patch_rgb_reduce': self.patch_rgb_reduce,
                'visual_prompt_strategy': self.visual_prompt_strategy,
            }
        }


# ============== build_model cho khung baseline chung ==============
#
# Notebook chốt cấu hình bằng `config = run_ablation_study(ablation_id=11)` (=> combo bất đối xứng
# thứ 3: adapter_mode='conv_only', pre_adapter_mode='conv_channel', post_adapter_mode='conv_spatial')
# rồi `create_model(config)` với pos_embed_strategy='original', patch_embed_strategy='center_weighted',
# visual_prompt_strategy='none'. Tất cả giá trị đó là DEFAULT ở đây, có thể override qua cfg.model_kwargs.

# Giá trị thật notebook (create_model). Smoke test truyền model_kwargs nhỏ (image_size/frames) để
# dựng ViT không gian nhỏ cho nhanh, vẫn giữ dim=768/depth=12.
_DEFAULTS = dict(
    image_size=160,
    image_patch_size=16,
    frames=120,
    frame_patch_size=12,
    dim=768,
    depth=12,
    heads=12,
    mlp_dim=3072,
    pool='cls',
    channels=1,
    dim_head=64,
    dropout=0.1,
    emb_dropout=0.1,
    freeze_vit=True,
    # Adapter configs
    conv_dim=16,
    window=12,
    dropout_adapter=0.3,
    adapter_mode='conv_only',
    pre_adapter_mode='conv_channel',
    post_adapter_mode='conv_spatial',
    channel_reduction_ratio=2,
    spatial_kernel_size=7,
    use_pre_activation=True,
    use_post_activation=False,
    dense_mix='concat',
    dense_token_scope='all',
    down_style='legacy_two_stage',
    conv_style='single',
    activation_style='legacy',
    bus_tap='post_dropout',
    dense_weight_init='legacy_uniform',
    dense_history_init_mass=0.2,
    dense_history_decay=0.8,
    # 2D->3D adaptation strategies
    pos_embed_strategy='original',
    patch_embed_strategy='center_weighted',
    patch_rgb_reduce='sum',
    visual_prompt_strategy='none',
    num_visual_prompts=10,
    pos_adapter_reduction=8,
    patch_adapter_reduction=4,
    prompt_mode='none',
    num_prompts=5,
    guided_prompts=None,
    use_prompt_ml=False,
    ml_beta=0.05,
    ml_lambda=0.05,
    ml_margin=0.1,
    ml_alpha=32.0,
    ml_pool='tokens',
    ml_layers='last1',
    task_grad_to_prompt=True,
    last_prompt_to_head=False,
    dvpt_num_prompts=50,
    dvpt_latent_dim=20,
    peft_mode='none',
    adaptformer_down_dim=64,
    convpass_dim=16,
    head_type='softmax',
)


def build_model(cfg):
    """Dựng UnifiedVisionTransformer (ViT-B 3D + Unified Dense Adapter, PEFT freeze_vit).

    - num_classes  <- cfg.num_classes
    - pretrain_path <- cfg.pretrained_path (ViT-B in21k; None thì train from scratch)
    - hyperparam khác <- cfg.model_kwargs (default = giá trị thật notebook trong _DEFAULTS).
    """
    mk = dict(_DEFAULTS)
    mk.update(cfg.model_kwargs or {})

    full_finetune = bool(mk.get('full_finetune', False))
    if full_finetune:
        expected = {'dim': 1024, 'depth': 24, 'heads': 16, 'mlp_dim': 4096, 'dim_head': 64}
        actual = {key: mk[key] for key in expected}
        if actual != expected:
            raise ValueError(f'ImageNet ViT-L full fine-tuning requires {expected}, got {actual}')
        if (mk['adapter_mode'] != 'identity' or mk['pre_adapter_mode'] != 'identity'
                or mk['post_adapter_mode'] != 'identity' or int(mk['window']) != 0
                or mk['prompt_mode'] != 'none' or mk['visual_prompt_strategy'] != 'none'
                or bool(mk['use_prompt_ml']) or mk['head_type'] != 'softmax'
                or mk['pos_embed_strategy'] != 'original'
                or mk['patch_embed_strategy'] != 'center_weighted'
                or mk['patch_rgb_reduce'] != 'sum' or mk['pool'] != 'cls'
                or mk['peft_mode'] != 'none'):
            raise ValueError(
                'ImageNet ViT-L full fine-tuning requires identity adapters, window=0, '
                'center-weighted patch inflation, original positional embeddings, '
                'no prompts/ML guidance, and a CLS softmax head'
            )
        mk['freeze_vit'] = False

    model = UnifiedVisionTransformer(
        image_size=mk['image_size'],
        image_patch_size=mk['image_patch_size'],
        frames=mk['frames'],
        frame_patch_size=mk['frame_patch_size'],
        num_classes=cfg.num_classes,
        dim=mk['dim'],
        depth=mk['depth'],
        heads=mk['heads'],
        mlp_dim=mk['mlp_dim'],
        pool=mk['pool'],
        channels=mk['channels'],
        dim_head=mk['dim_head'],
        dropout=mk['dropout'],
        emb_dropout=mk['emb_dropout'],
        pretrain_path=cfg.pretrained_path,
        freeze_vit=mk['freeze_vit'],
        conv_dim=mk['conv_dim'],
        window=mk['window'],
        dropout_adapter=mk['dropout_adapter'],
        adapter_mode=mk['adapter_mode'],
        pre_adapter_mode=mk['pre_adapter_mode'],
        post_adapter_mode=mk['post_adapter_mode'],
        channel_reduction_ratio=mk['channel_reduction_ratio'],
        spatial_kernel_size=mk['spatial_kernel_size'],
        use_pre_activation=mk['use_pre_activation'],
        use_post_activation=mk['use_post_activation'],
        dense_mix=mk['dense_mix'],
        dense_token_scope=mk['dense_token_scope'],
        down_style=mk['down_style'],
        conv_style=mk['conv_style'],
        activation_style=mk['activation_style'],
        bus_tap=mk['bus_tap'],
        dense_weight_init=mk['dense_weight_init'],
        dense_history_init_mass=mk['dense_history_init_mass'],
        dense_history_decay=mk['dense_history_decay'],
        pos_embed_strategy=mk['pos_embed_strategy'],
        patch_embed_strategy=mk['patch_embed_strategy'],
        patch_rgb_reduce=mk['patch_rgb_reduce'],
        visual_prompt_strategy=mk['visual_prompt_strategy'],
        num_visual_prompts=mk['num_visual_prompts'],
        pos_adapter_reduction=mk['pos_adapter_reduction'],
        patch_adapter_reduction=mk['patch_adapter_reduction'],
        prompt_mode=mk['prompt_mode'],
        num_prompts=mk['num_prompts'],
        guided_prompts=mk['guided_prompts'],
        use_prompt_ml=mk['use_prompt_ml'],
        ml_beta=mk['ml_beta'],
        ml_lambda=mk['ml_lambda'],
        ml_margin=mk['ml_margin'],
        ml_alpha=mk['ml_alpha'],
        ml_pool=mk['ml_pool'],
        ml_layers=mk['ml_layers'],
        task_grad_to_prompt=mk['task_grad_to_prompt'],
        last_prompt_to_head=mk['last_prompt_to_head'],
        dvpt_num_prompts=mk['dvpt_num_prompts'],
        dvpt_latent_dim=mk['dvpt_latent_dim'],
            peft_mode=mk['peft_mode'],
            adaptformer_down_dim=mk['adaptformer_down_dim'],
            convpass_dim=mk['convpass_dim'],
        head_type=mk['head_type'],
    )
    if mk['head_type'] in {'coral', 'corn'}:
        # New ordinal-head PEFT runs do not duplicate the frozen ViT-B in every
        # checkpoint; it is rebuilt from pretrained_path before state loading.
        model.checkpoint_trainable_only = True
    model.full_finetune = full_finetune
    if full_finetune:
        for parameter in model.parameters():
            parameter.requires_grad = True
        model.checkpoint_trainable_only = False
    return model

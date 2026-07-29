"""EviKo V3 — "Ours (Old)": ViT-B 3D frozen + Unified **Dense** Conv Adapter (CONCAT-window).

Trích NGUYÊN VĂN phần model từ code/EviKo_V3.ipynb (UnifiedVisionTransformer + Unified
Dense Adapter). Đây là tiền thân của eviko_conv v4: khác biệt chính là adapter ở đây dùng
**dense connections kiểu CONCAT window** (window=12) — mỗi adapter nối các adapter output
trước đó (`torch.cat`) làm đầu vào down-projection, thay vì weighted_sum như v4.

Cấu hình mặc định = notebook `create_model(ablation_id=11)`:
  - freeze_vit=True (chỉ train adapter + mlp_head)
  - adapter_mode='conv_only', pre='conv_channel', post='conv_spatial'
  - conv_dim=16, window=12, dropout_adapter=0.3
  - pos_embed_strategy='original', patch_embed_strategy='replicate', visual_prompt='none'

ViT base inflate từ trọng số ImageNet-21k 2D->3D (mean/replicate kernel + trilinear pos).
Self-contained: không import chéo folder khác.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn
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

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


# ============== 2D→3D Adaptation Modules ==============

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
    ):
        super().__init__()

        assert mode in self.VALID_MODES, f"Invalid mode: {mode}. Choose from {self.VALID_MODES}"
        assert window_size >= 0, f"window_size must be >= 0, got {window_size}"

        self.D = D
        self.conv_dim = conv_dim
        self.window = window_size
        self.mode = mode
        self.patch_size = patch_size
        self.use_pre_activation = use_pre_activation
        self.use_post_activation = use_post_activation

        # ===== Down Projection =====
        # Adapt input dimension based on whether dense connections are used
        self.use_dense_connections = window_size > 0
        self.mid_dim = conv_dim * 2

        if self.use_dense_connections:
            input_dim = D + self.window * conv_dim
        else:
            input_dim = D  # No previous adapter outputs

        self.down = nn.Linear(input_dim, self.mid_dim)
        self.down_act = QuickGELU()

        self.reduce_to_conv = nn.Linear(self.mid_dim, conv_dim)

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
            self.conv3d = nn.Conv3d(
                conv_dim, conv_dim,
                kernel_size=conv_kernel_size,
                padding=padding
            )
            nn.init.xavier_uniform_(self.conv3d.weight)
            if self.conv3d.bias is not None:
                nn.init.zeros_(self.conv3d.bias)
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
        nn.init.xavier_uniform_(self.reduce_to_conv.weight)
        nn.init.zeros_(self.reduce_to_conv.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def _prepare_prev_adapters(self, x_norm: torch.Tensor, prev_as: list, B: int, N: int) -> torch.Tensor:
        """Prepare previous adapter outputs with padding if necessary"""
        if not self.use_dense_connections:
            return None  # No dense connections

        if len(prev_as) == 0:
            return x_norm.new_zeros(B, N, self.window * self.conv_dim)

        use = prev_as[-self.window:]
        if len(use) < self.window:
            pad_n = self.window - len(use)
            pad = [x_norm.new_zeros(B, N, self.conv_dim)] * pad_n
            use = pad + use

        return torch.cat(use, dim=-1)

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
        if self.use_pre_activation and hasattr(self, 'pre_act'):
            x = self.pre_act(x)

        if self.mode == 'conv_only':
            x = self.conv3d(x)
        elif self.mode == 'channel_only':
            x = self.channel_attn(x)
        elif self.mode == 'spatial_only':
            x = self.spatial_attn(x)
        elif self.mode == 'conv_channel':
            x = self.conv3d(x)
            if self.use_pre_activation and hasattr(self, 'pre_act'):
                x = self.pre_act(x)
            x = self.channel_attn(x)
        elif self.mode == 'conv_spatial':
            x = self.conv3d(x)
            if self.use_pre_activation and hasattr(self, 'pre_act'):
                x = self.pre_act(x)
            x = self.spatial_attn(x)
        elif self.mode in ['channel_spatial', 'cbam_only']:
            x = self.channel_attn(x)
            x = self.spatial_attn(x)
        elif self.mode in ['conv_channel_spatial', 'conv_cbam']:
            x = self.conv3d(x)
            if self.use_pre_activation and hasattr(self, 'pre_act'):
                x = self.pre_act(x)
            x = self.channel_attn(x)
            x = self.spatial_attn(x)

        if self.use_post_activation and hasattr(self, 'post_act'):
            x = self.post_act(x)

        return x

    def forward(self, x_norm: torch.Tensor, prev_as: list) -> tuple:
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
        if self.use_dense_connections:
            prev = self._prepare_prev_adapters(x_norm, prev_as, B, N)
            cat = torch.cat([x_norm, prev], dim=-1)
        else:
            cat = x_norm

        # 2. Down-project
        down = self.down_act(self.down(cat))

        # 3. Reduce to conv_dim
        reduced = self.reduce_to_conv(down)

        # 4. Reshape to 3D for spatial operations
        cls, patches = self._reshape_to_3d(reduced, B)

        # 5. Apply transformation
        patches_transformed = self._apply_transformation(patches)
        cls_transformed = self._apply_transformation(cls)

        # 6. Reshape back to sequence
        a_l = self._reshape_to_sequence(cls_transformed, patches_transformed, B)
        a_l = self.dropout(a_l)

        # 7. Up-project for residual connection
        up = self.up(a_l)

        # Return None for a_l if not using dense connections (for memory efficiency)
        if not self.use_dense_connections:
            return None, up

        return a_l, up

    def get_config(self) -> dict:
        return {
            'mode': self.mode,
            'D': self.D,
            'conv_dim': self.conv_dim,
            'window_size': self.window,
            'use_dense_connections': self.use_dense_connections,
            'uses_conv': self._uses_conv(),
            'uses_channel_attention': self._uses_channel_attention(),
            'uses_spatial_attention': self._uses_spatial_attention(),
        }

    def count_parameters(self) -> dict:
        counts = {}
        counts['down_proj'] = sum(p.numel() for p in [self.down.weight, self.down.bias])
        counts['reduce'] = sum(p.numel() for p in [self.reduce_to_conv.weight, self.reduce_to_conv.bias])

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
    ):
        super().__init__()

        # Validate window size
        assert window >= 0, f"window must be >= 0, got {window}"
        assert window <= depth, f"window ({window}) must be <= depth ({depth})"

        self.depth = depth
        self.window = window
        self.use_dense_connections = window > 0

        pre_mode = pre_adapter_mode if pre_adapter_mode is not None else adapter_mode
        post_mode = post_adapter_mode if post_adapter_mode is not None else adapter_mode

        self.layers = nn.ModuleList([])

        for _ in range(depth):
            pre_adapter = UnifiedDenseAdapter(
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
            )

            post_adapter = UnifiedDenseAdapter(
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
            )

            attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
            ff = FeedForward(dim, mlp_dim, dropout=dropout)

            self.layers.append(nn.ModuleList([pre_adapter, attn, post_adapter, ff]))

        self.norm = nn.LayerNorm(dim)

        self.adapter_config = {
            'pre_adapter_mode': pre_mode,
            'post_adapter_mode': post_mode,
            'conv_dim': conv_dim,
            'window': window,
            'use_dense_connections': self.use_dense_connections,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prev_pre = [] if self.use_dense_connections else None
        prev_post = [] if self.use_dense_connections else None

        for pre_ad, attn, post_ad, ff in self.layers:
            # Pre-adapter branch
            x_norm = attn.norm(x)
            a_pre, up_pre = pre_ad(x_norm, prev_pre if self.use_dense_connections else [])

            if self.use_dense_connections and a_pre is not None:
                prev_pre.append(a_pre)

            # Attention
            attn_out = attn(x)
            x = x + attn_out + up_pre

            # Post-adapter branch
            x_norm2 = ff.norm(x)
            a_post, up_post = post_ad(x_norm2, prev_post if self.use_dense_connections else [])

            if self.use_dense_connections and a_post is not None:
                prev_post.append(a_post)

            # FFN
            ff_out = ff(x)
            x = x + ff_out + up_post

            # Memory management
            if self.use_dense_connections:
                if len(prev_pre) > self.window:
                    prev_pre = prev_pre[-self.window:]
                if len(prev_post) > self.window:
                    prev_post = prev_post[-self.window:]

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
        # 2D→3D Adaptation Strategy Switches
        pos_embed_strategy='decomposed',      # 'original', 'decomposed', 'decomposed_adapted'
        patch_embed_strategy='center_weighted',  # 'replicate', 'center_weighted', 'adapted'
        visual_prompt_strategy='none',        # 'none', 'depth', 'full'
        num_visual_prompts=10,
        pos_adapter_reduction=8,
        patch_adapter_reduction=4,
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
        )

        self.pool = pool
        self.to_latent = nn.Identity()
        self.mlp_head = nn.Linear(dim, num_classes)

        if pretrain_path is not None:
            self.load_pretrain(pretrain_path)
            print(f'Load pretrained {pretrain_path} successfully!')

        self.freeze_vit = freeze_vit
        self.init_head_weights()

        if self.freeze_vit:
            self._freeze_pretrained_and_enable_adapters()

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
            'pos_embed_temporal',  # Temporal PE is learnable
            'pos_adapter',         # Position adapter
            'patch_adapter',       # Patch adapter
            'visual_prompt',       # Visual prompts
            'depth_prompts', 'prompt_proj', 'depth_gate',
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

                for layer in self.transformer.layers:
                    layer[0].train()  # pre_adapter
                    layer[2].train()  # post_adapter
        else:
            super().train(False)

    def load_pretrain(self, pretrain_path):
        """Load pretrained weights with strategy-aware loading"""
        jax_dict = torch.load(pretrain_path, map_location='cpu')
        new_dict = {}

        def add_item(key, value):
            key = key.replace('blocks', 'transformer.layers')
            new_dict[key] = value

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
            new_size = round(self.num_patches ** (1 / 3))
            pretrained_pos_embed = F.interpolate(
                pretrained_pos_embed,
                size=(new_size, new_size, new_size),
                mode='trilinear',
                align_corners=False
            )
            pretrained_pos_embed = pretrained_pos_embed.permute(0, 2, 3, 4, 1).reshape(1, new_size * new_size * new_size, -1)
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
            # Sum RGB channels -> grayscale: (out_channels, 1, H, W)
            patch_emb_weight = patch_emb_weight.sum(dim=1, keepdim=True)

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
            patch_emb_weight = patch_emb_weight.sum(dim=1, keepdim=True)
            return patch_emb_weight.unsqueeze(2).repeat(1, 1, depth, 1, 1) / depth

        for key, value in jax_dict.items():
            if key == 'cls_token':
                new_dict[key] = value
            elif 'norm1' in key:
                add_item(key.replace('norm1', '1.norm'), value)
            elif 'attn.qkv' in key:
                add_item(key.replace('attn.qkv', '1.to_qkv'), value)
            elif 'attn.proj' in key:
                add_item(key.replace('attn.proj', '1.to_out.0'), value)
            elif 'norm2' in key:
                add_item(key.replace('norm2', '3.norm'), value)
            elif 'mlp.fc1' in key:
                add_item(key.replace('mlp.fc1', '3.net.0'), value)
            elif 'mlp.fc2' in key:
                add_item(key.replace('mlp.fc2', '3.net.3'), value)
            elif 'patch_embed.proj.weight' in key:
                d_kernel = self.conv_proj[0].kernel_size[0]
                if self.patch_embed_strategy == 'center_weighted':
                    weight_3d = smart_kernel_inflation(value, d_kernel)
                else:  # 'replicate' or 'adapted'
                    weight_3d = mean_kernel_replicate(value, d_kernel)
                new_dict['conv_proj.0.weight'] = weight_3d
            elif 'patch_embed.proj.bias' in key:
                new_dict['conv_proj.0.bias'] = value
            elif key == 'pos_embed':
                if self.pos_embed_strategy == 'original':
                    new_dict['pos_embedding'] = interpolate_pos_embedding_3d(value)
                else:  # 'decomposed' or 'decomposed_adapted'
                    h = self.image_size // self.image_patch_size
                    w = h
                    cls_tok, spatial_grid = resize_pos_embed(value, h, w)
                    new_dict['pos_embed_spatial'] = spatial_grid
                    new_dict['cls_token'] = cls_tok
                    # pos_embed_temporal is initialized to zeros (learnable)
            elif key == 'norm.weight':
                add_item('transformer.norm.weight', value)
            elif key == 'norm.bias':
                add_item('transformer.norm.bias', value)

        self.load_state_dict(new_dict, strict=False)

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
        x = self.transformer(x)

        x = x.mean(dim=1) if self.pool == 'mean' else x[:, 0]
        x = self.to_latent(x)

        return self.mlp_head(x)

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
                'visual_prompt_strategy': self.visual_prompt_strategy,
            }
        }


# ============== build_model ==============

def build_model(cfg):
    """EviKo V3 "Ours (Old)": ViT-B 3D frozen + Unified Dense Conv Adapter (CONCAT window).

    Cấu hình mặc định KHỚP notebook create_model(ablation_id=11):
      adapter_mode='conv_only', pre='conv_channel', post='conv_spatial',
      conv_dim=16, window=12, dropout_adapter=0.3,
      pos_embed='original', patch_embed='replicate', visual_prompt='none', freeze_vit=True.

    Hyperparam đọc từ cfg.model_kwargs (default = giá trị notebook).
    num_classes <- cfg.num_classes; weight ViT <- cfg.pretrained_path.
    """
    mk = cfg.model_kwargs
    return UnifiedVisionTransformer(
        image_size=mk.get("image_size", 160),
        image_patch_size=mk.get("image_patch_size", 16),
        frames=mk.get("frames", 120),
        frame_patch_size=mk.get("frame_patch_size", 12),
        depth=mk.get("depth", 12), heads=mk.get("heads", 12),
        dim=mk.get("dim", 768), mlp_dim=mk.get("mlp_dim", 3072),
        dropout=mk.get("dropout", 0.1), emb_dropout=mk.get("emb_dropout", 0.1),
        channels=1, num_classes=cfg.num_classes, pool="cls",
        freeze_vit=True,
        # Adapter (Dense CONCAT window)
        conv_dim=mk.get("conv_dim", 16),
        window=mk.get("window", 12),
        dropout_adapter=mk.get("dropout_adapter", 0.3),
        adapter_mode=mk.get("adapter_mode", "conv_only"),
        pre_adapter_mode=mk.get("pre_adapter_mode", "conv_channel"),
        post_adapter_mode=mk.get("post_adapter_mode", "conv_spatial"),
        channel_reduction_ratio=mk.get("channel_reduction_ratio", 2),
        spatial_kernel_size=mk.get("spatial_kernel_size", 7),
        use_pre_activation=mk.get("use_pre_activation", True),
        use_post_activation=mk.get("use_post_activation", False),
        # 2D->3D strategies (notebook default cho v3 "Old")
        pos_embed_strategy=mk.get("pos_embed_strategy", "original"),
        patch_embed_strategy=mk.get("patch_embed_strategy", "replicate"),
        visual_prompt_strategy=mk.get("visual_prompt_strategy", "none"),
        num_visual_prompts=mk.get("num_visual_prompts", 10),
        pos_adapter_reduction=mk.get("pos_adapter_reduction", 8),
        patch_adapter_reduction=mk.get("patch_adapter_reduction", 4),
        pretrain_path=cfg.pretrained_path)

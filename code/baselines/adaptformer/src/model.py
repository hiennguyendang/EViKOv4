"""AdaptFormer 3D (PEFT) — trích nguyên văn từ code/adaptformer.ipynb.

Kiến trúc = ViT-B 3D base (inflate in21k 2D->3D) + chèn 1 Adapter song song vào
mỗi block Transformer (giữa Attention và FeedForward). Khi `freeze_vit=True`:
đóng băng toàn bộ backbone pretrained, CHỈ mở khoá các param 'adapter' + 'mlp_head'.

Self-contained: copy luôn class ViT base (Attention/FeedForward/Transformer/
VisionTransformer) để không import chéo folder khác.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn
from einops import rearrange, repeat


# helpers

def pair(t):
    return t if isinstance(t, tuple) else (t, t)


# classes

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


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


class Adapter(nn.Module):
    def __init__(self,
                 d_dim,
                 down_dim=64,
                 dropout=0.0,
                 init_option="lora",
                 adapter_scalar="1.0",
                 adapter_layernorm_option="in"):
        super().__init__()
        self.d_dim = d_dim
        self.down_dim = down_dim

        self.adapter_layernorm_option = adapter_layernorm_option
        self.adapter_layer_norm_before = None
        if adapter_layernorm_option == "in" or adapter_layernorm_option == "out":
            self.adapter_layer_norm_before = nn.LayerNorm(self.d_dim)

        if adapter_scalar == "learnable_scalar":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(adapter_scalar)

        self.down_adapter_proj = nn.Linear(self.d_dim, self.down_dim)
        self.non_linear_func = nn.ReLU()
        self.up_adapter_proj = nn.Linear(self.down_dim, self.d_dim)

        self.dropout = dropout
        if init_option == "bert":
            raise NotImplementedError
        elif init_option == "lora":
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.down_adapter_proj.weight, a=math.sqrt(5))
                nn.init.zeros_(self.up_adapter_proj.weight)
                nn.init.zeros_(self.down_adapter_proj.bias)
                nn.init.zeros_(self.up_adapter_proj.bias)

    def forward(self, x, add_residual=False, residual=None):
        residual = x if residual is None else residual
        if self.adapter_layernorm_option == 'in':
            x = self.adapter_layer_norm_before(x)

        down = self.down_adapter_proj(x)
        down = self.non_linear_func(down)
        down = nn.functional.dropout(down, p=self.dropout)
        up = self.up_adapter_proj(down)

        up = up * self.scale

        if self.adapter_layernorm_option == 'out':
            up = self.adapter_layer_norm_before(up)

        if add_residual:
            output = up + residual
        else:
            output = up

        return output


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0., adapter_down_dim=64):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout,),
                Adapter(dim, down_dim=adapter_down_dim),
                FeedForward(dim, mlp_dim, dropout=dropout)
            ]))

    def forward(self, x):
        for attn, adapter, ff in self.layers:
            x = attn(x) + x
            residual = adapter(x)
            x = ff(x) + x + residual

        return self.norm(x)


class VisionTransformer(nn.Module):
    def __init__(self,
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
                 channels=3,
                 dim_head=64,
                 dropout=0.,
                 emb_dropout=0.,
                 pretrain_path=None,
                 freeze_vit=False,
                 conv_dim=8,
                 adapter_down_dim=64):
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(image_patch_size)

        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'
        assert frames % frame_patch_size == 0, 'Frames must be divisible by frame patch size'

        num_patches = (image_height // patch_height) * (image_width // patch_width) * (frames // frame_patch_size)
        patch_dim = channels * patch_height * patch_width * frame_patch_size
        self.num_patches = num_patches
        self.image_size = image_size
        self.image_patch_size = image_patch_size
        self.frames = frames
        self.frame_patch_size = frame_patch_size

        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'

        self.conv_proj = nn.Sequential(
            nn.Conv3d(channels, dim, kernel_size=(frame_patch_size, image_patch_size, image_patch_size), stride=(frame_patch_size, image_patch_size, image_patch_size),
        ))

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim,
                                       depth,
                                       heads,
                                       dim_head,
                                       mlp_dim,
                                       dropout,
                                       adapter_down_dim=adapter_down_dim,
                                       )

        self.pool = pool
        self.to_latent = nn.Identity()

        self.mlp_head = nn.Linear(dim, num_classes)

        if pretrain_path is not None:
            self.load_pretrain(pretrain_path)
            print(f'Load pretrained {pretrain_path} sucessfully!')

        self.freeze_vit = freeze_vit

        self.init_head_weights()

        if self.freeze_vit:
            self._freeze_pretrained_and_enable_adapters()

    def _freeze_pretrained_and_enable_adapters(self):
        print("Freezing pretrained ViT components...")

        trainable_params = 0
        frozen_params = 0

        for name, param in self.named_parameters():
            # Default: freeze everything
            param.requires_grad = False
            frozen_params += param.numel()

            # Unfreeze Adapter components
            if any(keyword in name for keyword in [
                'adapter'
            ]):
                param.requires_grad = True
                trainable_params += param.numel()
                frozen_params -= param.numel()
                print(f"Trainable: {name:50s} | Shape: {str(list(param.shape)):20s}")

            elif 'mlp_head' in name:
                param.requires_grad = True
                trainable_params += param.numel()
                frozen_params -= param.numel()
                print(f"Trainable: {name:50s} | Shape: {str(list(param.shape)):20s}")

        print(f"Trainable parameters: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
        print(f"Frozen parameters: {frozen_params:,} ({frozen_params/1e6:.2f}M)")
        print(f"Trainable ratio: {100*trainable_params/(trainable_params+frozen_params):.2f}%")

    def init_head_weights(self):
        nn.init.xavier_uniform_(self.mlp_head.weight)
        nn.init.zeros_(self.mlp_head.bias)
        print("Initialize head weight successfully!")

    def train(self, mode=True):
        """
        Override train mode to ensure frozen components stay in eval mode
        """
        if mode:
            super().train(mode)
            if self.freeze_vit:
                # Keep frozen components in eval mode
                self.transformer.eval()
                self.conv_proj.eval()
                self.dropout.eval()

                # Enable training for adapters and head
                self.mlp_head.train()
                for layer in self.transformer.layers:
                    layer[1].train()
        else:
            # Evaluation mode for all
            super().train(False)

    def load_pretrain(self, pretrain_path):
        """Load pretrained weights"""
        jax_dict = torch.load(pretrain_path, map_location='cpu')
        new_dict = {}

        def interpolate_pos_embedding(pre_pos_embed):
            cls_token, pretrained_pos_embed = pre_pos_embed[:, :1, :], pre_pos_embed[:, 1:, :]
            new_num_patches = self.num_patches
            old_num_patches = int(pretrained_pos_embed.shape[1] ** 0.5)
            pretrained_pos_embed = pretrained_pos_embed.reshape(1, old_num_patches, old_num_patches, -1).permute(0, 3, 1, 2)
            pretrained_pos_embed = pretrained_pos_embed.unsqueeze(2)
            new_size = round(new_num_patches ** (1/3))
            pretrained_pos_embed = F.interpolate(pretrained_pos_embed, size=(new_size, new_size, new_size),
                                                 mode='trilinear', align_corners=False)
            pretrained_pos_embed = pretrained_pos_embed.permute(0, 2, 3, 4, 1).reshape(1, new_size*new_size*new_size, -1)
            new_pos_embed = torch.cat([cls_token, pretrained_pos_embed], dim=1)
            return new_pos_embed

        def mean_kernel(patch_emb_weight):
            patch_emb_weight = patch_emb_weight.mean(dim=1, keepdim=True)
            depth = self.conv_proj[0].weight.shape[2]
            patch_emb_weight = patch_emb_weight.unsqueeze(2).repeat(1, 1, depth, 1, 1)
            return patch_emb_weight

        def add_item(key, value):
            key = key.replace('blocks', 'transformer.layers')
            new_dict[key] = value

        for key, value in jax_dict.items():
            if key == 'cls_token':
                new_dict[key] = value
            elif 'norm1' in key:
                new_key = key.replace('norm1', '1.norm')
                add_item(new_key, value)
            elif 'attn.qkv' in key:
                new_key = key.replace('attn.qkv', '1.to_qkv')
                add_item(new_key, value)
            elif 'attn.proj' in key:
                new_key = key.replace('attn.proj', '1.to_out.0')
                add_item(new_key, value)
            elif 'norm2' in key:
                new_key = key.replace('norm2', '3.norm')
                add_item(new_key, value)
            elif 'mlp.fc1' in key:
                new_key = key.replace('mlp.fc1', '3.net.0')
                add_item(new_key, value)
            elif 'mlp.fc2' in key:
                new_key = key.replace('mlp.fc2', '3.net.3')
                add_item(new_key, value)
            elif 'patch_embed.proj.weight' in key:
                new_key = key.replace('patch_embed.proj.weight', 'conv_proj.0.weight')
                value = mean_kernel(value)
                add_item(new_key, value)
            elif 'patch_embed.proj.bias' in key:
                new_key = key.replace('patch_embed.proj.bias', 'conv_proj.0.bias')
                add_item(new_key, value)
            elif key == 'pos_embed':
                value = interpolate_pos_embedding(value)
                add_item('pos_embedding', value)
            elif key == 'norm.weight':
                add_item('transformer.norm.weight', value)
            elif key == 'norm.bias':
                add_item('transformer.norm.bias', value)

        self.load_state_dict(new_dict, strict=False)

    def forward(self, img):
        x = self.conv_proj(img)
        x = x.flatten(2).transpose(1, 2)  # [B, N, C]
        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=b)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, :(n + 1)]
        x = self.dropout(x)

        x = self.transformer(x)

        x = x.mean(dim=1) if self.pool == 'mean' else x[:, 0]

        x = self.to_latent(x)
        return self.mlp_head(x)


def build_model(cfg):
    """AdaptFormer 3D (PEFT). freeze_vit=True: chỉ train adapter + mlp_head.

    Hyperparam ViT đọc từ cfg.model_kwargs (default = giá trị notebook adaptformer.ipynb).
    num_classes <- cfg.num_classes; weight ViT <- cfg.pretrained_path.
    """
    mk = cfg.model_kwargs
    return VisionTransformer(
        image_size=mk.get("image_size", 160),
        image_patch_size=mk.get("image_patch_size", 16),
        frames=mk.get("frames", 120),
        frame_patch_size=mk.get("frame_patch_size", 12),
        depth=mk.get("depth", 12), heads=mk.get("heads", 12),
        dim=mk.get("dim", 768), mlp_dim=mk.get("mlp_dim", 3072),
        dropout=mk.get("dropout", 0.1), emb_dropout=mk.get("emb_dropout", 0.1),
        adapter_down_dim=mk.get("adapter_down_dim", 64),
        channels=1, num_classes=cfg.num_classes, pool="cls",
        freeze_vit=True,
        pretrain_path=cfg.pretrained_path)

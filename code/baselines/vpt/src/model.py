"""VPT (Visual Prompt Tuning) 3D — trích nguyên văn từ code/VPT.ipynb.

SELF-CONTAINED: chứa luôn ViT-B 3D base (VisionTransformer, Attention, FeedForward,
Transformer, load_pretrain inflate in21k 2D->3D) GIỐNG HỆT baselines/vit/src/model.py,
cộng thêm PromptedVisionTransformer (deep prompt) đông cứng ViT, chỉ train prompt + head.

VPT: freeze toàn bộ ViT (transformer/cls_token/conv_proj/pos_embedding), chỉ để lại
deep prompt embeddings + prompt projector + mlp_head là trainable => rất ít param.
"""

import torch
import torch.nn.functional as F
from torch import nn
from einops import rearrange, repeat


def pair(t):
    return t if isinstance(t, tuple) else (t, t)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, dim), nn.Dropout(dropout))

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
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout)) \
            if project_out else nn.Identity()

    def forward(self, x):
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), qkv)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.dropout(self.attend(dots))
        out = torch.matmul(attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout),
                FeedForward(dim, mlp_dim, dropout=dropout)]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class VisionTransformer(nn.Module):
    def __init__(self, *, image_size, image_patch_size, frames, frame_patch_size,
                 num_classes, dim, depth, heads, mlp_dim, pool="cls", channels=3,
                 dim_head=64, dropout=0., emb_dropout=0., pretrain_path=None):
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(image_patch_size)
        assert image_height % patch_height == 0 and image_width % patch_width == 0
        assert frames % frame_patch_size == 0
        num_patches = (image_height // patch_height) * (image_width // patch_width) * (frames // frame_patch_size)
        self.num_patches = num_patches
        assert pool in {"cls", "mean"}
        self.conv_proj = nn.Sequential(nn.Conv3d(
            channels, dim,
            kernel_size=(frame_patch_size, image_patch_size, image_patch_size),
            stride=(frame_patch_size, image_patch_size, image_patch_size)))
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)
        self.pool = pool
        self.to_latent = nn.Identity()
        self.mlp_head = nn.Linear(dim, num_classes)
        if pretrain_path is not None:
            self.load_pretrain(pretrain_path)
            print(f"Load pretrained {pretrain_path} sucessfully!")

    def load_pretrain(self, pretrain_path):
        jax_dict = torch.load(pretrain_path, map_location="cpu")
        new_dict = {}

        def interpolate_pos_embedding(pre_pos_embed):
            cls_token, pe = pre_pos_embed[:, :1, :], pre_pos_embed[:, 1:, :]
            old = int(pe.shape[1] ** 0.5)
            pe = pe.reshape(1, old, old, -1).permute(0, 3, 1, 2).unsqueeze(2)
            new_size = round(self.num_patches ** (1 / 3))
            pe = F.interpolate(pe, size=(new_size, new_size, new_size),
                               mode="trilinear", align_corners=False)
            pe = pe.permute(0, 2, 3, 4, 1).reshape(1, new_size ** 3, -1)
            return torch.cat([cls_token, pe], dim=1)

        def mean_kernel(w):
            w = w.mean(dim=1, keepdim=True)
            depth = self.conv_proj[0].weight.shape[2]
            return w.unsqueeze(2).repeat(1, 1, depth, 1, 1)

        def add_item(key, value):
            new_dict[key.replace("blocks", "transformer.layers")] = value

        for key, value in jax_dict.items():
            if key == "cls_token":
                new_dict[key] = value
            elif "norm1" in key:
                add_item(key.replace("norm1", "0.norm"), value)
            elif "attn.qkv" in key:
                add_item(key.replace("attn.qkv", "0.to_qkv"), value)
            elif "attn.proj" in key:
                add_item(key.replace("attn.proj", "0.to_out.0"), value)
            elif "norm2" in key:
                add_item(key.replace("norm2", "1.net.0"), value)
            elif "mlp.fc1" in key:
                add_item(key.replace("mlp.fc1", "1.net.1"), value)
            elif "mlp.fc2" in key:
                add_item(key.replace("mlp.fc2", "1.net.4"), value)
            elif "patch_embed.proj.weight" in key:
                add_item(key.replace("patch_embed.proj.weight", "conv_proj.0.weight"), mean_kernel(value))
            elif "patch_embed.proj.bias" in key:
                add_item(key.replace("patch_embed.proj.bias", "conv_proj.0.bias"), value)
            elif key == "pos_embed":
                add_item("pos_embedding", interpolate_pos_embedding(value))
            elif key == "norm.weight":
                add_item("transformer.norm.weight", value)
            elif key == "norm.bias":
                add_item("transformer.norm.bias", value)
        self.load_state_dict(new_dict, strict=False)

    def forward(self, img):
        x = self.conv_proj(img)
        x = x.flatten(2).transpose(1, 2)
        b, n, _ = x.shape
        cls_tokens = repeat(self.cls_token, "1 1 d -> b 1 d", b=b)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, :(n + 1)]
        x = self.dropout(x)
        x = self.transformer(x)
        x = x.mean(dim=1) if self.pool == "mean" else x[:, 0]
        return self.mlp_head(self.to_latent(x))


class PromptedVisionTransformer(nn.Module):
    """VPT deep prompt: đông cứng ViT, chèn prompt token ở mỗi layer (deep) hoặc chỉ
    layer đầu (shallow). Chỉ prompt embeddings + prompt_proj + mlp_head là trainable."""

    def __init__(self,
                 image_size: int,
                 image_patch_size: int,
                 frames: int,
                 frame_patch_size: int,
                 num_layers: int,
                 num_heads: int,
                 hidden_dim: int,
                 mlp_dim: int,
                 dropout: float = 0.0,
                 emb_dropout: float = 0.0,
                 num_classes=5,
                 channels=3,
                 dim_head=64,
                 freeze_vit=True,
                 pool='cls',
                 pretrain_path=None,
                 prompt_dropout=0.0,
                 prompt_dim=64,
                 num_prompts=8,
                 deep_prompt=True,
                 ):
        super().__init__()
        self.image_size = image_size
        self.num_layers = num_layers
        self.image_patch_size = image_patch_size
        self.hidden_dim = hidden_dim
        self.mlp_dim = mlp_dim
        self.emb_dropout = emb_dropout
        self.dropout = dropout
        self.num_classes = num_classes
        self.deep_prompt = deep_prompt

        self.prompt_proj = nn.Linear(prompt_dim, hidden_dim)
        self.prompt_dropout = nn.Dropout(prompt_dropout)

        if self.deep_prompt:
            self.deep_prompt_embeddings = nn.Parameter(torch.zeros(
                num_layers, num_prompts, prompt_dim))
            # xavier_uniform initialization
            nn.init.xavier_uniform_(self.deep_prompt_embeddings.data)
        else:
            self.prompt_embeddings = nn.Parameter(torch.zeros(
                1, num_prompts, prompt_dim))
            # xavier_uniform initialization
            nn.init.xavier_uniform_(self.prompt_embeddings.data)

        self.vision_transformer = VisionTransformer(
            image_size=image_size,
            image_patch_size=image_patch_size,
            frames=frames,
            frame_patch_size=frame_patch_size,
            num_classes=num_classes,
            dim=hidden_dim,
            depth=num_layers,
            heads=num_heads,
            mlp_dim=mlp_dim,
            pool=pool,
            channels=channels,
            dim_head=dim_head,
            dropout=dropout,
            emb_dropout=emb_dropout,
            pretrain_path=pretrain_path)
        self.freeze_vit = freeze_vit

        # self.init_head_weights()
        self.init_promptproj_weights()

        if self.freeze_vit:
            for k, p in self.vision_transformer.named_parameters():
                if ("transformer" in k or "cls_token" in k or "conv_proj" in k or "pos_embedding" in k):
                    p.requires_grad = False

    def init_head_weights(self):
        nn.init.xavier_uniform_(self.vision_transformer.mlp_head.weight)
        nn.init.zeros_(self.vision_transformer.mlp_head.bias)
        print("Initialize head weight successfully!")

    def init_promptproj_weights(self):
        nn.init.xavier_uniform_(self.prompt_proj.weight)
        nn.init.zeros_(self.prompt_proj.bias)
        print("Initialize prompt projector successfully!")

    def train(self, mode=True):
        if mode:
            # Ensure ViT encoder stays in eval mode if frozen
            super().train(mode)
            if self.freeze_vit:
                self.vision_transformer.transformer.eval()
                self.vision_transformer.conv_proj.eval()
                self.vision_transformer.dropout.eval()
                self.vision_transformer.mlp_head.train()
                self.prompt_proj.train()
        else:
            # Set all submodules to evaluation mode
            for module in self.children():
                module.eval()

    def _process_input(self, x: torch.Tensor) -> torch.Tensor:
        return self.vision_transformer.conv_proj(x)

    def forward_prompt(self, x):
        B = x.shape[0]  # (batch_size, 1 + n_patches, hidden_dim)
        # after CLS token, all before image patches
        x = torch.cat((
            x[:, :1, :],
            self.prompt_dropout(self.prompt_proj(self.prompt_embeddings).expand(B, -1, -1)),
            x[:, 1:, :]
        ), dim=1)
        # (batch_size, cls_token + n_prompt + n_patches, hidden_dim)
        for i in range(self.num_layers):
            attn, ff = self.vision_transformer.transformer.layers[i]
            x = attn(x) + x
            x = ff(x) + x
        x = self.vision_transformer.transformer.norm(x)
        x = x.mean(dim=1) if self.vision_transformer.pool == 'mean' else x[:, 0]
        x = self.vision_transformer.to_latent(x)
        return self.vision_transformer.mlp_head(x)

    def forward_deep_prompt(self, x):
        num_layers = self.num_layers
        B = x.shape[0]
        for i in range(num_layers):
            if i == 0:
                x = torch.cat((x[:, :1, :],
                               self.prompt_dropout(self.prompt_proj(self.deep_prompt_embeddings[i].expand(B, -1, -1))),
                               x[:, 1:, :]), dim=1)  # Combine prompt embeddings with image embeddings (after cls tokens before patch embeddings) at the first Transformer layer
            else:
                x = torch.cat((x[:, :1, :],
                               self.prompt_dropout(self.prompt_proj(self.deep_prompt_embeddings[i].expand(B, -1, -1))),
                               x[:, (1 + self.deep_prompt_embeddings[i].shape[1]):, :]), dim=1)  # after cls tokens & prompt embeddings at the current layers (to avoid overiding prompt embedding in previous, help keep info from current layers) before patch embeddings

            attn, ff = self.vision_transformer.transformer.layers[i]
            x = attn(x) + x
            x = ff(x) + x
        x = self.vision_transformer.transformer.norm(x)
        x = x.mean(dim=1) if self.vision_transformer.pool == 'mean' else x[:, 0]
        x = self.vision_transformer.to_latent(x)
        return self.vision_transformer.mlp_head(x)

    def forward(self, x: torch.Tensor):
        x = self._process_input(x)
        x = x.flatten(2).transpose(1, 2)  # [B, N, C]
        b, n, _ = x.shape

        cls_tokens = repeat(self.vision_transformer.cls_token, '1 1 d -> b 1 d', b=b)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.vision_transformer.pos_embedding[:, :(n + 1)]
        x = self.vision_transformer.dropout(x)
        if self.deep_prompt is True:
            return self.forward_deep_prompt(x)
        else:
            return self.forward_prompt(x)


def build_model(cfg):
    """VPT deep-prompt trên ViT-B 3D đông cứng. pretrained_path=None -> ViT khởi tạo ngẫu nhiên.

    Hyperparam ViT + prompt đọc từ cfg.model_kwargs (default = giá trị notebook VPT.ipynb).
    Chỉ prompt embeddings + prompt_proj + mlp_head trainable (freeze_vit=True).
    """
    mk = cfg.model_kwargs
    return PromptedVisionTransformer(
        image_size=mk.get("image_size", 160),
        image_patch_size=mk.get("image_patch_size", 16),
        frames=mk.get("frames", 120),
        frame_patch_size=mk.get("frame_patch_size", 12),
        num_layers=mk.get("depth", 12),
        num_heads=mk.get("heads", 12),
        hidden_dim=mk.get("dim", 768),
        mlp_dim=mk.get("mlp_dim", 3072),
        dropout=mk.get("dropout", 0.1),
        emb_dropout=mk.get("emb_dropout", 0.1),
        num_classes=cfg.num_classes,
        channels=1,
        dim_head=mk.get("dim_head", 64),
        freeze_vit=mk.get("freeze_vit", True),
        pool="cls",
        pretrain_path=cfg.pretrained_path,
        prompt_dropout=mk.get("prompt_dropout", 0.0),
        prompt_dim=mk.get("prompt_dim", 64),
        num_prompts=mk.get("num_prompts", 8),
        deep_prompt=mk.get("deep_prompt", True),
    )

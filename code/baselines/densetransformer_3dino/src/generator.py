"""3DINO no-adapter image-token Lite-GRU project hybrid.

This branch combines deep semantic base prompts, a shallow image-token seed,
index-paired Lite-GRU conditioning, and train-only PCA propagation.  It is a
project hybrid rather than an exact reproduction of ViaPT or DVPT.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from densetransformer.src.model import RawDeepPrompts
from eviko_conv.backbone import build_3dino_backbone, inspect_3dino_ckpt
from eviko_conv.ext.viapt import PCAPropagator


class ImageTokenSeed(nn.Module):
    """Soft prompt-to-patch mixing from the initial patch embeddings E0."""

    def __init__(self, dim: int, rank: int, prompt_count: int):
        super().__init__()
        self.dim = int(dim)
        self.rank = int(rank)
        self.prompt_count = int(prompt_count)
        self.key = nn.Linear(dim, rank, bias=False)
        self.value = nn.Linear(dim, rank, bias=False)
        self.queries = nn.Parameter(torch.empty(prompt_count, rank))
        self.output = nn.Linear(rank, dim)
        nn.init.trunc_normal_(self.queries, std=0.02)
        nn.init.xavier_uniform_(self.key.weight)
        nn.init.xavier_uniform_(self.value.weight)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, e0: torch.Tensor) -> torch.Tensor:
        keys = self.key(e0)
        values = self.value(e0)
        query = self.queries.unsqueeze(0).expand(e0.shape[0], -1, -1)
        scores = torch.matmul(query.float(), keys.float().transpose(1, 2)) / math.sqrt(self.rank)
        weights = torch.softmax(scores, dim=-1).to(values.dtype)
        mixed = torch.matmul(weights, values)
        return self.output(mixed)


class PairedLiteGRU(nn.Module):
    """Layer-wise Lite-GRU residual with stable base/instance prompt pairing."""

    def __init__(self, depth: int, dim: int, rank: int, prompt_count: int):
        super().__init__()
        self.depth = int(depth)
        self.dim = int(dim)
        self.rank = int(rank)
        self.prompt_count = int(prompt_count)
        self.base_proj = nn.ModuleList([nn.Linear(dim, rank) for _ in range(depth)])
        self.instance_proj = nn.ModuleList([nn.Linear(dim, rank) for _ in range(depth)])
        self.reset_gate = nn.ModuleList([nn.Linear(2 * rank, rank) for _ in range(depth)])
        self.candidate = nn.ModuleList([nn.Linear(2 * rank, rank) for _ in range(depth)])
        # One scalar update gate per paired prompt scales the D-dimensional
        # residual correction after the rank->D output projection.
        self.update_gate = nn.ModuleList([nn.Linear(2 * rank, 1) for _ in range(depth)])
        self.output = nn.ModuleList([nn.Linear(rank, dim) for _ in range(depth)])
        for layer in range(depth):
            nn.init.xavier_uniform_(self.base_proj[layer].weight)
            nn.init.zeros_(self.base_proj[layer].bias)
            nn.init.xavier_uniform_(self.instance_proj[layer].weight)
            nn.init.zeros_(self.instance_proj[layer].bias)
            nn.init.xavier_uniform_(self.reset_gate[layer].weight)
            nn.init.zeros_(self.reset_gate[layer].bias)
            nn.init.xavier_uniform_(self.candidate[layer].weight)
            nn.init.zeros_(self.candidate[layer].bias)
            nn.init.xavier_uniform_(self.update_gate[layer].weight)
            nn.init.constant_(self.update_gate[layer].bias, math.log(0.1 / 0.9))
            nn.init.xavier_uniform_(self.output[layer].weight)
            nn.init.zeros_(self.output[layer].bias)

    def forward(self, layer: int, base: torch.Tensor, instance: torch.Tensor) -> torch.Tensor:
        if base.shape != instance.shape or base.shape[1:] != (self.prompt_count, self.dim):
            raise ValueError(
                f"paired prompts must both be [B,{self.prompt_count},{self.dim}], "
                f"got {tuple(base.shape)} and {tuple(instance.shape)}"
            )
        b = self.base_proj[layer](base)
        c = self.instance_proj[layer](instance)
        pair = torch.cat([b, c], dim=-1)
        reset = torch.sigmoid(self.reset_gate[layer](pair))
        candidate = torch.tanh(
            self.candidate[layer](torch.cat([reset * b, c], dim=-1))
        )
        update = torch.sigmoid(self.update_gate[layer](pair))
        delta = self.output[layer](candidate)
        return base + update * delta


class DenseTransformer3DINOGenerator(nn.Module):
    """Frozen native 3DINO with deep prompts and image-token Lite-GRU."""

    def __init__(
        self,
        pretrained_path: str,
        num_classes: int = 5,
        prompt_count: int = 5,
        rank: int = 128,
        pca_dim: int = 128,
    ):
        super().__init__()
        meta = inspect_3dino_ckpt(pretrained_path)
        self.backbone, _ = build_3dino_backbone(
            pretrained_path,
            in_ch=1,
            patch=(12, 16, 16),
            num_patches=1000,
            frame_patch=12,
        )
        self.pretrain_load_audit = dict(getattr(self.backbone, "pretrain_load_audit", {}))
        self.dim = int(meta["dim"])
        self.depth = int(meta["depth"])
        self.num_classes = int(num_classes)
        self.num_prompts = int(prompt_count)
        self.generator_rank = int(rank)
        self.generator_pca_dim = int(pca_dim)
        if self.generator_rank < 1:
            raise ValueError("generator rank must be positive")
        if not 1 <= self.generator_pca_dim < self.dim:
            raise ValueError(
                f"generator PCA dimension must be in [1,{self.dim - 1}], "
                f"got {self.generator_pca_dim}"
            )

        self.base_prompts = RawDeepPrompts(self.depth, self.num_prompts, self.dim)
        self.image_seed = ImageTokenSeed(self.dim, self.generator_rank, self.num_prompts)
        self.lite_gru = PairedLiteGRU(
            self.depth, self.dim, self.generator_rank, self.num_prompts
        )
        self.generator_pca = PCAPropagator(self.dim, self.generator_pca_dim)
        self.pca_tail = nn.Parameter(torch.empty(
            max(self.depth - 1, 0), self.num_prompts,
            self.dim - self.generator_pca_dim,
        ))
        if self.pca_tail.numel():
            nn.init.trunc_normal_(self.pca_tail, std=0.02)

        self.head = nn.Linear(self.dim, self.num_classes)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        # Frozen 3DINO is rebuilt from pretrained_path; the custom checkpoint
        # payload stores the train-only PCA buffers alongside trainable weights.
        self.checkpoint_trainable_only = True
        self.requires_checkpoint_extra_state = True
        self.generator_pca_info: dict = {}

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self.backbone.eval()
        return self

    def _patch_tokens(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e0 = self.backbone.patch_embed(image)
        batch = e0.shape[0]
        x = torch.cat([self.backbone.cls_token.expand(batch, -1, -1), e0], dim=1)
        x = x + self.backbone.pos_embed
        return e0, x

    def _initial_instance_prompts(self, e0: torch.Tensor) -> torch.Tensor:
        return self.image_seed(e0)

    def _next_instance_prompts(self, layer: int, previous_output: torch.Tensor) -> torch.Tensor:
        coordinates = self.generator_pca.project(previous_output.float())
        tail = self.pca_tail[layer - 1].unsqueeze(0).expand(
            previous_output.shape[0], -1, -1
        )
        return self.generator_pca.compose(coordinates, tail).to(previous_output.dtype)

    @torch.no_grad()
    def collect_first_layer_prompt_output(self, image: torch.Tensor) -> torch.Tensor:
        """Return O0 after the first block's MHSA for train-only PCA fitting."""
        e0, x = self._patch_tokens(image)
        base = self.base_prompts.layer(0, x.shape[0])
        instance = self._initial_instance_prompts(e0)
        prompt = self.lite_gru(0, base, instance)
        block = self.backbone.blocks[0]
        prompt_norm = block.norm1(prompt)
        token_norm = block.norm1(x)
        attention = block.attn(torch.cat([prompt_norm, token_norm], dim=1))
        prompt_output = attention[:, :self.num_prompts]
        if block.ls1 is not None:
            prompt_output = block.ls1(prompt_output)
        return prompt_output

    def checkpoint_extra_state(self) -> dict:
        return {
            "generator_pca": {
                name: tensor.detach().cpu().clone()
                for name, tensor in self.generator_pca.state_dict().items()
            },
            "generator_pca_info": dict(self.generator_pca_info),
        }

    def load_checkpoint_extra_state(self, value: dict) -> None:
        state = value.get("generator_pca")
        if not isinstance(state, dict):
            raise RuntimeError("generator checkpoint lacks train-only PCA state")
        self.generator_pca.load_state_dict(state, strict=True)
        if not bool(self.generator_pca.fitted):
            raise RuntimeError("generator checkpoint PCA state is not marked fitted")
        self.generator_pca_info = dict(value.get("generator_pca_info", {}))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if not bool(self.generator_pca.fitted):
            raise RuntimeError("generator PCA must be fitted on the training split before forward")
        e0, x = self._patch_tokens(image)
        previous_output = None
        for layer, block in enumerate(self.backbone.blocks):
            if layer == 0:
                instance = self._initial_instance_prompts(e0)
            else:
                instance = self._next_instance_prompts(layer, previous_output)
            base = self.base_prompts.layer(layer, x.shape[0])
            prompt = self.lite_gru(layer, base, instance)

            token_norm = block.norm1(x)
            prompt_norm = block.norm1(prompt)
            attention = block.attn(torch.cat([prompt_norm, token_norm], dim=1))
            previous_output = attention[:, :self.num_prompts]
            token_attention = attention[:, self.num_prompts:]
            if block.ls1 is not None:
                previous_output = block.ls1(previous_output)
                token_attention = block.ls1(token_attention)
            x = x + token_attention

            mlp = block.mlp(block.norm2(x))
            if block.ls2 is not None:
                mlp = block.ls2(mlp)
            x = x + mlp

        return self.head(self.backbone.norm(x)[:, 0])


def build_generator_model(cfg):
    kwargs = cfg.model_kwargs or {}
    return DenseTransformer3DINOGenerator(
        pretrained_path=cfg.pretrained_path,
        num_classes=cfg.num_classes,
        prompt_count=int(kwargs.get("generator_prompt_count", 5)),
        rank=int(kwargs.get("generator_rank", 128)),
        pca_dim=int(kwargs.get("generator_pca_dim", 128)),
    )

from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from densetransformer_3dino.src.instance_prompts import (
    ImageDominantInstanceGenerator,
    build_prompt_attention_mask,
)
from densetransformer_3dino.src.model import DenseTransformer3DINO


class TinyAttention(nn.Module):
    def __init__(self, dim, heads=2):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, attn_mask=None):
        batch, tokens, dim = x.shape
        head_dim = dim // self.heads
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.proj(out.transpose(1, 2).reshape(batch, tokens, dim))


class TinyBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = TinyAttention(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.ls1 = None
        self.ls2 = None


class TinyPatchEmbed(nn.Module):
    def __init__(self, dim, patches=8):
        super().__init__()
        self.patches = patches
        self.proj = nn.Linear(1, dim)

    def forward(self, image):
        values = image.reshape(image.shape[0], -1)[:, :self.patches]
        return self.proj(values.unsqueeze(-1))


class TinyBackbone(nn.Module):
    def __init__(self, dim=16, depth=2, patches=8):
        super().__init__()
        self.patch_embed = TinyPatchEmbed(dim, patches)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, patches + 1, dim))
        self.blocks = nn.ModuleList([TinyBlock(dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)


def make_model(
    instance_count,
    instance_mask=True,
    instance_head="shared",
    adapter_mode="none",
    dense_mix="concat",
):
    torch.manual_seed(42)
    patches = 1000 if adapter_mode != "none" else 8
    with patch(
        "densetransformer_3dino.src.model.inspect_3dino_ckpt",
        return_value={"dim": 16, "depth": 2},
    ), patch(
        "densetransformer_3dino.src.model.build_3dino_backbone",
        return_value=(TinyBackbone(patches=patches), {"dim": 16, "depth": 2}),
    ):
        return DenseTransformer3DINO(
            pretrained_path="unused-test-checkpoint.pth",
            adapter_mode=adapter_mode,
            dense_mix=dense_mix,
            prompt_mode="davpt",
            num_prompts=5,
            guided_prompts=5,
            use_prompt_ml=True,
            instance_prompt_mode="image_dominant",
            instance_prompt_count=instance_count,
            instance_prompt_mask=instance_mask,
            instance_prompt_head=instance_head,
        )


def test_generator_shape_and_initial_gate():
    generator = ImageDominantInstanceGenerator(16, latent_dim=4, slots=9)
    patch_tokens = torch.randn(2, 8, 16)
    base = torch.randn(2, 5, 16)
    instances, stats = generator(patch_tokens, base)
    assert instances.shape == (2, 5, 9, 16)
    assert torch.allclose(generator.gate, torch.tensor([0.8, 0.2]), atol=1e-6)
    assert stats["image_gate"].item() > stats["base_gate"].item()
    instances.sum().backward()
    assert generator.depthwise.weight.grad is not None
    assert generator.slot_embeddings.grad is not None


def test_prompt_mask_blocks_cross_class_edges_only():
    mask = build_prompt_attention_mask(5, 9, 9)
    assert mask.shape == (59, 59)
    # Token order is five base prompts, then nine instances per class.
    assert bool(mask[0, 5])
    assert not bool(mask[0, 1])
    assert bool(mask[1, 14])
    assert not bool(mask[1, 5])
    assert bool(mask[0, 50])
    assert bool(mask[50, 0]) and bool(mask[50, 14])


def test_structured_attention_matches_dense_mask_in_declared_token_order():
    model = make_model(45, instance_mask=True, instance_head="shared")
    block = TinyBlock(dim=16)
    tokens = torch.randn(2, 59, 16)
    dense = block.attn(tokens, attn_mask=model.instance_attention_mask)
    structured = model._structured_masked_attention(
        block, tokens, model.instance_prompt_group_indices,
    )
    assert torch.allclose(structured, dense, atol=1e-6, rtol=1e-6)


def test_forty_five_instance_shared_head_and_masked_forward():
    model = make_model(45, instance_mask=True, instance_head="shared")
    image = torch.randn(2, 1, 1, 2, 4)
    logits = model(image)
    assert logits.shape == (2, 5)
    assert model.instance_generator is not None
    assert model.instance_attention_mask.shape == (59, 59)
    assert model.head.in_features == 48
    assert model.head.out_features == 1
    assert model._instance_stats["image_gate"].item() > 0.5
    logits.sum().backward()
    assert model.instance_generator.up.weight.grad is not None
    assert model.raw_prompts.prompt.grad is not None


def test_metric_loss_updates_base_prompts_but_not_instance_generator():
    model = make_model(45, instance_mask=True, instance_head="shared")
    image = torch.randn(2, 1, 1, 2, 4)
    labels = torch.tensor([0, 1])
    model(image)
    metric_loss = model.ml_loss_components(labels)["total"]
    generator_params = list(model.instance_generator.parameters())
    grads = torch.autograd.grad(
        metric_loss,
        [model.raw_prompts.prompt, *generator_params],
        allow_unused=True,
    )
    prompt_grad = grads[0]
    generator_grads = grads[1:]
    assert prompt_grad is not None and torch.isfinite(prompt_grad).all()
    assert prompt_grad.norm() > 0
    assert all(grad is None or not torch.count_nonzero(grad) for grad in generator_grads)


def test_zero_instance_reduced_head_and_no_head_controls():
    reduced = make_model(0, instance_mask=True, instance_head="shared")
    logits = reduced(torch.randn(2, 1, 1, 2, 4))
    assert logits.shape == (2, 5)
    assert reduced.instance_generator is None
    assert reduced.instance_attention_mask.shape == (14, 14)
    assert reduced.head.in_features == 32
    assert reduced.head.out_features == 1

    no_head = make_model(45, instance_mask=False, instance_head="cls")
    logits = no_head(torch.randn(2, 1, 1, 2, 4))
    assert logits.shape == (2, 5)
    assert no_head.instance_attention_mask is None
    assert no_head.head.in_features == 16
    assert no_head.head.out_features == 5


def test_image_dominant_instance_path_can_combine_with_weighted_sum_densebus():
    model = make_model(
        45,
        instance_mask=True,
        instance_head="shared",
        adapter_mode="v3_legacy_exact",
        dense_mix="weighted_sum",
    )
    logits = model(torch.randn(1, 1, 10, 10, 10))
    assert logits.shape == (1, 5)
    assert model.use_adapters
    assert model.use_instance_system
    assert model.pre_dense_W is not None
    assert model.post_dense_W is not None
    logits.sum().backward()
    assert model.pre_adapters[0].up.weight.grad is not None
    assert model.instance_generator.up.weight.grad is not None


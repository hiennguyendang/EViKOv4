from unittest.mock import patch
from pathlib import Path
import tempfile
import os
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.checkpoint import load_checkpoint, save_checkpoint
from common.runner import _initialize_semantic_mapping
from densetransformer_3dino.src.model import DenseTransformer3DINO


class TinyAttention(nn.Module):
    def __init__(self, dim, heads=2):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        batch, tokens, dim = x.shape
        head_dim = dim // self.heads
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v)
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
    def __init__(self, dim, patches=6):
        super().__init__()
        self.patches = patches
        self.proj = nn.Linear(1, dim)

    def forward(self, image):
        values = image.reshape(image.shape[0], -1)[:, :self.patches]
        return self.proj(values.unsqueeze(-1))


class TinyBackbone(nn.Module):
    def __init__(self, dim=16, depth=9, patches=6):
        super().__init__()
        self.patch_embed = TinyPatchEmbed(dim, patches)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, patches + 1, dim))
        self.blocks = nn.ModuleList([TinyBlock(dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)


class TinyAdapter(nn.Module):
    def __init__(self, D, conv_dim, **_):
        super().__init__()
        self.down = nn.Linear(D, conv_dim)
        self.up = nn.Linear(conv_dim, D)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x_norm, history, dense_in=None):
        bottleneck = torch.tanh(self.down(x_norm))
        if dense_in is not None:
            bottleneck = bottleneck + dense_in
        return bottleneck, self.up(bottleneck)


def make_model(seed=42, **kwargs):
    torch.manual_seed(seed)
    with patch(
        "densetransformer_3dino.src.model.inspect_3dino_ckpt",
        return_value={"dim": 16, "depth": 9},
    ), patch(
        "densetransformer_3dino.src.model.build_3dino_backbone",
        return_value=(TinyBackbone(), {"dim": 16, "depth": 9}),
    ), patch(
        "densetransformer_3dino.src.model.UnifiedDenseAdapter", TinyAdapter
    ):
        return DenseTransformer3DINO(
            pretrained_path="unused-test-checkpoint.pth",
            conv_dim=4,
            dense_mix="weighted_sum",
            **kwargs,
        )


def legacy_prompt_free_forward(model, image):
    bb = model.backbone
    x = bb.patch_embed(image)
    x = torch.cat([bb.cls_token.expand(x.shape[0], -1, -1), x], dim=1)
    x = x + bb.pos_embed
    history_pre, history_post = [], []
    for layer_idx, block in enumerate(bb.blocks):
        x_norm = block.norm1(x)
        dense_pre = model._weighted_history(history_pre, layer_idx, model.pre_dense_W)
        a_pre, up_pre = model.pre_adapters[layer_idx](x_norm, history_pre, dense_pre)
        history_pre.append(a_pre)
        x = x + block.attn(x_norm) + up_pre
        x_norm2 = block.norm2(x)
        dense_post = model._weighted_history(history_post, layer_idx, model.post_dense_W)
        a_post, up_post = model.post_adapters[layer_idx](x_norm2, history_post, dense_post)
        history_post.append(a_post)
        x = x + block.mlp(x_norm2) + up_post
    return model.head(bb.norm(x)[:, 0])


def test_prompt_off_is_legacy_forward_and_shared_initialization_is_identical():
    image = torch.randn(2, 1, 1, 1, 6)
    no_prompt = make_model(prompt_mode="none")
    no_prompt.eval()
    assert torch.equal(no_prompt(image), legacy_prompt_free_forward(no_prompt, image))

    prompted = make_model(prompt_mode="davpt", num_prompts=5, guided_prompts=5)
    left = dict(no_prompt.named_parameters())
    right = dict(prompted.named_parameters())
    shared = sorted(set(left) & set(right))
    assert shared
    for name in shared:
        assert torch.equal(left[name], right[name]), name


def test_prompt_counts_guidance_depth_and_head_pooling_shapes():
    image = torch.randn(2, 1, 1, 1, 6)
    for prompts, guided in ((3, 3), (5, 5), (10, 5)):
        model = make_model(
            prompt_mode="davpt", num_prompts=prompts, guided_prompts=guided,
            use_prompt_ml=True, ml_last_n=3, last_prompt_to_head=True,
        )
        logits = model(image)
        parts = model.ml_loss_components(torch.tensor([0, 4]))
        assert logits.shape == (2, 5)
        assert model.raw_prompts.prompt.shape == (9, prompts, 16)
        assert model.prompt_class_mask.shape == (guided, 5)
        assert parts["guided_layers"] == 3
        assert torch.isfinite(parts["total"])
        parts["total"].backward()
        assert model.raw_prompts.prompt.grad is not None


def test_ml_last_n_exact_values():
    for last_n in (1, 3, 6, 9):
        model = make_model(
            prompt_mode="davpt", use_prompt_ml=True, ml_last_n=last_n
        )
        assert model._ml_active == set(range(9 - last_n, 9))


def test_task_gradient_surgery_keeps_ml_prompt_and_task_head_gradients():
    model = make_model(
        prompt_mode="davpt", use_prompt_ml=True, ml_last_n=1,
        task_grad_to_prompt=False,
    )
    image = torch.randn(2, 1, 1, 1, 6)
    labels = torch.tensor([0, 4])
    logits = model(image)
    task = F.cross_entropy(logits, labels)
    ml = model.ml_loss(labels)
    task.backward(retain_graph=True)
    prompt = model.prompt_parameters()[0]
    assert prompt.grad is not None and prompt.grad.abs().sum() > 0
    assert model.head.weight.grad is not None and model.head.weight.grad.abs().sum() > 0
    prompt.grad = None
    ml.backward()
    assert prompt.grad is not None and prompt.grad.abs().sum() > 0


def test_trainable_only_checkpoint_strict_roundtrip(tmp_path):
    model = make_model(prompt_mode="davpt", use_prompt_ml=True, num_prompts=10, guided_prompts=5)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    path = str(tmp_path / "davpt.pt")
    save_checkpoint(
        model, optimizer, None, 0, 1.0, 1.0,
        {"accuracy": 0.0}, {"accuracy": 0.0, "kappa": 0.0}, path,
    )
    restored = make_model(prompt_mode="davpt", use_prompt_ml=True, num_prompts=10, guided_prompts=5)
    load_checkpoint(restored, path, strict=True, verbose=False)
    for name, tensor in model.state_dict().items():
        if name in dict(model.named_parameters()) and dict(model.named_parameters())[name].requires_grad:
            assert torch.equal(tensor, restored.state_dict()[name]), name


class MappingDataset(torch.utils.data.Dataset):
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    def __len__(self):
        return 5

    def __getitem__(self, index):
        if self.fail:
            raise AssertionError("semantic cache should avoid dataset access")
        self.calls += 1
        return torch.tensor([float(index)]), index


class MappingModel(nn.Module):
    def __init__(self, guided):
        super().__init__()
        self.use_prompt_ml = True
        self.guided_prompts = guided
        self.num_prompts = guided
        self.num_classes = 5
        self.dim = 2
        self.depth = 9
        self.window = 9
        self.dense_mix = "weighted_sum"
        self.register_buffer("_semantic_sum", torch.zeros(5, 2), persistent=False)
        self.register_buffer("_semantic_count", torch.zeros(5), persistent=False)
        self.last_mapping = None

    def forward(self, batch):
        value = batch[:, 0]
        self._last_cls = torch.stack([value, value + 1], dim=1)
        return torch.zeros(batch.shape[0], 5)

    def reset_semantic_stats(self):
        self._semantic_sum.zero_()
        self._semantic_count.zero_()

    def accumulate_semantic_stats(self, labels):
        for label, feature in zip(labels, self._last_cls):
            self._semantic_sum[label].add_(feature)
            self._semantic_count[label].add_(1)

    def refresh_prompt_mapping(self):
        self.last_mapping = (
            self._semantic_sum / self._semantic_count.clamp_min(1).unsqueeze(1)
        ).clone()


def test_semantic_prepass_skips_identity_and_reuses_cache(tmp_path):
    cfg = SimpleNamespace(seed=42, num_classes=5)
    identity_dataset = MappingDataset(fail=True)
    identity_loader = torch.utils.data.DataLoader(identity_dataset, batch_size=5)
    _initialize_semantic_mapping(
        MappingModel(guided=5), identity_loader, "cpu", False, cfg
    )
    assert identity_dataset.calls == 0

    previous_cache = os.environ.get("DAVPT_SEMANTIC_CACHE_DIR")
    previous_workers = os.environ.get("DAVPT_MAPPING_WORKERS")
    os.environ["DAVPT_SEMANTIC_CACHE_DIR"] = str(tmp_path)
    os.environ["DAVPT_MAPPING_WORKERS"] = "0"
    try:
        first_dataset = MappingDataset()
        first = MappingModel(guided=3)
        _initialize_semantic_mapping(
            first, torch.utils.data.DataLoader(first_dataset, batch_size=5),
            "cpu", False, cfg,
        )
        assert first_dataset.calls == 5
        cached = list(tmp_path.glob("semantic_init_*.pt"))
        assert len(cached) == 1

        second_dataset = MappingDataset(fail=True)
        second = MappingModel(guided=3)
        _initialize_semantic_mapping(
            second, torch.utils.data.DataLoader(second_dataset, batch_size=5),
            "cpu", False, cfg,
        )
        assert second_dataset.calls == 0
        assert torch.equal(first.last_mapping, second.last_mapping)
    finally:
        if previous_cache is None:
            os.environ.pop("DAVPT_SEMANTIC_CACHE_DIR", None)
        else:
            os.environ["DAVPT_SEMANTIC_CACHE_DIR"] = previous_cache
        if previous_workers is None:
            os.environ.pop("DAVPT_MAPPING_WORKERS", None)
        else:
            os.environ["DAVPT_MAPPING_WORKERS"] = previous_workers


if __name__ == "__main__":
    test_prompt_off_is_legacy_forward_and_shared_initialization_is_identical()
    test_prompt_counts_guidance_depth_and_head_pooling_shapes()
    test_ml_last_n_exact_values()
    test_task_gradient_surgery_keeps_ml_prompt_and_task_head_gradients()
    with tempfile.TemporaryDirectory() as directory:
        test_trainable_only_checkpoint_strict_roundtrip(Path(directory))
    with tempfile.TemporaryDirectory() as directory:
        test_semantic_prepass_skips_identity_and_reuses_cache(Path(directory))
    print("PASS: densetransformer_3dino DA-VPT W24 tests")

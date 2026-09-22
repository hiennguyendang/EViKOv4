"""Small deterministic contract checks for the I-JEPA implementation."""

import torch

from ijepa.src.model import (
    IJepaNumPatches,
    IJEPAEncoder,
    PatchDenseAdapter,
)


def test_checkpoint_key_layout_is_patch_only():
    model = IJEPAEncoder()
    keys = set(model.state_dict())
    assert "pos_embed" in keys
    assert "cls_token" not in keys
    assert tuple(model.pos_embed.shape) == (1, IJepaNumPatches, 768)
    assert model.blocks[0].norm1.eps == 1e-6


def test_patch_dense_adapter_keeps_patch_token_count():
    adapter = PatchDenseAdapter()
    x = torch.randn(2, IJepaNumPatches, 768)
    bus, up = adapter(x, [])
    assert tuple(bus.shape) == (2, IJepaNumPatches, 16)
    assert tuple(up.shape) == (2, IJepaNumPatches, 768)
    assert torch.count_nonzero(adapter.up.weight).item() == 0

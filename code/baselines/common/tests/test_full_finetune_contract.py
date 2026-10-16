import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from torch import nn


CODE_ROOT = Path(__file__).resolve().parents[3]
BASELINES_ROOT = CODE_ROOT / "baselines"
sys.path.insert(0, str(BASELINES_ROOT))
sys.path.insert(0, str(CODE_ROOT))

from common.checkpoint import (  # noqa: E402
    save_checkpoint,
    validate_full_finetune_model,
    validate_optimizer_covers_model,
)
from densetransformer.src.model import UnifiedDenseTransformer, build_model  # noqa: E402
from common.config import Config  # noqa: E402
import densetransformer_3dino.src.model as native_model  # noqa: E402


def _load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_full_finetune_contract_requires_all_parameters_and_full_checkpoint():
    model = nn.Linear(3, 2)
    model.full_finetune = True
    model.checkpoint_trainable_only = False
    assert validate_full_finetune_model(model) == 8
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    validate_optimizer_covers_model(model, optimizer)

    model.weight.requires_grad = False
    with pytest.raises(RuntimeError, match="frozen parameters"):
        validate_full_finetune_model(model)


def test_full_model_selection_checkpoint_omits_duplicate_optimizer(tmp_path):
    model = nn.Linear(3, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    path = tmp_path / "best_acc.pt"
    save_checkpoint(
        model, optimizer, None, 0, 1.0, 1.0, {}, {}, str(path),
        include_optimizer_state=False,
    )
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["partial_model_state"] is False
    assert state["optimizer_state_dict"] is None
    assert set(state["model_state_dict"]) == set(model.state_dict())


def test_vitl_full_finetune_identity_adapter_path_runs():
    model = UnifiedDenseTransformer(
        dim=8,
        depth=1,
        heads=2,
        dim_head=4,
        mlp_dim=16,
        conv_dim=2,
        window=0,
        patch_size=(1, 1, 1),
        adapter_mode="identity",
        pre_adapter_mode="identity",
        post_adapter_mode="identity",
    )
    model.adapters_disabled = True
    values = torch.randn(2, 2, 8, requires_grad=True)
    output = model(values)
    assert output.shape == values.shape
    output.square().mean().backward()
    assert values.grad is not None and torch.isfinite(values.grad).all()


def test_vitl_full_finetune_rejects_non_vitl_architecture():
    cfg = Config(
        pretrained_path=None,
        model_kwargs={"full_finetune": True, "dim": 8, "depth": 1, "heads": 2, "mlp_dim": 16, "dim_head": 4},
    )
    with pytest.raises(ValueError, match="ImageNet ViT-L full fine-tuning requires"):
        build_model(cfg)


def test_native_3dino_full_finetune_unfreezes_backbone_and_train_mode(monkeypatch):
    class TinyBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8)

    meta = {"dim": 1024, "depth": 24}
    monkeypatch.setattr(native_model, "inspect_3dino_ckpt", lambda _path: meta)
    monkeypatch.setattr(
        native_model,
        "build_3dino_backbone",
        lambda *_args, **_kwargs: (TinyBackbone(), meta),
    )
    full = native_model.DenseTransformer3DINO(
        pretrained_path="unused-in-test",
        adapter_mode="none",
        full_finetune=True,
    )
    assert all(parameter.requires_grad for parameter in full.parameters())
    assert full.checkpoint_trainable_only is False
    full.train()
    assert full.backbone.training is True

    peft = native_model.DenseTransformer3DINO(
        pretrained_path="unused-in-test",
        adapter_mode="none",
        full_finetune=False,
    )
    assert all(not parameter.requires_grad for parameter in peft.backbone.parameters())
    peft.train()
    assert peft.backbone.training is False


def test_80gb_live_block_is_independent_and_singleton():
    migration = _load_script(
        "migration_live_results_test",
        CODE_ROOT / "update_migration_live_results.py",
    )
    live80 = _load_script(
        "live80_results_test",
        CODE_ROOT / "update_80gb_live_results.py",
    )
    block = live80.managed_block()
    assert "Server 80GB" in block
    assert "PENDING" in block
    existing = "# Existing 20GB table\n\n<!-- BEGIN 80GB LIVE RESULTS -->\nold\n<!-- END 80GB LIVE RESULTS -->\n"
    replacement = live80.replace_managed_block(existing, "<!-- BEGIN 80GB LIVE RESULTS -->\nnew\n<!-- END 80GB LIVE RESULTS -->")
    assert replacement.startswith("# Existing 20GB table")
    assert replacement.count("<!-- BEGIN 80GB LIVE RESULTS -->") == 1
    assert "\nnew\n" in replacement
    assert migration.preserve_80gb_section(replacement).endswith("<!-- END 80GB LIVE RESULTS -->")

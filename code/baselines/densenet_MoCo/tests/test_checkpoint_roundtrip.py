import torch
from types import SimpleNamespace

from densenet_MoCo.src.checkpoint import (
    capture_rng_state,
    load_checkpoint,
    load_encoder_q_only,
    restore_rng_state,
    save_checkpoint,
    save_encoder_q_only,
)
from densenet_MoCo.src.model import FrozenDenseNetHead, MoCoV2


def make_small_model():
    return MoCoV2(
        encoder_kwargs={
            "num_classes": 5,
            "num_init_features": 8,
            "growth_rate": 4,
            "block_config": (1, 1, 1, 1),
            "bn_size": 2,
        },
        projection_dim=6,
        projector_hidden_dim=8,
        queue_size=8,
    )


def test_moco_checkpoint_roundtrip_preserves_queue_and_optimizer(tmp_path):
    torch.manual_seed(42)
    model = make_small_model()
    optimizer = torch.optim.AdamW(model.query_parameters(), lr=1e-3)
    model.dequeue_and_enqueue(torch.randn(3, 6))
    path = tmp_path / "last.pt"
    save_checkpoint(path, model, optimizer, epoch=2, global_step=17,
                    config={"test": True}, rng_state={"torch": torch.get_rng_state()})

    restored = make_small_model()
    restored_optimizer = torch.optim.AdamW(restored.query_parameters(), lr=1e-3)
    payload = load_checkpoint(path, restored, restored_optimizer)

    assert payload["epoch"] == 2
    assert payload["global_step"] == 17
    assert restored.queue_pointer == model.queue_pointer
    assert torch.equal(restored.queue, model.queue)
    for left, right in zip(model.encoder_q.state_dict().values(), restored.encoder_q.state_dict().values()):
        assert torch.equal(left, right)
    assert restored_optimizer.state_dict()["param_groups"] == optimizer.state_dict()["param_groups"]


def test_encoder_q_only_roundtrip_loads_frozen_head(tmp_path):
    model = make_small_model()
    full = tmp_path / "final.pt"
    optimizer = torch.optim.AdamW(model.query_parameters(), lr=1e-3)
    save_checkpoint(full, model, optimizer, epoch=0, global_step=0, config={})
    encoder_only = tmp_path / "encoder_q_only.pt"
    save_encoder_q_only(encoder_only, model, full)

    head = FrozenDenseNetHead(
        encoder_kwargs={
            "num_classes": 5,
            "num_init_features": 8,
            "growth_rate": 4,
            "block_config": (1, 1, 1, 1),
            "bn_size": 2,
        }
    )
    load_encoder_q_only(encoder_only, head)
    assert all(not parameter.requires_grad for parameter in head.encoder.parameters())


def test_rng_roundtrip_restores_process_and_loader_generator():
    loader = SimpleNamespace(generator=torch.Generator().manual_seed(42))
    torch.manual_seed(42)
    state = capture_rng_state(loader)

    expected_torch = torch.rand(4)
    expected_loader = torch.rand(4, generator=loader.generator)
    _ = torch.rand(4)
    _ = torch.rand(4, generator=loader.generator)

    restore_rng_state(state, loader)
    assert torch.equal(torch.rand(4), expected_torch)
    assert torch.equal(torch.rand(4, generator=loader.generator), expected_loader)

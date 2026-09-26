import torch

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


def test_query_key_shapes_and_key_has_no_gradients():
    torch.manual_seed(42)
    model = make_small_model()
    model.train()
    view_q = torch.randn(2, 1, 32, 32, 32)
    view_k = torch.randn(2, 1, 32, 32, 32)

    logits, labels, query, key = model(view_q, view_k)
    logits[:, 0].sum().backward()

    assert query.shape == (2, 6)
    assert key.shape == (2, 6)
    assert logits.shape == (2, 9)
    assert labels.shape == (2,)
    assert any(parameter.grad is not None for parameter in model.encoder_q.parameters())
    assert all(parameter.grad is None for parameter in model.encoder_k.parameters())
    assert all(parameter.grad is None for parameter in model.projector_k.parameters())


def test_queue_updates_and_wraps():
    model = make_small_model()
    keys = torch.randn(2, 6)
    model.dequeue_and_enqueue(keys)
    assert model.queue_pointer == 2
    model.dequeue_and_enqueue(keys)
    model.dequeue_and_enqueue(keys)
    model.dequeue_and_enqueue(keys)
    assert model.queue_pointer == 0


def test_downstream_encoder_is_frozen_and_eval_mode():
    model = FrozenDenseNetHead(
        num_classes=5,
        encoder_kwargs={
            "num_classes": 5,
            "num_init_features": 8,
            "growth_rate": 4,
            "block_config": (1, 1, 1, 1),
            "bn_size": 2,
        },
    )
    model.train()

    assert not model.encoder.training
    assert model.classifier.training
    assert all(not parameter.requires_grad for parameter in model.encoder.parameters())
    assert all(parameter.requires_grad for parameter in model.classifier.parameters())

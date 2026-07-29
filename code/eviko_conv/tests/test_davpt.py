import torch

from eviko_conv.ext.vpt import prompt_class_mask, proxy_anchor_loss
from eviko_conv.heads import corn_class_probs_from_logits


def test_prompt_class_mask_covers_every_class_when_m_is_smaller_than_c():
    mask = prompt_class_mask(3, 5)
    assert mask.shape == (3, 5)
    assert torch.equal(mask.sum(dim=0), torch.ones(5, dtype=torch.long))
    assert torch.equal(
        mask,
        torch.tensor(
            [
                [1, 1, 0, 0, 0],
                [0, 0, 1, 1, 0],
                [0, 0, 0, 0, 1],
            ],
            dtype=torch.bool,
        ),
    )


def test_proxy_anchor_accepts_many_classes_per_guided_prompt():
    proxies = torch.randn(3, 8, requires_grad=True)
    samples = torch.randn(5, 8)
    labels = torch.arange(5)
    loss = proxy_anchor_loss(proxies, samples, labels, prompt_class_mask(3, 5))
    assert torch.isfinite(loss)
    loss.backward()
    assert proxies.grad is not None
    assert proxies.grad.abs().sum() > 0


def test_corn_probabilities_are_valid_k_class_distribution():
    probs = corn_class_probs_from_logits(torch.randn(7, 4))
    assert probs.shape == (7, 5)
    assert torch.all(probs >= 0)
    assert torch.allclose(probs.sum(dim=1), torch.ones(7), atol=1e-6)

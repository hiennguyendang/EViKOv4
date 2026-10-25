"""Image-dominant instance prompts for the controlled 3DINO ablation.

The generator is intentionally small and is evaluated only before block 0.
Later prompt updates are performed by the frozen Transformer's ordinary MHSA
and MLP residuals.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageDominantInstanceGenerator(nn.Module):
    """Generate nine image-conditioned slots for each semantic base prompt."""

    def __init__(self, dim: int, latent_dim: int = 128, slots: int = 9,
                 image_gate: float = 0.8, base_gate: float = 0.2):
        super().__init__()
        if dim < 1 or latent_dim < 1 or slots < 1:
            raise ValueError("dim, latent_dim and slots must be positive")
        if image_gate <= 0 or base_gate <= 0:
            raise ValueError("initial gate values must be positive")
        self.dim = int(dim)
        self.latent_dim = int(latent_dim)
        self.slots = int(slots)
        self.depthwise = nn.Conv3d(
            self.dim, self.dim, kernel_size=3, padding=1,
            groups=self.dim, bias=False,
        )
        self.pointwise = nn.Conv3d(
            self.dim, self.latent_dim, kernel_size=1, bias=False,
        )
        self.up = nn.Linear(self.latent_dim, self.dim, bias=True)
        self.slot_embeddings = nn.Parameter(torch.empty(self.slots, self.latent_dim))
        nn.init.trunc_normal_(self.slot_embeddings, std=0.02)
        initial = torch.tensor([float(image_gate), float(base_gate)]).log()
        self.gate_logits = nn.Parameter(initial)

    @property
    def gate(self) -> torch.Tensor:
        return torch.softmax(self.gate_logits, dim=0)

    def forward(self, patch_tokens: torch.Tensor,
                base_prompts: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Return [B, classes, slots, D] image-dominant instance prompts."""
        if patch_tokens.ndim != 3:
            raise ValueError(f"patch_tokens must be [B,N,D], got {tuple(patch_tokens.shape)}")
        batch, tokens, dim = patch_tokens.shape
        if dim != self.dim:
            raise ValueError(f"expected token dim {self.dim}, got {dim}")
        side = round(tokens ** (1.0 / 3.0))
        if side ** 3 != tokens:
            raise ValueError(f"patch token count must be a cube, got {tokens}")
        if base_prompts.ndim != 3 or base_prompts.shape[0] != batch:
            raise ValueError(
                "base_prompts must be [B,C,D] with the same batch as patch_tokens"
            )
        if base_prompts.shape[-1] != self.dim:
            raise ValueError("base prompt dimension does not match generator dimension")

        x = patch_tokens.transpose(1, 2).reshape(batch, dim, side, side, side)
        x = F.gelu(self.depthwise(x))
        x = F.gelu(self.pointwise(x))
        image_context = x.mean(dim=(2, 3, 4))
        image_context = image_context.unsqueeze(1) + self.slot_embeddings.unsqueeze(0)
        image_slots = self.up(image_context)

        image_slots = F.normalize(image_slots.float(), dim=-1).to(patch_tokens.dtype)
        base = F.normalize(base_prompts.float(), dim=-1).to(patch_tokens.dtype)
        gate = self.gate.to(device=patch_tokens.device, dtype=patch_tokens.dtype)
        mixed = (
            gate[0] * image_slots[:, None, :, :]
            + gate[1] * base[:, :, None, :]
        )
        # Functional LayerNorm keeps this generator free of another learned
        # affine branch that could compete with the semantic base prompt.
        instance = F.layer_norm(mixed, (self.dim,))
        stats = {
            "image_gate": gate[0].detach(),
            "base_gate": gate[1].detach(),
            "image_context_norm": image_context.detach().float().norm(dim=-1).mean(),
            "instance_norm": instance.detach().float().norm(dim=-1).mean(),
        }
        return instance, stats


def build_prompt_attention_mask(num_classes: int, instances_per_class: int,
                                real_tokens: int, device=None) -> torch.Tensor:
    """Build an SDPA mask for ``[bases, class-major instances, real tokens]``.

    True means an edge is allowed.  The base prompts stay at the beginning of
    the sequence, followed by the class-major instance prompts, so each class
    group is non-contiguous whenever ``instances_per_class`` is positive.
    """
    if num_classes < 1 or instances_per_class < 0 or real_tokens < 1:
        raise ValueError("invalid prompt-mask dimensions")
    prompt_count = num_classes * (1 + instances_per_class)
    total = prompt_count + real_tokens
    allowed = torch.zeros(total, total, dtype=torch.bool, device=device)

    # Every real-token query can see all keys, and every prompt query can see
    # all real tokens. Only prompt-to-prompt cross-class edges are blocked.
    allowed[prompt_count:, :] = True
    allowed[:, prompt_count:] = True
    for class_idx in range(num_classes):
        instance_start = num_classes + class_idx * instances_per_class
        group = torch.cat((
            torch.tensor([class_idx], device=device),
            torch.arange(
                instance_start,
                instance_start + instances_per_class,
                device=device,
            ),
        ))
        allowed[group[:, None], group[None, :]] = True
    return allowed


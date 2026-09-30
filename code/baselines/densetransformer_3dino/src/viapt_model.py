"""3DINO no-adapter ViaPT C3 with static DA-VPT-style metric proxies.

The three instance prompts are generated from initial image tokens and
propagated through train-only PCA.  The remaining two prompts are static
dataset-level anchors.  The B2-style metric objective is applied at block 0,
where those static anchors are actually inserted into attention.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from densetransformer.src.model import RawDeepPrompts
from eviko_conv.ext.viapt import ViaPTController
from .model import DenseTransformer3DINO


class _DomainPromptBank(nn.Module):
    """Keep only ViaPT's static domain prompts as trainable base parameters."""

    def __init__(self, initial, total_prompts: int, instance_prompts: int):
        super().__init__()
        self.prompt = nn.Parameter(initial)
        self.total_prompts = int(total_prompts)
        self.instance_prompts = int(instance_prompts)

    def layer(self, layer_idx: int, batch: int) -> torch.Tensor:
        del layer_idx  # C3 uses the static bank at layer 0; later inputs come from PCA.
        domain = self.prompt.unsqueeze(0).expand(batch, -1, -1)
        instance_slots = domain.new_zeros(
            batch, self.instance_prompts, domain.shape[-1]
        )
        return torch.cat([instance_slots, domain], dim=1)


class DenseTransformer3DINOViaPT(DenseTransformer3DINO):
    """Native 3DINO, no adapters, ViaPT C3, and static B2-style ML anchors."""

    def __init__(
        self,
        pretrained_path: str,
        num_classes: int = 5,
        num_prompts: int = 5,
        guided_prompts: int = 2,
        instance_prompts: int = 3,
        pca_dim: int = 128,
        pca_max_samples: int = 2048,
        sample_mode: str = "fixed",
        kl_beta: float = 0.01,
        ml_beta: float = 0.05,
        ml_lambda: float = 0.05,
        ml_margin: float = 0.1,
        ml_alpha: float = 32.0,
    ):
        if num_prompts != 5 or instance_prompts != 3:
            raise ValueError("ViaPT C3 run requires five total prompts and three instance prompts")
        if guided_prompts != num_prompts - instance_prompts:
            raise ValueError("static ViaPT metric proxies must match the two domain prompts")
        if pca_dim != 128 or kl_beta != 0.01 or sample_mode != "fixed":
            raise ValueError("the admitted ViaPT contract fixes PCA=128, KL beta=.01, sample=fixed")

        super().__init__(
            pretrained_path=pretrained_path,
            num_classes=num_classes,
            adapter_mode="none",
            prompt_mode="davpt",
            num_prompts=num_prompts,
            guided_prompts=guided_prompts,
            use_prompt_ml=True,
            ml_beta=ml_beta,
            ml_lambda=ml_lambda,
            ml_margin=ml_margin,
            ml_alpha=ml_alpha,
            ml_pool="mean",
            ml_last_n=1,
            task_grad_to_prompt=True,
            last_prompt_to_head=False,
            prompt_head_mode="cls",
        )

        # Reuse the seed-initialized last two prompt slots from the base model;
        # the first three are image-generated ViaPT slots, not learned anchors.
        initial_domain = self.raw_prompts.prompt[0, instance_prompts:, :].detach().clone()
        self.raw_prompts = _DomainPromptBank(
            initial_domain, total_prompts=num_prompts,
            instance_prompts=instance_prompts,
        )
        self.viapt_controller = ViaPTController(
            depth=self.depth,
            dim=self.dim,
            dp=16,
            prompt_len=num_prompts,
            mode="c3",
            pca_dim=pca_dim,
            sample_mode=sample_mode,
            memory="none",
            instance_prompt_len=instance_prompts,
        )
        self.viapt_controller.configure_schedule("one_phase", da_schedule="always")
        self.viapt_kl_beta = float(kl_beta)
        self.viapt_pca_max_samples = int(pca_max_samples)
        self.viapt_pca_info: dict = {}
        # C3 has static class proxies only at its initial block. Apply the
        # metric loss there, where those prompts enter the network.
        self._ml_active = {0}
        self.requires_checkpoint_extra_state = True

    @torch.no_grad()
    def collect_first_layer_prompt_output(self, image: torch.Tensor) -> torch.Tensor:
        """Collect layer-0 post-MHSA prompt output using the fixed ViaPT path."""
        batch = image.shape[0]
        e0 = self.backbone.patch_embed(image)
        tokens = torch.cat([self.backbone.cls_token.expand(batch, -1, -1), e0], dim=1)
        tokens = tokens + self.backbone.pos_embed
        block = self.backbone.blocks[0]
        base = self.raw_prompts.layer(0, batch)
        self.viapt_controller.begin_forward()
        prompt, _, _ = self.viapt_controller(0, e0, base, None)
        prompt_norm = block.norm1(prompt)
        token_norm = block.norm1(tokens)
        output = block.attn(torch.cat([prompt_norm, token_norm], dim=1))[:, :self.num_prompts]
        if block.ls1 is not None:
            output = block.ls1(output)
        return output.detach().float()

    def set_viapt_epoch(self, epoch: int) -> None:
        self.viapt_controller.set_epoch(epoch)

    def viapt_auxiliary_loss(self) -> torch.Tensor:
        return self.viapt_kl_beta * self.viapt_controller.kl_loss()

    def checkpoint_extra_state(self) -> dict:
        return {
            "viapt_pca": {
                name: tensor.detach().cpu().clone()
                for name, tensor in self.viapt_controller.pca.state_dict().items()
            },
            "viapt_pca_info": dict(self.viapt_pca_info),
        }

    def load_checkpoint_extra_state(self, value: dict) -> None:
        state = value.get("viapt_pca")
        if not isinstance(state, dict):
            raise RuntimeError("ViaPT checkpoint lacks train-only PCA state")
        self.viapt_controller.pca.load_state_dict(state, strict=True)
        if not bool(self.viapt_controller.pca.fitted):
            raise RuntimeError("ViaPT checkpoint PCA state is not marked fitted")
        self.viapt_pca_info = dict(value.get("viapt_pca_info", {}))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if not bool(self.viapt_controller.pca.fitted):
            raise RuntimeError("ViaPT PCA must be fitted on train data before forward")
        batch = image.shape[0]
        e0 = self.backbone.patch_embed(image)
        x = torch.cat([self.backbone.cls_token.expand(batch, -1, -1), e0], dim=1)
        x = x + self.backbone.pos_embed
        self.viapt_controller.begin_forward()
        self._ml_cache = []
        previous_prompt_output = None

        for layer_idx, block in enumerate(self.backbone.blocks):
            x_norm = block.norm1(x)
            base = self.raw_prompts.layer(layer_idx, batch)
            prompt, _, _ = self.viapt_controller(
                layer_idx, e0, base, None, prev_output=previous_prompt_output,
            )
            prompt_norm = block.norm1(prompt)
            prompted_attention = block.attn(torch.cat([prompt_norm, x_norm], dim=1))
            prompt_output = prompted_attention[:, :self.num_prompts]
            attention = prompted_attention[:, self.num_prompts:]
            if block.ls1 is not None:
                prompt_output = block.ls1(prompt_output)
                attention = block.ls1(attention)
            previous_prompt_output = prompt_output

            if self.use_prompt_ml and layer_idx in self._ml_active:
                # Raw prompts contain only the two static dataset-level anchors.
                proxy_norm = block.norm1(self.raw_prompts.prompt)
                proxy_q = block.attn.qkv(proxy_norm)[..., :self.dim]
                self._ml_cache.append((proxy_q, attention))

            x = x + attention
            mlp = block.mlp(block.norm2(x))
            if block.ls2 is not None:
                mlp = block.ls2(mlp)
            x = x + mlp

        x = self.backbone.norm(x)
        self._last_cls = x[:, 0].detach()
        return self.head(x[:, 0])


def build_viapt_model(cfg):
    kwargs = cfg.model_kwargs or {}
    return DenseTransformer3DINOViaPT(
        pretrained_path=cfg.pretrained_path,
        num_classes=cfg.num_classes,
        num_prompts=int(kwargs.get("num_prompts", 5)),
        guided_prompts=int(kwargs.get("guided_prompts", 2)),
        instance_prompts=int(kwargs.get("viapt_instance_prompts", 3)),
        pca_dim=int(kwargs.get("viapt_pca_dim", 128)),
        pca_max_samples=int(kwargs.get("viapt_pca_max_samples", 2048)),
        sample_mode=str(kwargs.get("viapt_sample_mode", "fixed")),
        kl_beta=float(kwargs.get("viapt_kl_beta", 0.01)),
        ml_beta=float(kwargs.get("ml_beta", 0.05)),
        ml_lambda=float(kwargs.get("ml_lambda", 0.05)),
        ml_margin=float(kwargs.get("ml_margin", 0.1)),
        ml_alpha=float(kwargs.get("ml_alpha", 32.0)),
    )

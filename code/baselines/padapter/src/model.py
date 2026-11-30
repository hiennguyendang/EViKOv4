"""PAdapter on the frozen native 3DINO ViT-L/24 backbone."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from densetransformer_3dino.src.native_peft import Native3DINOBase
from padapter.src.vendor.models.adapter import PAdapter


class Native3DINOPAdapter(Native3DINOBase):
    """Apply the upstream PAdapter bottleneck at every block's p_a_m location.

    The upstream image configuration uses ``cat_mode=x_p``,
    ``learn_mode=add``, ``local=p_a_m``, bottleneck 32 and scalar ``0.``.
    Here the same design is used with the native 3DINO sequence length
    (CLS + 1000 volume patches) and embedding width 1024.
    """

    method_name = "3dino_padapter"

    def __init__(
        self,
        pretrained_path: str,
        num_classes: int = 5,
        bottleneck: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(pretrained_path, num_classes)
        self.padapter_bottleneck = int(bottleneck)
        self.padapter_dropout = float(dropout)
        self.padapter_mode = "x_p"
        self.padapter_learn_mode = "add"
        self.padapter_location = "p_a_m"
        self.padapter_scalar = "0."
        self.sequence_length = int(self.backbone.pos_embed.shape[1])

        config = SimpleNamespace(
            d_model=self.dim,
            padapt_bottleneck=self.padapter_bottleneck,
            padapt_L_size=self.sequence_length,
            padapt_learn_mode=self.padapter_learn_mode,
            padapt_cat_mode=self.padapter_mode,
            padapt_scalar=self.padapter_scalar,
            ffn_adapter_init_option="lora",
        )
        self.padapt_blocks = nn.ModuleList(
            [
                PAdapter(
                    config,
                    dropout=self.padapter_dropout,
                    adapter_layernorm_option=None,
                )
                for _ in range(self.depth)
            ]
        )
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self._tokens(image)
        if x.shape[1] != self.sequence_length:
            raise ValueError(
                f"PAdapter prompt positions expect {self.sequence_length} tokens; "
                f"received {x.shape[1]}"
            )

        for block, padapter in zip(self.backbone.blocks, self.padapt_blocks):
            # Match upstream ViT image setting p_a_m: adapter+prompt before MHSA.
            x = padapter(x)
            x_norm = block.norm1(x)
            attention = self._native_attention(block, x_norm)
            if block.ls1 is not None:
                attention = block.ls1(attention)
            x = x + attention

            x_norm2 = block.norm2(x)
            mlp = block.mlp(x_norm2)
            if block.ls2 is not None:
                mlp = block.ls2(mlp)
            x = x + mlp

        return self.head(self.backbone.norm(x)[:, 0])


def build_model(cfg) -> Native3DINOPAdapter:
    kwargs = cfg.model_kwargs or {}
    return Native3DINOPAdapter(
        pretrained_path=cfg.pretrained_path,
        num_classes=cfg.num_classes,
        bottleneck=int(kwargs.get("padapter_bottleneck", 32)),
        dropout=float(kwargs.get("padapter_dropout", 0.0)),
    )

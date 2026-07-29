"""DenseTransformer-v3 adapters wrapped around the native 3DINO ViT backbone.

This is the requested backbone-only experiment.  The frozen transformer is the
native 3DINO ViT-L (including LayerScale and native 3D patch pretraining), while
the two trainable bypass branches are instantiated directly from v3's
``UnifiedDenseAdapter`` with its legacy settings:

* pre = Conv3D + channel attention; post = Conv3D + spatial attention;
* full-history concat over all tokens;
* legacy two-stage down projection and one Conv3D;
* post-dropout bus tap and adapter dropout 0.3.

No EViKO-v4 DenseBranch implementation is used here.
"""

import torch
import torch.nn as nn

from densetransformer.src.model import UnifiedDenseAdapter
from eviko_conv.backbone import build_3dino_backbone, inspect_3dino_ckpt


class DenseTransformer3DINO(nn.Module):
    def __init__(self, pretrained_path: str, num_classes: int = 5,
                 conv_dim: int = 16, window: int | None = None,
                 dropout_adapter: float = 0.3,
                 dense_mix: str = "concat"):
        super().__init__()
        if dense_mix not in {"concat", "weighted_sum"}:
            raise ValueError(f"dense_mix must be concat|weighted_sum, got {dense_mix}")
        meta = inspect_3dino_ckpt(pretrained_path)
        self.backbone, _ = build_3dino_backbone(
            pretrained_path,
            in_ch=1,
            patch=(12, 16, 16),
            num_patches=1000,
            frame_patch=12,
        )
        self.dim = int(meta["dim"])
        self.depth = int(meta["depth"])
        # v3 has window=depth=12, i.e. all earlier layers.  Preserve that
        # semantic invariant after swapping to the 24-block 3DINO backbone.
        self.window = self.depth if window is None or int(window) <= 0 else int(window)
        self.dense_mix = dense_mix
        if self.window > self.depth:
            raise ValueError(f"window={self.window} exceeds backbone depth={self.depth}")

        common = dict(
            D=self.dim,
            conv_dim=conv_dim,
            window_size=self.window,
            dropout_adapter=dropout_adapter,
            channel_reduction_ratio=2,
            spatial_kernel_size=7,
            use_pre_activation=True,
            use_post_activation=False,
            patch_size=(10, 10, 10),
            dense_mix=dense_mix,
            dense_token_scope="all",
            down_style="legacy_two_stage",
            conv_style="single",
            activation_style="legacy",
            bus_tap="post_dropout",
        )
        self.pre_adapters = nn.ModuleList([
            UnifiedDenseAdapter(mode="conv_channel", **common)
            for _ in range(self.depth)
        ])
        self.post_adapters = nn.ModuleList([
            UnifiedDenseAdapter(mode="conv_spatial", **common)
            for _ in range(self.depth)
        ])
        if dense_mix == "weighted_sum":
            # Same learned, zero-initialized (therefore initially uniform after
            # softmax) full-history mixer as DenseTransformer-v3.
            self.pre_dense_W = nn.Parameter(torch.zeros(self.depth, self.depth))
            self.post_dense_W = nn.Parameter(torch.zeros(self.depth, self.depth))
        else:
            self.register_parameter("pre_dense_W", None)
            self.register_parameter("post_dense_W", None)
        self.head = nn.Linear(self.dim, num_classes)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        # Frozen 3DINO is reconstructed from pretrained_path on every process;
        # checkpoints store only adapters/head plus optimizer/scheduler state.
        self.checkpoint_trainable_only = True

        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self.backbone.eval()
            self.pre_adapters.train()
            self.post_adapters.train()
            self.head.train()
        return self

    @staticmethod
    def _weighted_history(history: list, layer_idx: int, weights: torch.Tensor):
        if layer_idx == 0 or not history:
            return None
        n = len(history)
        alpha = torch.softmax(weights[layer_idx, :n], dim=0)
        mixed = alpha[0] * history[0]
        for previous_idx in range(1, n):
            mixed = mixed + alpha[previous_idx] * history[previous_idx]
        return mixed

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        bb = self.backbone
        x = bb.patch_embed(image)
        batch = x.shape[0]
        x = torch.cat([bb.cls_token.expand(batch, -1, -1), x], dim=1)
        x = x + bb.pos_embed

        history_pre, history_post = [], []
        for layer_idx, block in enumerate(bb.blocks):
            x_norm = block.norm1(x)
            dense_pre = (
                self._weighted_history(history_pre, layer_idx, self.pre_dense_W)
                if self.dense_mix == "weighted_sum" else None
            )
            a_pre, up_pre = self.pre_adapters[layer_idx](
                x_norm, history_pre, dense_in=dense_pre
            )
            history_pre.append(a_pre)

            attention = block.attn(x_norm)
            if block.ls1 is not None:
                attention = block.ls1(attention)
            x = x + attention + up_pre

            x_norm2 = block.norm2(x)
            dense_post = (
                self._weighted_history(history_post, layer_idx, self.post_dense_W)
                if self.dense_mix == "weighted_sum" else None
            )
            a_post, up_post = self.post_adapters[layer_idx](
                x_norm2, history_post, dense_in=dense_post
            )
            history_post.append(a_post)

            mlp = block.mlp(x_norm2)
            if block.ls2 is not None:
                mlp = block.ls2(mlp)
            x = x + mlp + up_post

            if len(history_pre) > self.window:
                history_pre = history_pre[-self.window:]
            if len(history_post) > self.window:
                history_post = history_post[-self.window:]

        x = bb.norm(x)
        return self.head(x[:, 0])


def build_model(cfg):
    kwargs = cfg.model_kwargs or {}
    return DenseTransformer3DINO(
        pretrained_path=cfg.pretrained_path,
        num_classes=cfg.num_classes,
        conv_dim=int(kwargs.get("conv_dim", 16)),
        window=kwargs.get("window"),
        dropout_adapter=float(kwargs.get("dropout_adapter", 0.3)),
        dense_mix=str(kwargs.get("dense_mix", "concat")),
    )

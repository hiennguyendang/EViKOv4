"""Isolated native-3DINO adapter ablations; shared production files stay untouched."""

from __future__ import annotations

import inspect
from torch import nn

from densetransformer.src.model import UnifiedDenseAdapter
from densetransformer_3dino.src.model import DenseTransformer3DINO


VARIANTS = {
    "two_adapters_no_densebus",
    "pre_adapter_dvpt_no_densebus",
    "dual_pre_adapter_densebus_concat",
}


class NoOpAdapter(nn.Module):
    """Keeps the original block loop intact where an experiment has no adapter."""

    def forward(self, x_norm, prev_as, dense_in=None, dense_self_weight=None):
        return None, 0.0


class ParallelPreAdapters(nn.Module):
    """Two adapter types at norm1, with independent concatenated histories."""

    def __init__(self, channel_adapter: nn.Module, spatial_adapter: nn.Module):
        super().__init__()
        self.channel_adapter = channel_adapter
        self.spatial_adapter = spatial_adapter

    def forward(self, x_norm, prev_as, dense_in=None, dense_self_weight=None):
        channel_history = [entry[0] for entry in prev_as]
        spatial_history = [entry[1] for entry in prev_as]
        channel_state, channel_up = self.channel_adapter(x_norm, channel_history)
        spatial_state, spatial_up = self.spatial_adapter(x_norm, spatial_history)
        return (channel_state, spatial_state), channel_up + spatial_up


class IsolatedDenseTransformer3DINO(DenseTransformer3DINO):
    """Native 3DINO with the three structural variants requested for R1."""

    def __init__(self, *args, structural_variant: str, **kwargs):
        if structural_variant not in VARIANTS:
            raise ValueError(f"unknown isolated structural variant: {structural_variant}")

        # The parent creates the native frozen backbone, prompt/head modules,
        # checkpoint metadata, and all standard 3DINO forward behavior. Its
        # adapter lists are disabled here and replaced with experiment-local
        # modules below.
        kwargs["adapter_mode"] = "none"
        super().__init__(*args, **kwargs)

        self.structural_variant = structural_variant
        self.adapter_mode = f"isolated:{structural_variant}"
        self.use_adapters = True

        adapter_common = {
            "D": self.dim,
            "conv_dim": int(kwargs.get("conv_dim", 16)),
            "dropout_adapter": float(kwargs.get("dropout_adapter", 0.3)),
            "channel_reduction_ratio": 2,
            "spatial_kernel_size": 7,
            "use_pre_activation": True,
            "use_post_activation": False,
            "patch_size": (10, 10, 10),
            "dense_mix": "concat",
            "dense_token_scope": "all",
            "down_style": "legacy_two_stage",
            "conv_style": "single",
            "activation_style": "legacy",
            "bus_tap": "post_dropout",
        }

        if structural_variant == "two_adapters_no_densebus":
            no_bus = {**adapter_common, "window_size": 0}
            self.pre_adapters = nn.ModuleList([
                UnifiedDenseAdapter(mode="conv_channel", **no_bus)
                for _ in range(self.depth)
            ])
            self.post_adapters = nn.ModuleList([
                UnifiedDenseAdapter(mode="conv_spatial", **no_bus)
                for _ in range(self.depth)
            ])
        elif structural_variant == "pre_adapter_dvpt_no_densebus":
            no_bus = {**adapter_common, "window_size": 0}
            self.pre_adapters = nn.ModuleList([
                UnifiedDenseAdapter(mode="conv_channel", **no_bus)
                for _ in range(self.depth)
            ])
            self.post_adapters = nn.ModuleList([NoOpAdapter() for _ in range(self.depth)])
        else:
            # Each adapter uses its own previous-layer bottlenecks; the wrapper
            # stores (channel_state, spatial_state) pairs in pre-history and
            # sums the two D-dimensional residuals at the old pre site.
            with_history = {**adapter_common, "window_size": self.window}
            self.pre_adapters = nn.ModuleList([
                ParallelPreAdapters(
                    UnifiedDenseAdapter(mode="conv_channel", **with_history),
                    UnifiedDenseAdapter(mode="conv_spatial", **with_history),
                )
                for _ in range(self.depth)
            ])
            self.post_adapters = nn.ModuleList([NoOpAdapter() for _ in range(self.depth)])


def build_model(cfg):
    model_kwargs = cfg.model_kwargs or {}
    accepted = set(inspect.signature(DenseTransformer3DINO.__init__).parameters)
    ctor_kwargs = {
        key: value for key, value in model_kwargs.items()
        if key in accepted and key not in {"self", "pretrained_path", "num_classes"}
    }
    structural_variant = model_kwargs.get("structural_variant")
    if structural_variant is None:
        raise ValueError("model_kwargs.structural_variant is required for the isolated trainer")
    return IsolatedDenseTransformer3DINO(
        pretrained_path=cfg.pretrained_path,
        num_classes=cfg.num_classes,
        structural_variant=structural_variant,
        **ctor_kwargs,
    )

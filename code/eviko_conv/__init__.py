"""EViKO-Conv: gói kiến trúc mới (conv-bypass adapter + dense inter-layer bus).

Đợt này mới hiện thực phần LÕI DENSE để debug độc lập:
  - config.DenseAdapterCfg
  - adapters.{QuickGELU, ChannelAttention3D, SpatialAttention3D, MultiScaleConv3d, DenseConvAdapter}
  - dense.{DenseBus, DenseBranch}

Các phần CORN / CLS-gating / VPT / BackboneAdapter sẽ code ở các đợt sau (xem A-D).
"""

from .config import DenseAdapterCfg
from .adapters import (
    QuickGELU,
    ChannelAttention3D,
    SpatialAttention3D,
    MultiScaleConv3d,
    DenseConvAdapter,
)
from .dense import DenseBus, DenseBranch

__all__ = [
    "DenseAdapterCfg",
    "QuickGELU",
    "ChannelAttention3D",
    "SpatialAttention3D",
    "MultiScaleConv3d",
    "DenseConvAdapter",
    "DenseBus",
    "DenseBranch",
]

"""Chọn branch class theo cfg (giữ lõi DenseBranch làm mặc định).

  adapter_variant='arc'         -> ArcDenseBranch  (v4.1/M1)
  conv_extra in {triplane,freqgate} -> ExtDenseBranch (v4.3/v4.4)
  mặc định                      -> DenseBranch (lõi, không đổi)
"""

from ..dense import DenseBranch


def build_branch(cfg, branch: str):
    if getattr(cfg, "adapter_variant", "dense") == "arc":
        from .arc import ArcDenseBranch
        return ArcDenseBranch(cfg, branch)
    if getattr(cfg, "conv_extra", "none") != "none":
        from .adapters_ext import ExtDenseBranch
        return ExtDenseBranch(cfg, branch)
    return DenseBranch(cfg, branch)

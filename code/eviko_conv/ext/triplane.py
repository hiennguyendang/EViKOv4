"""Tri-plane orthogonal global path (A1, TP-Mamba-inspired).

Standalone module. Depends ONLY on torch / torch.nn / torch.nn.functional.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TriPlaneBranch(nn.Module):
    """Tri-plane orthogonal global path parallel to local 3D conv (A1, TP-Mamba-inspired).

    Projects the 3D volume onto 3 orthogonal planes (axial/coronal/sagittal), processes each
    with a 2D conv, broadcasts back to 3D and fuses. Shape-preserving.
    """

    def __init__(self, channels: int, grid=(10, 10, 10)):
        super().__init__()
        self.channels = channels
        self.grid = grid  # reference grid only; actual D,H,W read from x at runtime

        def make_plane_conv():
            # Depthwise 3x3 conv (channels -> channels) + pointwise mixing, lightweight.
            return nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
                nn.Conv2d(channels, channels, kernel_size=1),
                nn.GELU(),
            )

        self.conv_axial = make_plane_conv()     # operates on (H, W) plane
        self.conv_coronal = make_plane_conv()   # operates on (D, W) plane
        self.conv_sagittal = make_plane_conv()  # operates on (D, H) plane

    def forward(self, x):  # x: (B, C, D, H, W) -> (B, C, D, H, W) same shape
        B, C, D, H, W = x.shape

        # Axial plane: pool over D -> (B, C, H, W)
        axial = x.mean(dim=2)                       # (B, C, H, W)
        axial = self.conv_axial(axial)              # (B, C, H, W)
        axial = axial.unsqueeze(2).expand(B, C, D, H, W)

        # Coronal plane: pool over H -> (B, C, D, W)
        coronal = x.mean(dim=3)                     # (B, C, D, W)
        coronal = self.conv_coronal(coronal)        # (B, C, D, W)
        coronal = coronal.unsqueeze(3).expand(B, C, D, H, W)

        # Sagittal plane: pool over W -> (B, C, D, H)
        sagittal = x.mean(dim=4)                    # (B, C, D, H)
        sagittal = self.conv_sagittal(sagittal)     # (B, C, D, H)
        sagittal = sagittal.unsqueeze(4).expand(B, C, D, H, W)

        # Fuse the three broadcast volumes by averaging (shape-preserving).
        out = (axial + coronal + sagittal) / 3.0
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    shapes = [(2, 16, 10, 10, 10), (2, 8, 4, 4, 4), (1, 16, 1, 1, 1)]
    for shp in shapes:
        B, C, D, H, W = shp
        m = TriPlaneBranch(channels=C)
        x = torch.randn(*shp, requires_grad=True)
        y = m(x)
        assert y.shape == x.shape, f"shape mismatch {y.shape} != {x.shape}"
        assert torch.isfinite(y).all(), f"non-finite output for {shp}"
        # verify differentiability
        y.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all(), f"bad grad for {shp}"
        print(f"  shape {shp} -> {tuple(y.shape)} OK")
    print("triplane OK")

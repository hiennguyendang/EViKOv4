"""Standalone Multi-Frequency Gated Conv for 3D features (A2 / MFGC).

Dependencies: torch, torch.nn, torch.nn.functional, math (nothing from eviko_conv).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _dct_ii_matrix(n: int, device, dtype) -> torch.Tensor:
    """Orthonormal DCT-II basis matrix of size (n, n) built with pure torch.

    Row k, col j: alpha(k) * cos(pi * (2j + 1) * k / (2n)),
    with alpha(0) = sqrt(1/n) and alpha(k>0) = sqrt(2/n).

    The matrix is orthonormal, so the inverse transform (DCT-III) equals its
    transpose. Handles n == 1, giving [[1.0]].
    """
    k = torch.arange(n, device=device, dtype=dtype).unsqueeze(1)  # (n, 1) freq index
    j = torch.arange(n, device=device, dtype=dtype).unsqueeze(0)  # (1, n) spatial index
    mat = torch.cos(math.pi * (2.0 * j + 1.0) * k / (2.0 * n))    # (n, n)
    alpha = torch.full((n, 1), math.sqrt(2.0 / n), device=device, dtype=dtype)
    alpha[0, 0] = math.sqrt(1.0 / n)
    return alpha * mat  # (n, n); mat[0] is all-ones so n==1 -> [[1.0]]


class FreqGatedConv3d(nn.Module):
    """Multi-Frequency Gated Conv for 3D features (A2/MFGC).

    Separable 3D DCT-II over spatial dims -> per-frequency-band channel gating
    (sigmoid) -> reweight coeffs -> inverse (DCT-III, orthonormal) -> 1x1x1 conv.
    Shape-preserving.
    """

    def __init__(self, channels: int, grid=(10, 10, 10)):
        super().__init__()
        self.channels = int(channels)
        self.grid = tuple(int(g) for g in grid)

        # Cache of DCT matrices keyed by (n, device_str, dtype) -> Tensor(n, n).
        # Built lazily for the ACTUAL runtime spatial sizes, not `grid`.
        self._dct_cache = {}

        # SE-style gate: cross-channel MLP fed by (mean, max) freq-magnitude stats.
        reduced = max(1, self.channels // 4)
        self.gate_fc1 = nn.Linear(2 * self.channels, reduced)
        self.gate_fc2 = nn.Linear(reduced, self.channels)

        # Final 1x1x1 mixing conv.
        self.proj = nn.Conv3d(self.channels, self.channels, kernel_size=1)

    def _get_dct(self, n: int, device, dtype) -> torch.Tensor:
        key = (n, str(device), dtype)
        mat = self._dct_cache.get(key)
        if mat is None:
            mat = _dct_ii_matrix(n, device, dtype)
            self._dct_cache[key] = mat
        return mat

    def _dct3(self, x, Cd, Ch, Cw):
        # Forward separable DCT-II along D, H, W. x: (B, C, D, H, W).
        x = torch.einsum("kd,bcdhw->bckhw", Cd, x)
        x = torch.einsum("lh,bckhw->bcklw", Ch, x)
        x = torch.einsum("mw,bcklw->bcklm", Cw, x)
        return x

    def _idct3(self, x, Cd, Ch, Cw):
        # Inverse = transpose of the orthonormal basis (contract the freq index).
        x = torch.einsum("kd,bckhw->bcdhw", Cd, x)
        x = torch.einsum("lh,bcdlw->bcdhw", Ch, x)
        x = torch.einsum("mw,bcdhm->bcdhw", Cw, x)
        return x

    def forward(self, x):  # (B, C, D, H, W) -> same shape
        b, c, d, h, w = x.shape
        Cd = self._get_dct(d, x.device, x.dtype)
        Ch = self._get_dct(h, x.device, x.dtype)
        Cw = self._get_dct(w, x.device, x.dtype)

        coeffs = self._dct3(x, Cd, Ch, Cw)  # (B, C, D, H, W) in frequency domain

        # Per-channel descriptor from frequency magnitudes: mean + max over freqs.
        mag = coeffs.abs().reshape(b, c, -1)      # (B, C, D*H*W)
        desc = torch.cat([mag.mean(dim=2), mag.amax(dim=2)], dim=1)  # (B, 2C)
        gate = torch.sigmoid(self.gate_fc2(F.relu(self.gate_fc1(desc))))  # (B, C)

        coeffs = coeffs * gate.view(b, c, 1, 1, 1)

        recon = self._idct3(coeffs, Cd, Ch, Cw)   # back to spatial domain
        return self.proj(recon)


if __name__ == "__main__":
    torch.manual_seed(0)
    for shape in [(2, 16, 10, 10, 10), (2, 8, 4, 4, 4), (1, 16, 1, 1, 1)]:
        m = FreqGatedConv3d(channels=shape[1], grid=(10, 10, 10))
        inp = torch.randn(*shape)
        out = m(inp)
        assert out.shape == inp.shape, f"shape {out.shape} != {inp.shape}"
        assert torch.isfinite(out).all(), f"non-finite output for {shape}"
        # differentiability check
        out.sum().backward()
    print("freqconv OK")

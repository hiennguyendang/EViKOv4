"""I-JEPA R1 downstream preprocessing copied from the supplied source tree.

The I-JEPA checkpoint was pretrained with foreground z-score normalization and
the multi-scale 3-D crop below.  This is intentionally kept separate from the
legacy TorchIO pipeline used by the older CNN/3DINO migration rows.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class ForegroundZScore:
    """Per-volume z-score using the foreground above the 20th percentile."""

    def __init__(self, fg_method: str = "percentile", p_bg: float = 20,
                 eps: float = 1e-6, clip: float = 5.0):
        self.fg_method = fg_method
        self.p_bg = p_bg
        self.eps = eps
        self.clip = clip

    def _foreground_mask(self, x: np.ndarray) -> np.ndarray:
        if self.fg_method == "nonzero":
            return x > self.eps
        # The supplied R1 source defaults to percentile.  Keep the same
        # fallback behavior for unsupported optional foreground methods.
        return x > np.percentile(x, self.p_bg)

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float32)
        values = x[self._foreground_mask(x)]
        if values.size == 0:
            values = x.reshape(-1)
        mean = float(values.mean())
        std = float(values.std())
        if std < self.eps:
            values = x.reshape(-1)
            mean = float(values.mean())
            std = float(values.std())
        x = (x - mean) / (std + self.eps)
        return np.clip(x, -self.clip, self.clip).astype(np.float32)


class RandomResizedCrop3D:
    """R1 crop: one isotropic scale in [0.5, 1.0], then trilinear resize."""

    def __init__(self, crop_size=(120, 160, 160), crop_scale=(0.5, 1.0),
                 fg_frac_tau=0.1, max_tries=10, p_bg=20):
        self.crop_size = tuple(int(value) for value in crop_size)
        self.crop_scale = (float(crop_scale[0]), float(crop_scale[1]))
        self.fg_frac_tau = float(fg_frac_tau)
        self.max_tries = int(max_tries)
        self.p_bg = p_bg

    @staticmethod
    def _rand(generator):
        return torch.rand(1, generator=generator).item()

    @staticmethod
    def _randint(high, generator):
        if high <= 1:
            return 0
        return int(torch.randint(0, high, (1,), generator=generator).item())

    def __call__(self, x):
        # Match the supplied source: no local seed means the worker's torch
        # RNG, which DataLoader seeds independently, supplies randomness.
        x = np.asarray(x, dtype=np.float32)
        _, depth, height, width = x.shape
        generator = None
        scale = self.crop_scale[0] + self._rand(generator) * (
            self.crop_scale[1] - self.crop_scale[0]
        )
        crop_d = max(1, min(depth, int(round(scale * depth))))
        crop_h = max(1, min(height, int(round(scale * height))))
        crop_w = max(1, min(width, int(round(scale * width))))

        threshold = np.percentile(x, self.p_bg)
        crop_volume = float(crop_d * crop_h * crop_w)
        best = None
        for _ in range(self.max_tries):
            top_d = self._randint(depth - crop_d + 1, generator)
            top_h = self._randint(height - crop_h + 1, generator)
            left_w = self._randint(width - crop_w + 1, generator)
            crop = x[:, top_d:top_d + crop_d,
                     top_h:top_h + crop_h,
                     left_w:left_w + crop_w]
            foreground_fraction = float((crop > threshold).sum()) / crop_volume
            if best is None or foreground_fraction > best[1]:
                best = ((top_d, top_h, left_w), foreground_fraction)
            if foreground_fraction >= self.fg_frac_tau:
                break
        else:
            best = (
                (max(0, (depth - crop_d) // 2),
                 max(0, (height - crop_h) // 2),
                 max(0, (width - crop_w) // 2)),
                best[1] if best else 0.0,
            )

        top_d, top_h, left_w = best[0]
        crop = x[:, top_d:top_d + crop_d,
                 top_h:top_h + crop_h,
                 left_w:left_w + crop_w]
        tensor = torch.from_numpy(np.ascontiguousarray(crop)).unsqueeze(0)
        tensor = F.interpolate(
            tensor, size=self.crop_size, mode="trilinear", align_corners=False
        )
        return tensor.squeeze(0).numpy().astype(np.float32)


class RandomFlip3D:
    def __init__(self, flip_axis: int = -3, probability: float = 0.5):
        self.flip_axis = flip_axis
        self.probability = probability

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float32)
        if torch.rand(1).item() < self.probability:
            x = np.flip(x, axis=self.flip_axis)
        return np.ascontiguousarray(x, dtype=np.float32)


class Compose:
    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, x):
        for transform in self.transforms:
            x = transform(x)
        return x


class ToTensor3D:
    def __call__(self, x):
        if isinstance(x, torch.Tensor):
            return x.float()
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))


def build_transforms():
    """Return the exact R1 train/eval transform pair from the source repo."""
    train = Compose([
        ForegroundZScore(),
        RandomResizedCrop3D(crop_size=(120, 160, 160), crop_scale=(0.5, 1.0)),
        RandomFlip3D(flip_axis=-3),
        ToTensor3D(),
    ])
    evaluate = Compose([ForegroundZScore(), ToTensor3D()])
    return train, evaluate

"""Peak CUDA memory tracking for the DenseNet-MoCo SSL loop.

This utility deliberately records both allocated and reserved memory. It does
not own AMP or the training loop; the caller must run the same BF16/SSL path
that will be used for the actual experiment.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PeakMemoryStats:
    """Peak PyTorch CUDA allocator values captured after a measured region."""

    allocated_bytes: int
    reserved_bytes: int

    @property
    def allocated_gb(self) -> float:
        return self.allocated_bytes / (1024 ** 3)

    @property
    def reserved_gb(self) -> float:
        return self.reserved_bytes / (1024 ** 3)

    def as_dict(self) -> dict:
        return {
            "allocated_bytes": self.allocated_bytes,
            "reserved_bytes": self.reserved_bytes,
            "allocated_gb": self.allocated_gb,
            "reserved_gb": self.reserved_gb,
        }


def _cuda_device(device) -> torch.device:
    resolved = torch.device(device)
    if resolved.type != "cuda":
        raise ValueError(f"Peak CUDA memory requires a CUDA device, got {resolved}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    return resolved


def reset_peak_memory(device) -> None:
    """Reset allocator counters before one measured SSL region."""

    resolved = _cuda_device(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(resolved)


def capture_peak_memory(device, synchronize: bool = True) -> PeakMemoryStats:
    """Capture allocated and reserved peak memory for a measured SSL region."""

    resolved = _cuda_device(device)
    if synchronize:
        torch.cuda.synchronize(resolved)
    return PeakMemoryStats(
        allocated_bytes=int(torch.cuda.max_memory_allocated(resolved)),
        reserved_bytes=int(torch.cuda.max_memory_reserved(resolved)),
    )


class PeakMemoryTracker:
    """Small explicit lifecycle helper for preflight and full-run measurement."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.stats = None

    def start(self) -> None:
        reset_peak_memory(self.device)
        self.stats = None

    def stop(self) -> PeakMemoryStats:
        self.stats = capture_peak_memory(self.device)
        return self.stats


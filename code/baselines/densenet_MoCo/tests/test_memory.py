import pytest
import torch

from densenet_MoCo.src.memory import PeakMemoryStats, PeakMemoryTracker


def test_peak_memory_stats_serializes_both_allocator_values():
    stats = PeakMemoryStats(2 * 1024 ** 3, 3 * 1024 ** 3)
    payload = stats.as_dict()

    assert payload["allocated_bytes"] == 2 * 1024 ** 3
    assert payload["reserved_bytes"] == 3 * 1024 ** 3
    assert payload["allocated_gb"] == pytest.approx(2.0)
    assert payload["reserved_gb"] == pytest.approx(3.0)


def test_tracker_rejects_cpu_measurement():
    tracker = PeakMemoryTracker(torch.device("cpu"))
    with pytest.raises(ValueError):
        tracker.start()

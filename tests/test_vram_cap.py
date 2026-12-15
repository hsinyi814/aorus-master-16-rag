"""Allocation loop of the simulated VRAM cap, with a fake GPU (no CUDA needed)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("simulate_vram_cap", ROOT / "scripts/simulate_vram_cap.py")
cap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cap)
MiB = cap.MiB


class FakeGpu:
    def __init__(self, free_mib, largest_block_mib=None):
        self.free = free_mib * MiB
        self.largest = (largest_block_mib or free_mib) * MiB

    def malloc(self, n):
        if n > self.free or n > self.largest:
            return None
        self.free -= n
        return n


def test_leaves_requested_memory():
    gpu = FakeGpu(15_000)
    held = cap.fill_until(lambda: gpu.free, gpu.malloc, 4096 * MiB)
    assert held
    assert 4096 * MiB <= gpu.free <= 4096 * MiB + 8 * MiB


def test_fragmented_memory_still_fills():
    # No single block over 100 MiB: the loop must shrink its block size instead of stopping.
    gpu = FakeGpu(6_000, largest_block_mib=100)
    cap.fill_until(lambda: gpu.free, gpu.malloc, 4096 * MiB)
    assert gpu.free <= 4096 * MiB + 8 * MiB


def test_nothing_held_when_already_below_target():
    gpu = FakeGpu(3_000)
    assert cap.fill_until(lambda: gpu.free, gpu.malloc, 4096 * MiB) == []
    assert gpu.free == 3_000 * MiB

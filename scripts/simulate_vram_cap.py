"""Simulate a smaller GPU by holding all but N MiB of VRAM.

Run it in the background, then run the GPU evaluations: they can only use the
memory that is left. An out-of-memory failure means the system does not fit.
Stop it with SIGTERM or Ctrl+C; it then writes a JSON summary.

This checks memory only. A real 4 GB card also has fewer cores and less memory
bandwidth, so speed measured on a larger GPU does not carry over.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Callable, Optional

MiB = 1024 * 1024


def fill_until(free_bytes: Callable[[], int], allocate: Callable[[int], Optional[object]],
               leave_bytes: int, chunk_bytes: int = 256 * MiB, min_chunk_bytes: int = 2 * MiB,
               tolerance_bytes: int = 8 * MiB) -> list:
    """Allocate blocks until free memory is at most leave_bytes + tolerance_bytes.

    allocate(n) returns a handle, or None when the allocation failed. Blocks are
    halved after a failure so fragmentation cannot stop the fill early.
    """
    held = []
    chunk = chunk_bytes
    while True:
        excess = free_bytes() - leave_bytes
        if excess <= tolerance_bytes:
            return held
        size = min(chunk, excess - excess % min_chunk_bytes)
        if size < min_chunk_bytes:
            return held
        handle = allocate(size)
        if handle is None:
            if chunk <= min_chunk_bytes:
                return held
            chunk //= 2
            continue
        held.append(handle)


def _load_cudart() -> ctypes.CDLL:
    cuda_path = os.environ.get("CUDA_PATH")
    if os.name == "nt" and cuda_path and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(os.path.join(cuda_path, "bin"))
    names = ["libcudart.so.12", "libcudart.so", "cudart64_12.dll"]
    found = ctypes.util.find_library("cudart")
    if found:
        names.append(found)
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    sys.exit("libcudart not found. On Linux/Colab run this through scripts/run_linux.sh, "
             "which sets LD_LIBRARY_PATH.")


class Cuda:
    def __init__(self) -> None:
        self.lib = _load_cudart()
        self._check(self.lib.cudaSetDevice(0), "cudaSetDevice")

    @staticmethod
    def _check(code: int, what: str) -> None:
        if code != 0:
            raise RuntimeError(f"{what} failed with CUDA error {code}")

    def mem(self) -> tuple[int, int]:
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self._check(self.lib.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)), "cudaMemGetInfo")
        return free.value, total.value

    def malloc(self, nbytes: int) -> Optional[ctypes.c_void_p]:
        ptr = ctypes.c_void_p()
        if self.lib.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes)) == 0:
            return ptr
        self.lib.cudaGetLastError()  # clear the failed allocation's error
        return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--leave-mib", type=int, default=4096, help="VRAM left for everything else")
    p.add_argument("--ready", type=Path, required=True, help="written once the memory is held")
    p.add_argument("--out", type=Path, required=True, help="summary written on exit")
    p.add_argument("--interval", type=float, default=0.05, help="sampling interval in seconds")
    a = p.parse_args()

    if os.environ.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY"):
        sys.exit("Unset GGML_CUDA_ENABLE_UNIFIED_MEMORY: it lets llama.cpp spill into system RAM.")

    cuda = Cuda()
    free0, total = cuda.mem()
    leave = a.leave_mib * MiB
    if free0 < leave:
        sys.exit(f"Only {free0 // MiB} MiB free; cannot leave {a.leave_mib} MiB.")
    held = fill_until(lambda: cuda.mem()[0], cuda.malloc, leave)
    free_after, _ = cuda.mem()
    ready = {
        "gpu_total_mib": total // MiB,
        "free_before_hold_mib": free0 // MiB,
        "leave_target_mib": a.leave_mib,
        "free_after_hold_mib": free_after // MiB,
        "held_blocks": len(held),
    }
    a.ready.parent.mkdir(parents=True, exist_ok=True)
    a.ready.write_text(json.dumps(ready, indent=2), encoding="utf-8")
    print(json.dumps(ready), flush=True)

    stop = False

    def on_signal(*_: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    start, samples, min_free = time.time(), 0, free_after
    while not stop:
        free, _ = cuda.mem()
        min_free = min(min_free, free)
        samples += 1
        time.sleep(a.interval)

    summary = {
        **ready,
        "min_free_during_run_mib": min_free // MiB,
        "peak_used_by_system_mib": (free_after - min_free) // MiB,
        "never_ran_out": min_free > 0,
        "samples": samples,
        "duration_s": round(time.time() - start, 1),
        "caveat": ("Simulated cap: everything except the left-over memory was held by this process. "
                   "Checks memory only; speed on a physical 4 GB card will differ. Sampling may miss "
                   "short spikes, but an allocation that does not fit makes the run fail."),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Shared helpers for GPU microbenchmarks."""

import statistics
from collections.abc import Callable

import torch

# ridgepoint dtype name -> (torch storage dtype, allow TF32 in matmuls)
DTYPES = {
    "fp32": (torch.float32, False),
    "tf32": (torch.float32, True),
    "bf16": (torch.bfloat16, False),
    "fp16": (torch.float16, False),
}

# Larger than the L2 cache of any current NVIDIA GPU (H100: 50 MB).
_L2_FLUSH_BYTES = 256 * 1024 * 1024


def set_dtype(name: str) -> torch.dtype:
    """Return the torch dtype for a ridgepoint dtype name and configure TF32 accordingly."""
    dtype, allow_tf32 = DTYPES[name]
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    return dtype


def cuda_time(fn: Callable[[], object], warmup: int = 10, iters: int = 50, flush_l2: bool = True) -> float:
    """Median time of one fn() call in seconds, measured with CUDA events.

    Flushing L2 before each call makes every run read its operands from HBM, which is
    what the roofline model assumes.
    """
    flush = torch.empty(_L2_FLUSH_BYTES, dtype=torch.uint8, device="cuda") if flush_l2 else None
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        if flush is not None:
            flush.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / 1e3)
    return statistics.median(times)

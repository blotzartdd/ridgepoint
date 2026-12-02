"""Shared helpers for GPU microbenchmarks."""

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass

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


@dataclass
class Timing:
    """Median time of one call, and the GPU state sampled while the timed calls ran."""

    time_s: float
    # Empty when NVML is unavailable (torch reads them through pynvml).
    sm_clock_mhz: int | str = ""
    power_w: float | str = ""


def cuda_time(
    fn: Callable[[], object], warmup_s: float = 1.0, iters: int = 50, flush_l2: bool = True
) -> Timing:
    """Median time of one fn() call in seconds, measured with CUDA events.

    Warming up for a fixed time rather than a fixed count brings every shape to the steady
    clock that a power-limited GPU (T4: 70 W) holds under sustained load, which is what a
    training run sees; short shapes would otherwise be timed at boost clock. The timed calls
    are queued without syncing in between, so the GPU does not idle and cool down.

    Flushing L2 before each call makes every run read its operands from HBM, which is
    what the roofline model assumes.
    """
    flush = torch.empty(_L2_FLUSH_BYTES, dtype=torch.uint8, device="cuda") if flush_l2 else None
    start = time.perf_counter()
    while time.perf_counter() - start < warmup_s:
        for _ in range(10):
            fn()
        torch.cuda.synchronize()

    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for begin, end in events:
        if flush is not None:
            flush.zero_()
        begin.record()
        fn()
        end.record()
    sm_clock_mhz, power_w = _gpu_state()  # the GPU is still working through the queue
    torch.cuda.synchronize()
    times = [begin.elapsed_time(end) / 1e3 for begin, end in events]
    return Timing(statistics.median(times), sm_clock_mhz, power_w)


def _gpu_state() -> tuple[int | str, float | str]:
    try:
        return torch.cuda.clock_rate(), round(torch.cuda.power_draw() / 1e3, 1)  # mW -> W
    except Exception:
        return "", ""

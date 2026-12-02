"""Measure achievable HBM bandwidth with streaming kernels, to calibrate `[efficiency] memory`.

Sweeps the tensor size for three kernels that do no meaningful math:
- copy:   dst = src          (reads N, writes N bytes)
- add:    c = a + b          (reads 2N, writes N bytes)
- reduce: s = sum(x)         (reads N bytes, writes one element)

Large sizes give the sustained bandwidth; small sizes show the fixed per-kernel cost,
which is what `[efficiency] kernel_overhead_us` models. Writes one CSV row per kernel and size.

    python bench/bandwidth.py --dtype bf16 --out results/bandwidth_l4_bf16.csv
"""

import argparse
import csv
from pathlib import Path

import torch

from common import DTYPES, cuda_time, set_dtype

# Bytes per tensor: 64 KiB to 1 GiB in powers of 4.
SIZES = [64 * 1024 * 4**i for i in range(8)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dtype", choices=DTYPES, default="bf16")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    dtype = set_dtype(args.dtype)
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    gpu = torch.cuda.get_device_name()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with args.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["gpu", "dtype", "kernel", "tensor_bytes", "bytes_moved", "time_s", "gb_s", "sm_clock_mhz", "power_w"]
        )
        for size in SIZES:
            n = size // elem_bytes
            a = torch.randn(n, dtype=dtype, device="cuda")
            b = torch.randn(n, dtype=dtype, device="cuda")
            c = torch.empty_like(a)
            s = torch.empty((), dtype=dtype, device="cuda")
            kernels = {
                "copy": (lambda: c.copy_(a), 2 * size),
                "add": (lambda: torch.add(a, b, out=c), 3 * size),
                "reduce": (lambda: torch.sum(a, dim=0, out=s), size + elem_bytes),
            }
            for name, (fn, moved) in kernels.items():
                r = cuda_time(fn, iters=args.iters)
                gb_s = moved / r.time_s / 1e9
                writer.writerow(
                    [gpu, args.dtype, name, size, moved, f"{r.time_s:.9g}", f"{gb_s:.4g}", r.sm_clock_mhz, r.power_w]
                )
                print(
                    f"{name:<7} {size / 2**20:10.2f} MiB  {r.time_s * 1e6:10.1f} us  {gb_s:8.1f} GB/s"
                    f"  {r.sm_clock_mhz:>5} MHz  {r.power_w:>5} W"
                )
            del a, b, c


if __name__ == "__main__":
    main()

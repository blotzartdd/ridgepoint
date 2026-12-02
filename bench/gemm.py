"""Measure [m, k] x [k, n] GEMMs for comparison with `ridgepoint gemm`.

Sweeps square shapes (compute-bound at large sizes) and skinny shapes with small m, like
the per-token matmuls in decode (memory-bound). Writes one CSV row per shape.

    python bench/gemm.py --dtype bf16 --out results/gemm_l4_bf16.csv
"""

import argparse
import csv
from pathlib import Path

import torch

from common import DTYPES, cuda_time, set_dtype


def shapes() -> list[tuple[int, int, int]]:
    square = [(s, s, s) for s in (256, 512, 1024, 2048, 4096, 8192, 16384)]
    skinny = [(m, k, k) for k in (4096, 8192) for m in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)]
    return square + skinny


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dtype", choices=DTYPES, default="bf16")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    dtype = set_dtype(args.dtype)
    gpu = torch.cuda.get_device_name()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with args.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["gpu", "dtype", "m", "k", "n", "time_s", "tflops"])
        for m, k, n in shapes():
            a = torch.randn(m, k, dtype=dtype, device="cuda")
            b = torch.randn(k, n, dtype=dtype, device="cuda")
            t = cuda_time(lambda: torch.matmul(a, b), iters=args.iters)
            tflops = 2 * m * k * n / t / 1e12
            writer.writerow([gpu, args.dtype, m, k, n, f"{t:.9g}", f"{tflops:.4g}"])
            print(f"{m:>6} x {k:>6} x {n:>6}  {t * 1e6:10.1f} us  {tflops:8.2f} TFLOP/s")


if __name__ == "__main__":
    main()

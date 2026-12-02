"""Measure fused attention (`scaled_dot_product_attention`) for prefill and decode shapes.

Prefill is causal self-attention over q_len = kv_len tokens. Decode is one query per
sequence attending to kv_len cached keys. Shapes cover multi-head attention (GPT-2 small:
12 heads of 64), grouped-query attention (Llama-3 8B: 32 query and 8 KV heads of 128), and
the same 32 query heads without GQA, for comparison.

Each row records the fused backend that ran it (flash or efficient). Shapes that no fused
backend supports on this GPU are skipped: the math backend materializes the score matrix,
which the model's FlashAttention-style traffic count does not describe.

    python bench/attention.py --dtype bf16 --out results/attention_l4_bf16.csv
"""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from common import DTYPES, cuda_time, set_dtype

# name -> (query heads, KV heads, head dim). llama3-8b-mha has Llama's query heads without
# GQA: if a kernel reads K and V once per query head, it runs as fast as llama3-8b.
HEADS = {"gpt2": (12, 12, 64), "llama3-8b": (32, 8, 128), "llama3-8b-mha": (32, 32, 128)}
BACKENDS = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION}


def shapes() -> list[tuple[str, int, int, int]]:
    """(mode, batch, q_len, kv_len)."""
    prefill = [("prefill", b, s, s) for b in (1, 4) for s in (256, 512, 1024, 2048, 4096)]
    decode = [("decode", b, 1, s) for b in (1, 8, 32) for s in (512, 1024, 2048, 4096, 8192)]
    return prefill + decode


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
        writer.writerow([
            "gpu", "dtype", "heads", "mode", "batch", "n_heads", "n_kv_heads", "head_dim",
            "q_len", "kv_len", "causal", "backend", "time_s", "sm_clock_mhz", "power_w",
        ])  # fmt: skip
        for heads, (hq, hkv, hd) in HEADS.items():
            for mode, b, q_len, kv_len in shapes():
                q = torch.randn(b, hq, q_len, hd, dtype=dtype, device="cuda")
                k = torch.randn(b, hkv, kv_len, hd, dtype=dtype, device="cuda")
                v = torch.randn_like(k)
                causal = mode == "prefill"
                kwargs = {"is_causal": causal, "enable_gqa": hq != hkv}

                def run() -> torch.Tensor:
                    return F.scaled_dot_product_attention(q, k, v, **kwargs)

                # Entering the backend context once keeps its CPU cost out of the timed loop.
                for backend, sdp in BACKENDS.items():
                    with sdpa_kernel(sdp):
                        try:
                            run()
                        except RuntimeError:
                            continue
                        r = cuda_time(run, iters=args.iters)
                    break
                else:
                    print(f"{heads:<14} {mode:<8} b={b:<3} q={q_len:<5} kv={kv_len:<5} skipped: no fused backend")
                    continue

                writer.writerow([
                    gpu, args.dtype, heads, mode, b, hq, hkv, hd, q_len, kv_len, causal, backend,
                    f"{r.time_s:.9g}", r.sm_clock_mhz, r.power_w,
                ])  # fmt: skip
                print(
                    f"{heads:<14} {mode:<8} b={b:<3} q={q_len:<5} kv={kv_len:<5} {backend:<9}"
                    f" {r.time_s * 1e6:10.1f} us  {r.sm_clock_mhz:>5} MHz  {r.power_w:>5} W"
                )


if __name__ == "__main__":
    main()

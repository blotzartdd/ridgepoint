"""Measure whole training steps, prefill and decode steps, for comparison with `ridgepoint predict`.

Builds a plain PyTorch decoder from a configs/models/*.toml file, implemented the way the
model assumes: one kernel per op with no cross-op fusion, fused attention (SDPA), no
activation recomputation, and mixed-precision AdamW (fp16 weights and gradients, fp32
master weights and moments). Weights are random; only the time matters.

- train:   forward, cross-entropy, backward and AdamW over batch x seq_len tokens;
- prefill: forward over whole prompts, logits for the last position only, no KV cache;
- decode:  one new token per sequence on top of seq_len cached tokens, writing its K and V
           into a preallocated cache. Timed in eager mode and replayed as a CUDA graph,
           which removes the CPU cost of launching each kernel.

Each row also records the peak memory allocated, to compare with the model's weights +
KV-cache estimate. Shapes that run out of memory are skipped.

    python bench/e2e.py --dtype fp16 --out results/t4/e2e_fp16.csv
"""

import argparse
import csv
import tomllib
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from common import DTYPES, cuda_time, set_dtype

CONFIGS = Path(__file__).resolve().parent.parent / "configs/models"

# config stem -> {mode: [(batch, seq_len)]}. For decode, seq_len is the number of cached tokens.
SWEEPS = {
    "gpt2_small": {
        "train": [(b, s) for s in (256, 1024) for b in (1, 2, 4, 8)],
        "prefill": [(b, s) for s in (128, 512, 1024) for b in (1, 8)],
        "decode": [(b, s) for s in (255, 1023) for b in (1, 4, 16, 64, 256)],
    },
    # 1.24B parameters need about 20 GB for AdamW state, more than a 16 GB T4: no training.
    "llama3_2_1b": {
        "prefill": [(b, s) for s in (512, 2048) for b in (1, 4)],
        "decode": [(b, s) for s in (511, 2047) for b in (1, 4, 16, 64)],
    },
}


class Block(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        d, ff, bias = cfg["d_model"], cfg["d_ff"], cfg.get("bias", False)
        self.n_heads, self.n_kv_heads = cfg["n_heads"], cfg["n_kv_heads"]
        self.head_dim = d // self.n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        norm = nn.LayerNorm if cfg["norm"] == "layernorm" else nn.RMSNorm
        self.swiglu = cfg["mlp"] == "swiglu"

        self.attn_norm = norm(d)
        self.qkv = nn.Linear(d, d + 2 * self.kv_dim, bias=bias)
        self.out = nn.Linear(d, d, bias=bias)
        self.mlp_norm = norm(d)
        self.up = nn.Linear(d, 2 * ff if self.swiglu else ff, bias=bias)
        self.down = nn.Linear(ff, d, bias=bias)

    def forward(self, x: torch.Tensor, rope: tuple | None, cache: tuple | None, pos: int) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.attn_norm(x)).split([d, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if rope is not None:
            q, k = apply_rope(q, rope), apply_rope(k, rope)
        if cache is not None:
            k_cache, v_cache = cache
            k_cache[:, :, pos : pos + t] = k
            v_cache[:, :, pos : pos + t] = v
            k, v = k_cache[:, :, : pos + t], v_cache[:, :, : pos + t]
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=cache is None, enable_gqa=self.n_heads != self.n_kv_heads
        )
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))

        h = self.up(self.mlp_norm(x))
        if self.swiglu:
            gate, up = h.chunk(2, dim=-1)
            h = F.silu(gate) * up
        else:
            h = F.gelu(h, approximate="tanh")
        return x + self.down(h)


def apply_rope(x: torch.Tensor, rope: tuple) -> torch.Tensor:
    cos, sin = rope
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


def rope_table(start: int, length: int, head_dim: int, dtype: torch.dtype) -> tuple:
    inv_freq = 1.0 / (500000.0 ** (torch.arange(0, head_dim, 2, device="cuda") / head_dim))
    angles = torch.outer(torch.arange(start, start + length, device="cuda"), inv_freq)
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


class Decoder(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        d = cfg["d_model"]
        self.cfg = cfg
        self.emb = nn.Embedding(cfg["vocab_size"], d)
        self.pos = nn.Embedding(cfg["learned_positions"], d) if "learned_positions" in cfg else None
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg["n_layers"]))
        self.norm = nn.LayerNorm(d) if cfg["norm"] == "layernorm" else nn.RMSNorm(d)
        self.lm_head = None if cfg.get("tied_embeddings") else nn.Linear(d, cfg["vocab_size"], bias=False)

    def forward(
        self, tokens: torch.Tensor, rope: tuple | None, positions: torch.Tensor | None,
        caches: list | None = None, pos: int = 0, last_only: bool = False,
    ) -> torch.Tensor:  # fmt: skip
        x = self.emb(tokens)
        if self.pos is not None:
            x = x + self.pos(positions)
        for i, layer in enumerate(self.layers):
            x = layer(x, rope, caches[i] if caches else None, pos)
        x = self.norm(x)
        if last_only:
            x = x[:, -1]
        return F.linear(x, self.emb.weight if self.lm_head is None else self.lm_head.weight)


def make_step(model: Decoder, mode: str, batch: int, seq_len: int, dtype: torch.dtype) -> Callable[[], object]:
    """A function that runs one step; all inputs and buffers are allocated here, untimed."""
    cfg = model.cfg
    vocab, head_dim = cfg["vocab_size"], cfg["d_model"] // cfg["n_heads"]
    q_len, start = (1, seq_len) if mode == "decode" else (seq_len, 0)
    tokens = torch.randint(vocab, (batch, q_len), device="cuda")
    positions = torch.arange(start, start + q_len, device="cuda") if model.pos is not None else None
    rope = None if model.pos is not None else rope_table(start, q_len, head_dim, dtype)

    if mode == "prefill":
        return lambda: model(tokens, rope, positions, last_only=True)

    if mode == "decode":
        shape = (batch, cfg["n_kv_heads"], seq_len + 1, head_dim)
        caches = [
            (torch.zeros(shape, dtype=dtype, device="cuda"), torch.zeros(shape, dtype=dtype, device="cuda"))
            for _ in model.layers
        ]
        return lambda: model(tokens, rope, positions, caches, pos=seq_len)

    targets = torch.randint(vocab, (batch, seq_len), device="cuda")
    params = list(model.parameters())
    master = [p.detach().float() for p in params]
    for m in master:
        m.grad = torch.zeros_like(m)
    optimizer = torch.optim.AdamW(master, lr=1e-4, fused=True)

    def train_step() -> None:
        logits = model(tokens, rope, positions)
        F.cross_entropy(logits.view(-1, vocab), targets.view(-1)).backward()
        torch._foreach_copy_([m.grad for m in master], [p.grad for p in params])
        optimizer.step()
        with torch.no_grad():
            torch._foreach_copy_(params, master)
        model.zero_grad(set_to_none=True)

    return train_step


def as_cuda_graph(step: Callable[[], object]) -> Callable[[], object]:
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    return graph.replay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dtype", choices=DTYPES, default="bf16")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=SWEEPS, default=list(SWEEPS))
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    dtype = set_dtype(args.dtype)
    gpu = torch.cuda.get_device_name()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with args.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "gpu", "dtype", "model", "mode", "batch", "seq_len", "cuda_graph",
            "time_s", "tokens_per_s", "peak_mem_bytes", "sm_clock_mhz", "power_w",
        ])  # fmt: skip
        for name in args.models:
            cfg = tomllib.loads((CONFIGS / f"{name}.toml").read_text())
            model = Decoder(cfg).to(device="cuda", dtype=dtype)
            for mode, shapes in SWEEPS[name].items():
                model.requires_grad_(mode == "train")
                for batch, seq_len in shapes:
                    for graphed in (False, True) if mode == "decode" else (False,):
                        label = f"{name:<12} {mode:<8} b={batch:<4} s={seq_len:<5} {'graph' if graphed else 'eager'}"
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                        try:
                            with torch.inference_mode(mode != "train"):
                                step = make_step(model, mode, batch, seq_len, dtype)
                                if graphed:
                                    step = as_cuda_graph(step)
                                r = cuda_time(step, iters=args.iters, flush_l2=False)
                        except torch.OutOfMemoryError:
                            print(f"{label}  skipped: out of memory")
                            continue
                        finally:
                            step = None
                        tokens = batch * (1 if mode == "decode" else seq_len)
                        peak = torch.cuda.max_memory_allocated()
                        writer.writerow([
                            gpu, args.dtype, name, mode, batch, seq_len, graphed, f"{r.time_s:.9g}",
                            f"{tokens / r.time_s:.6g}", peak, r.sm_clock_mhz, r.power_w,
                        ])  # fmt: skip
                        f.flush()
                        print(
                            f"{label}  {r.time_s * 1e3:9.3f} ms  {tokens / r.time_s:10.0f} tok/s"
                            f"  {peak / 2**30:6.2f} GiB  {r.sm_clock_mhz:>5} MHz  {r.power_w:>5} W"
                        )
            del model


if __name__ == "__main__":
    main()

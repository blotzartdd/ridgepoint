# ridgepoint

An analytical performance model for transformer training and inference, validated against
measurements on real GPUs.

It lowers a step into ops with FLOP and HBM-byte counts, times each op on a roofline of
the target hardware, and reports the step time, which ops dominate it, and whether each
one is bound by compute, memory bandwidth or kernel overhead. Every prediction is meant to
be checked against a benchmark, with the error reported in percent.

## Layout

```
crates/ridgepoint/   Rust library: hardware and model configs, op lowering, roofline, prediction
crates/cli/          `ridgepoint` CLI
configs/hardware/    H100 SXM, A100 80GB, L4, T4 (datasheet dense peaks)
configs/models/      GPT-2 small, Llama-3.2 1B, Llama-3 8B and 70B
bench/               PyTorch microbenchmarks: GEMM, HBM bandwidth, attention
notebooks/           Colab notebook that runs bench/ and downloads the results
validation/          compares measurements with the model and fits [efficiency]
results/             measured CSVs, one folder per GPU
```

## Usage

```sh
cargo run --release -- predict --hw configs/hardware/h100_sxm.toml \
    --model configs/models/llama3_8b.toml --mode decode --batch 1 --seq-len 4096
```

```
llama-3-8b on H100 SXM: decode, batch 1, context 4096, bf16

op                     phase     count       FLOP      bytes   FLOP/B       time  share  bound
mlp_gate_up            forward      32     7.52 G     7.52 G      1.0    2.24 ms  48.3%  memory
mlp_down               forward      32     3.76 G     3.76 G      1.0    1.12 ms  24.2%  memory
qkv_proj               forward      32     1.61 G     1.61 G      1.0  480.98 us  10.4%  memory
...

step time     4.64 ms  (compute-bound 0, memory-bound 4.64 ms, overhead 0)
throughput    215 tokens/s
matmul util   0.4% of 989.40 TFLOP/s bf16 peak
memory        weights 16.06 GB + KV cache 537.00 MB of 80.00 GB
```

Modes: `train` (forward, backward and AdamW step), `prefill` and `decode` (one token per
sequence on top of `--seq-len` cached tokens). `--json` prints every op with its timing,
and `ridgepoint gemm --hw ... -m 1 -k 4096 -n 4096` predicts a single GEMM.

### Validating on a GPU

1. **Benchmark (Colab):** open `notebooks/colab_single_gpu.ipynb` in Colab with a GPU
   runtime and run all cells. It runs the GEMM, HBM-bandwidth and attention sweeps in
   `bench/`, recording SM clock and power per shape, and downloads `results_<gpu>.zip`.
   On another machine with a GPU, run the scripts directly, e.g.
   `python bench/gemm.py --dtype fp16 --out results/t4/gemm_fp16.csv`.
2. **Validate (locally, no GPU):** unzip the results at the repo root, then:

```sh
cargo build --release
python3 validation/gemm.py results/t4/gemm_fp16.csv --bandwidth results/t4/bandwidth_fp16.csv
python3 validation/attention.py results/t4/attention_fp16.csv --calibrated results/t4/t4_calibrated.toml
python3 validation/e2e.py results/t4/e2e_fp16.csv --calibrated results/t4/t4_calibrated.toml
```

`validation/gemm.py` calibrates `[efficiency]`: memory and kernel overhead come from the
bandwidth sweep, and compute is the only knob fitted on GEMMs. It reports the error per
GEMM for the spec-sheet roofline, the calibrated one, and leave-one-out (each shape
predicted by a fit on the others), and writes the calibrated config. `validation/attention.py`
fits nothing: it checks how well that calibration carries over to fused attention.
`validation/e2e.py` does the same for whole steps measured by `bench/e2e.py` (GPT-2
training, prefill and decode of GPT-2 and Llama-3.2-1B, decode in eager mode and as a CUDA
graph), and compares the inference memory estimate with PyTorch's peak allocation.
`ridgepoint attention --hw ... --n-heads 32 --n-kv-heads 8 --head-dim 128 --q-len 1 --kv-len 4096`
predicts a single attention call.

## Model

- **Roofline per op:** `time = max(FLOPs / (peak * eff_compute), bytes / (BW * eff_memory)) + kernel_overhead`.
  Matmuls use the tensor-core peak of the dtype; elementwise ops use the FP32 vector peak.
- **Calibration:** with all efficiencies at 1.0, a hardware config is the pure spec-sheet
  roofline. Fitting `[efficiency]` from microbenchmarks is how the model gets calibrated.
- **Traffic:** each op reads its inputs from HBM and writes its outputs once (no fusion,
  no cache reuse), except attention, which is a fused FlashAttention-style kernel.
- **Training:** each matmul has two backward GEMMs (dX and dW) of the forward size,
  attention backward is 2.5x the forward FLOPs, and all activations are stored. AdamW reads
  and writes FP32 master weights and moments.
- **Checks:** parameter counts match the published GPT-2 and Llama-3 checkpoints exactly,
  training FLOPs follow 6·N·T plus attention, and batch-1 decode time equals weight bytes
  over bandwidth (`cargo test`).

## Roadmap

1. Single-GPU op level: GEMM, bandwidth and attention sweeps; compare the spec roofline
   with the calibrated one and report error per op.
2. Single-GPU end to end: training step and prefill/decode of a GPT-2/Llama-style model
   compared with measured step times.
3. Multi-GPU: alpha-beta collective model, data, tensor and pipeline parallelism, and
   validation against NCCL sweeps and real runs on a 4-8 GPU node.
4. Design studies: sensitivity to hardware parameters, choosing the best parallelism
   config for a fixed GPU count, and a write-up with recommendations.

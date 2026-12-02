"""Compare measured training, prefill and decode steps (bench/e2e.py) with `ridgepoint predict`.

Nothing is fitted here: predictions use the spec-sheet config and the calibrated config
written by validation/gemm.py. For inference it also compares the model's memory estimate
(weights + KV cache) with the peak memory PyTorch allocated, which includes activations.

    python3 validation/e2e.py results/t4/e2e_fp16.csv --calibrated results/t4/t4_calibrated.toml
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from common import ROOT, err_pct, predict, spec_config, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("e2e_csv", type=Path)
    parser.add_argument("--calibrated", type=Path, required=True, help="config written by validation/gemm.py")
    parser.add_argument("--hw", type=Path, help="spec-sheet hardware config (default: chosen from the GPU name)")
    parser.add_argument("--out", type=Path, help="per-step CSV (default: next to the input)")
    args = parser.parse_args()

    with args.e2e_csv.open() as f:
        rows = list(csv.DictReader(f))
    gpu, dtype = rows[0]["gpu"], rows[0]["dtype"]
    hw = spec_config(gpu, args.hw)

    def step(config: Path, r: dict) -> dict:
        return predict(
            "predict", "--hw", config, "--model", ROOT / "configs/models" / f"{r['model']}.toml",
            "--mode", r["mode"], "--batch", r["batch"], "--seq-len", r["seq_len"], "--dtype", dtype,
        )  # fmt: skip

    measured = [float(r["time_s"]) for r in rows]
    spec = [step(hw, r) for r in rows]
    calibrated = [step(args.calibrated, r) for r in rows]

    out = args.out or args.e2e_csv.with_name(args.e2e_csv.stem + "_validation.csv")
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "model", "mode", "batch", "seq_len", "cuda_graph", "measured_s", "spec_s", "spec_err_pct",
            "calibrated_s", "calibrated_err_pct", "compute_share", "memory_share", "overhead_share",
            "peak_mem_bytes", "predicted_mem_bytes",
        ])  # fmt: skip
        for r, t, p, c in zip(rows, measured, spec, calibrated):
            b = c["time_by_bound"]
            mem = c["memory"]
            writer.writerow([
                r["model"], r["mode"], r["batch"], r["seq_len"], r["cuda_graph"], f"{t:.6g}",
                f"{p['step_time_s']:.6g}", f"{err_pct(p['step_time_s'], t):.1f}",
                f"{c['step_time_s']:.6g}", f"{err_pct(c['step_time_s'], t):.1f}",
                *(f"{b[k] / c['step_time_s']:.3f}" for k in ("compute_s", "memory_s", "overhead_s")),
                r["peak_mem_bytes"], f"{mem['weights_bytes'] + mem['kv_cache_bytes']:.0f}" if mem else "",
            ])  # fmt: skip

    print(f"{gpu}, {dtype}, {len(rows)} steps, spec config {hw.name}, calibrated {args.calibrated.name}\n")
    print(
        f"{'model':<12} {'mode':<8} {'batch':>5} {'seq':>5} {'run':<5} {'measured':>10} {'spec err':>9} "
        f"{'calib err':>9}  {'calibrated time: compute/memory/overhead':<41} {'peak mem':>9} {'model mem':>9}"
    )
    groups = defaultdict(list)
    for r, t, p, c in zip(rows, measured, spec, calibrated):
        run = "graph" if r["cuda_graph"] == "True" else "eager"
        groups[(r["model"], r["mode"], run)].append((err_pct(p["step_time_s"], t), err_pct(c["step_time_s"], t)))
        b = c["time_by_bound"]
        shares = "/".join(f"{100 * b[k] / c['step_time_s']:.0f}%" for k in ("compute_s", "memory_s", "overhead_s"))
        mem = c["memory"]
        model_mem = f"{(mem['weights_bytes'] + mem['kv_cache_bytes']) / 2**30:7.2f}Gi" if mem else ""
        print(
            f"{r['model']:<12} {r['mode']:<8} {r['batch']:>5} {r['seq_len']:>5} {run:<5} {t * 1e3:8.2f}ms "
            f"{err_pct(p['step_time_s'], t):+8.1f}% {err_pct(c['step_time_s'], t):+8.1f}%  {shares:<41} "
            f"{int(r['peak_mem_bytes']) / 2**30:7.2f}Gi {model_mem:>9}"
        )

    print()
    for (model, mode, run), errs in groups.items():
        print(f"{model:<12} {mode:<8} {run:<5} spec        {summary([s for s, _ in errs])}")
        print(f"{'':<28} calibrated  {summary([c for _, c in errs])}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

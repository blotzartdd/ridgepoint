"""Compare measured GEMM times (bench/gemm.py) with `ridgepoint gemm`, before and after calibration.

Calibration sets the three `[efficiency]` knobs of the hardware config, each from the
measurement that isolates it:
- memory: sustained bandwidth of one bench/bandwidth.py kernel (tensors >= 256 MiB) over
  the datasheet. The default is `reduce` (read-only), because the memory-bound ops that
  matter most, weight-reading GEMMs in decode and KV-cache reads, mostly read;
- kernel_overhead_us: time of the smallest `copy` in bench/bandwidth.py, minus its
  transfer time;
- compute: the only knob fitted on the GEMMs, minimizing the mean absolute log error.
  Size effects the roofline lacks (small GEMMs that cannot fill the GPU) stay visible as
  errors instead of being absorbed into the overhead.

Errors are reported three ways: spec sheet, calibrated in-sample (fit on all shapes), and
leave-one-out (each shape predicted by a fit on the others), which is the honest estimate
for new shapes. Every reported prediction comes from the CLI; Python only searches the fit.

    cargo build --release
    python3 validation/gemm.py results/t4/gemm_fp16.csv --bandwidth results/t4/bandwidth_fp16.csv
"""

import argparse
import csv
import math
import statistics
import sys
import tempfile
from pathlib import Path

from common import err_pct, predict, spec_config, summary, with_efficiency


def fit_memory_overhead(bandwidth_csv: Path, kernel: str, spec_gb_s: float) -> tuple[float, float]:
    """(memory efficiency, kernel overhead in us) from bench/bandwidth.py."""
    with bandwidth_csv.open() as f:
        rows = list(csv.DictReader(f))
    rates = [float(r["gb_s"]) for r in rows if r["kernel"] == kernel and int(r["tensor_bytes"]) >= 2**28]
    if not rates:
        sys.exit(f"{bandwidth_csv}: no {kernel} rows with tensors >= 256 MiB")
    memory = min(1.0, statistics.median(rates) / spec_gb_s)

    smallest = min((r for r in rows if r["kernel"] == "copy"), key=lambda r: int(r["tensor_bytes"]))
    transfer_s = int(smallest["bytes_moved"]) / (spec_gb_s * 1e9 * memory)
    overhead_us = max(0.0, float(smallest["time_s"]) - transfer_s) * 1e6
    return memory, overhead_us


def fit_compute(spec: list[dict], measured: list[float], memory: float, overhead_us: float) -> float:
    """Compute efficiency that minimizes the mean absolute log error, by a fine grid search.

    Spec-sheet compute_s and memory_s scale as 1/efficiency, so roofline.rs's formula,
    max(compute, memory) + overhead, can be re-evaluated here without calling the CLI.
    """

    def loss(compute: float) -> float:
        return sum(
            abs(math.log((max(p["compute_s"] / compute, p["memory_s"] / memory) + overhead_us * 1e-6) / t))
            for p, t in zip(spec, measured)
        )

    return min((i / 1000 for i in range(1, 1001)), key=loss)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gemm_csv", type=Path)
    parser.add_argument("--bandwidth", type=Path, required=True, help="bench/bandwidth.py CSV from the same GPU")
    parser.add_argument("--memory-kernel", choices=["reduce", "copy", "add"], default="reduce")
    parser.add_argument("--hw", type=Path, help="spec-sheet hardware config (default: chosen from the GPU name)")
    parser.add_argument("--out", type=Path, help="per-shape CSV (default: next to the input)")
    parser.add_argument("--plot", type=Path, help="predicted-vs-measured PNG (needs matplotlib)")
    args = parser.parse_args()

    with args.gemm_csv.open() as f:
        rows = list(csv.DictReader(f))
    gpu, dtype = rows[0]["gpu"], rows[0]["dtype"]
    hw = spec_config(gpu, args.hw)
    base_toml = hw.read_text()

    shapes = [(int(r["m"]), int(r["k"]), int(r["n"])) for r in rows]
    measured = [float(r["time_s"]) for r in rows]

    def gemm(config: Path, m: int, k: int, n: int) -> dict:
        return predict("gemm", "--hw", config, "--dtype", dtype, "-m", m, "-k", k, "-n", n)

    spec = [gemm(hw, *s) for s in shapes]
    spec_gb_s = spec[0]["bytes"] / spec[0]["memory_s"] / 1e9
    memory, overhead = fit_memory_overhead(args.bandwidth, args.memory_kernel, spec_gb_s)
    compute = fit_compute(spec, measured, memory, overhead)

    out = args.out or args.gemm_csv.with_name(args.gemm_csv.stem + "_validation.csv")
    calibrated_path = out.with_name(f"{hw.stem}_calibrated.toml")
    note = f"Fitted by validation/gemm.py from {args.gemm_csv.name} and {args.bandwidth.name} ({args.memory_kernel})."
    calibrated_path.write_text(with_efficiency(base_toml, compute, memory, overhead, note))
    calibrated = [gemm(calibrated_path, *s) for s in shapes]

    loo = []
    with tempfile.TemporaryDirectory() as tmp:
        fold_path = Path(tmp) / "fold.toml"
        for i, shape in enumerate(shapes):
            rest = [j for j in range(len(shapes)) if j != i]
            c = fit_compute([spec[j] for j in rest], [measured[j] for j in rest], memory, overhead)
            fold_path.write_text(with_efficiency(base_toml, c, memory, overhead, "leave-one-out fold"))
            loo.append(gemm(fold_path, *shape))

    clocks = [r.get("sm_clock_mhz", "") for r in rows]
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "m", "k", "n", "sm_clock_mhz", "measured_s", "spec_s", "spec_err_pct",
            "calibrated_s", "calibrated_err_pct", "loo_s", "loo_err_pct", "calibrated_bound",
        ])  # fmt: skip
        for (m, k, n), clock, t, p, c, lo in zip(shapes, clocks, measured, spec, calibrated, loo):
            writer.writerow([
                m, k, n, clock, f"{t:.6g}",
                f"{p['time_s']:.6g}", f"{err_pct(p['time_s'], t):.1f}",
                f"{c['time_s']:.6g}", f"{err_pct(c['time_s'], t):.1f}",
                f"{lo['time_s']:.6g}", f"{err_pct(lo['time_s'], t):.1f}", c["bound"],
            ])  # fmt: skip

    print(f"{gpu}, {dtype}, {len(rows)} GEMMs, spec config {hw.name}\n")
    print(f"{'m':>6} {'k':>6} {'n':>6} {'clock':>5} {'measured':>11} {'spec err':>9} {'calib err':>9} {'LOO err':>8}  bound")
    for (m, k, n), clock, t, p, c, lo in zip(shapes, clocks, measured, spec, calibrated, loo):
        print(
            f"{m:>6} {k:>6} {n:>6} {clock:>5} {t * 1e6:9.1f}us {err_pct(p['time_s'], t):+8.1f}% "
            f"{err_pct(c['time_s'], t):+8.1f}% {err_pct(lo['time_s'], t):+7.1f}%  {c['bound']}"
        )
    print(
        f"\nfitted [efficiency]: compute = {compute:.3f}, memory = {memory:.3f} ({args.memory_kernel}), "
        f"kernel_overhead_us = {overhead:.2f}"
    )
    print(f"spec sheet     {summary([err_pct(p['time_s'], t) for p, t in zip(spec, measured)])}")
    print(f"calibrated     {summary([err_pct(c['time_s'], t) for c, t in zip(calibrated, measured)])}  (in-sample)")
    print(f"leave-one-out  {summary([err_pct(lo['time_s'], t) for lo, t in zip(loo, measured)])}")
    print(f"\nwrote {out} and {calibrated_path}")

    if args.plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 5))
        meas_us = [t * 1e6 for t in measured]
        ax.loglog(meas_us, [p["time_s"] * 1e6 for p in spec], "o", mfc="none", label="spec sheet")
        ax.loglog(meas_us, [lo["time_s"] * 1e6 for lo in loo], "o", label="calibrated (leave-one-out)")
        lo_lim, hi_lim = min(meas_us) / 2, max(meas_us) * 2
        ax.plot([lo_lim, hi_lim], [lo_lim, hi_lim], "k-", lw=0.8)
        ax.set(xlabel="measured (us)", ylabel="predicted (us)", title=f"GEMM, {gpu} {dtype}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()

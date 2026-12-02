"""Compare measured GEMM times (bench/gemm.py) with `ridgepoint gemm`, before and after calibration.

Calibration fits the three `[efficiency]` knobs of the hardware config:
- memory:  sustained `copy` bandwidth from bench/bandwidth.py (tensors >= 256 MiB) / datasheet;
           1.0 if no bandwidth CSV is given;
- compute: best TFLOP/s among square GEMMs / datasheet peak;
- kernel_overhead_us: grid search that minimizes the median absolute error over all GEMMs.

The fit and the reported errors use the same shapes (in-sample), so the calibrated error
is a lower bound on what to expect for new shapes. Calibrated predictions are recomputed
by the CLI with the fitted config, not in Python.

    cargo build --release
    python3 validation/gemm.py results/l4/gemm_bf16.csv --bandwidth results/l4/bandwidth_bf16.csv
"""

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# torch.cuda.get_device_name() -> hardware config
CONFIGS = {
    "NVIDIA L4": "l4.toml",
    "Tesla T4": "t4.toml",
    "NVIDIA A100-SXM4-80GB": "a100_sxm_80gb.toml",
    "NVIDIA H100 80GB HBM3": "h100_sxm.toml",
}


def predict(bin_path: Path, hw: Path, dtype: str, m: int, k: int, n: int) -> dict:
    cmd = [str(bin_path), "gemm", "--hw", str(hw), "--dtype", dtype, "-m", str(m), "-k", str(k), "-n", str(n), "--json"]
    return json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)


def err_pct(pred: float, meas: float) -> float:
    return 100.0 * (pred / meas - 1.0)


def summary(errors: list[float]) -> str:
    abs_err = [abs(e) for e in errors]
    worst = max(errors, key=abs)
    return f"median |err| {statistics.median(abs_err):6.1f}%   worst {worst:+7.1f}%   median signed {statistics.median(errors):+6.1f}%"


def with_efficiency(base_toml: str, compute: float, memory: float, overhead_us: float) -> str:
    """Base config with its [efficiency] section replaced (it is the last section in every config)."""
    head = base_toml.split("[efficiency]")[0].rstrip().splitlines()
    while head and head[-1].startswith("#"):  # drop the "spec-sheet roofline" comment
        head.pop()
    head = "\n".join(head).rstrip()
    return (
        f"{head}\n\n# Fitted by validation/gemm.py.\n[efficiency]\ncompute = {compute:.4f}\nmemory = {memory:.4f}\n"
        f"kernel_overhead_us = {overhead_us:.2f}\n"
    )


def fit_memory(bandwidth_csv: Path | None, spec_gb_s: float) -> float:
    if bandwidth_csv is None:
        return 1.0
    with bandwidth_csv.open() as f:
        rates = [float(r["gb_s"]) for r in csv.DictReader(f) if r["kernel"] == "copy" and int(r["tensor_bytes"]) >= 2**28]
    if not rates:
        sys.exit(f"{bandwidth_csv}: no copy rows with tensors >= 256 MiB")
    return min(1.0, statistics.median(rates) / spec_gb_s)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gemm_csv", type=Path)
    parser.add_argument("--bandwidth", type=Path, help="bench/bandwidth.py CSV from the same GPU")
    parser.add_argument("--hw", type=Path, help="hardware config (default: chosen from the GPU name)")
    parser.add_argument("--bin", type=Path, default=ROOT / "target/release/ridgepoint")
    parser.add_argument("--out", type=Path, help="per-shape CSV (default: next to the input)")
    parser.add_argument("--plot", type=Path, help="predicted-vs-measured PNG (needs matplotlib)")
    args = parser.parse_args()

    if not args.bin.exists():
        sys.exit(f"{args.bin} not found; run `cargo build --release` first")
    with args.gemm_csv.open() as f:
        rows = list(csv.DictReader(f))
    gpu, dtype = rows[0]["gpu"], rows[0]["dtype"]
    hw = args.hw or ROOT / "configs/hardware" / CONFIGS.get(gpu, "")
    if not hw.is_file():
        sys.exit(f"no hardware config for {gpu!r}; pass --hw")
    base_toml = hw.read_text()

    shapes = [(int(r["m"]), int(r["k"]), int(r["n"])) for r in rows]
    measured = [float(r["time_s"]) for r in rows]
    spec = [predict(args.bin, hw, dtype, *s) for s in shapes]

    # Fit. Spec-sheet compute_s and memory_s scale as 1/efficiency, so roofline.rs's formula
    # can be re-evaluated here for the grid search; the final numbers come from the CLI.
    peak_tflops = spec[0]["flops"] / spec[0]["compute_s"] / 1e12
    spec_gb_s = spec[0]["bytes"] / spec[0]["memory_s"] / 1e9
    memory = fit_memory(args.bandwidth, spec_gb_s)
    best_square = max(2 * m * k * n / t / 1e12 for (m, k, n), t in zip(shapes, measured) if m == k == n)
    compute = min(1.0, best_square / peak_tflops)

    def calibrated_errors(overhead_us: float) -> list[float]:
        return [
            err_pct(max(p["compute_s"] / compute, p["memory_s"] / memory) + overhead_us * 1e-6, t)
            for p, t in zip(spec, measured)
        ]

    grid = [i * 0.25 for i in range(201)]  # 0 to 50 us
    overhead = min(grid, key=lambda us: statistics.median(abs(e) for e in calibrated_errors(us)))

    calibrated_toml = with_efficiency(base_toml, compute, memory, overhead)
    out = args.out or args.gemm_csv.with_name(args.gemm_csv.stem + "_validation.csv")
    calibrated_path = out.with_name(f"{hw.stem}_calibrated.toml")
    calibrated_path.write_text(calibrated_toml)
    calibrated = [predict(args.bin, calibrated_path, dtype, *s) for s in shapes]

    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["m", "k", "n", "measured_s", "spec_s", "spec_bound", "spec_err_pct", "calibrated_s", "calibrated_bound", "calibrated_err_pct"])
        for (m, k, n), t, p, c in zip(shapes, measured, spec, calibrated):
            writer.writerow([
                m, k, n, f"{t:.6g}",
                f"{p['time_s']:.6g}", p["bound"], f"{err_pct(p['time_s'], t):.1f}",
                f"{c['time_s']:.6g}", c["bound"], f"{err_pct(c['time_s'], t):.1f}",
            ])  # fmt: skip

    print(f"{gpu}, {dtype}, {len(rows)} GEMMs, config {hw.relative_to(ROOT) if hw.is_relative_to(ROOT) else hw}\n")
    print(f"{'m':>6} {'k':>6} {'n':>6} {'measured':>11} {'spec':>11} {'err':>7}  {'calibrated':>11} {'err':>7}  bound")
    for (m, k, n), t, p, c in zip(shapes, measured, spec, calibrated):
        print(
            f"{m:>6} {k:>6} {n:>6} {t * 1e6:9.1f}us {p['time_s'] * 1e6:9.1f}us {err_pct(p['time_s'], t):+6.1f}%"
            f"  {c['time_s'] * 1e6:9.1f}us {err_pct(c['time_s'], t):+6.1f}%  {c['bound']}"
        )
    print(f"\nfitted [efficiency]: compute = {compute:.3f}, memory = {memory:.3f}, kernel_overhead_us = {overhead:.2f}")
    print(f"spec sheet  {summary([err_pct(p['time_s'], t) for p, t in zip(spec, measured)])}")
    print(f"calibrated  {summary([err_pct(c['time_s'], t) for c, t in zip(calibrated, measured)])}  (in-sample)")
    print(f"\nwrote {out} and {calibrated_path}")

    if args.plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 5))
        meas_us = [t * 1e6 for t in measured]
        ax.loglog(meas_us, [p["time_s"] * 1e6 for p in spec], "o", mfc="none", label="spec sheet")
        ax.loglog(meas_us, [c["time_s"] * 1e6 for c in calibrated], "o", label="calibrated")
        lo, hi = min(meas_us) / 2, max(meas_us) * 2
        ax.plot([lo, hi], [lo, hi], "k-", lw=0.8)
        ax.set(xlabel="measured (us)", ylabel="predicted (us)", title=f"GEMM, {gpu} {dtype}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()

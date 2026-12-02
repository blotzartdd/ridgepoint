"""Compare measured attention times (bench/attention.py) with `ridgepoint attention`.

Nothing is fitted here: predictions use the spec-sheet config and the calibrated config
written by validation/gemm.py, so the attention error shows how well calibration from
GEMMs and bandwidth transfers to a different kernel.

    python3 validation/gemm.py results/t4/gemm_fp16.csv --bandwidth results/t4/bandwidth_fp16.csv
    python3 validation/attention.py results/t4/attention_fp16.csv --calibrated results/t4/t4_calibrated.toml
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from common import err_pct, predict, spec_config, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("attention_csv", type=Path)
    parser.add_argument("--calibrated", type=Path, required=True, help="config written by validation/gemm.py")
    parser.add_argument("--hw", type=Path, help="spec-sheet hardware config (default: chosen from the GPU name)")
    parser.add_argument("--out", type=Path, help="per-shape CSV (default: next to the input)")
    args = parser.parse_args()

    with args.attention_csv.open() as f:
        rows = list(csv.DictReader(f))
    gpu, dtype = rows[0]["gpu"], rows[0]["dtype"]
    hw = spec_config(gpu, args.hw)

    def attention(config: Path, r: dict) -> dict:
        return predict(
            "attention", "--hw", config, "--dtype", dtype, "--batch", r["batch"],
            "--n-heads", r["n_heads"], "--n-kv-heads", r["n_kv_heads"], "--head-dim", r["head_dim"],
            "--q-len", r["q_len"], "--kv-len", r["kv_len"],
        )  # fmt: skip

    measured = [float(r["time_s"]) for r in rows]
    spec = [attention(hw, r) for r in rows]
    calibrated = [attention(args.calibrated, r) for r in rows]

    out = args.out or args.attention_csv.with_name(args.attention_csv.stem + "_validation.csv")
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "heads", "mode", "batch", "q_len", "kv_len", "backend", "measured_s",
            "spec_s", "spec_err_pct", "calibrated_s", "calibrated_err_pct", "calibrated_bound",
        ])  # fmt: skip
        for r, t, p, c in zip(rows, measured, spec, calibrated):
            writer.writerow([
                r["heads"], r["mode"], r["batch"], r["q_len"], r["kv_len"], r["backend"], f"{t:.6g}",
                f"{p['time_s']:.6g}", f"{err_pct(p['time_s'], t):.1f}",
                f"{c['time_s']:.6g}", f"{err_pct(c['time_s'], t):.1f}", c["bound"],
            ])  # fmt: skip

    print(f"{gpu}, {dtype}, {len(rows)} attention shapes, spec config {hw.name}, calibrated {args.calibrated.name}\n")
    print(f"{'heads':<10} {'mode':<8} {'batch':>5} {'q_len':>5} {'kv_len':>6} {'measured':>11} {'spec err':>9} {'calib err':>9}  bound")
    groups = defaultdict(list)
    for r, t, p, c in zip(rows, measured, spec, calibrated):
        groups[(r["heads"], r["mode"])].append((err_pct(p["time_s"], t), err_pct(c["time_s"], t)))
        print(
            f"{r['heads']:<10} {r['mode']:<8} {r['batch']:>5} {r['q_len']:>5} {r['kv_len']:>6} {t * 1e6:9.1f}us "
            f"{err_pct(p['time_s'], t):+8.1f}% {err_pct(c['time_s'], t):+8.1f}%  {c['bound']}"
        )

    print()
    for (heads, mode), errs in groups.items():
        print(f"{heads:<10} {mode:<8} spec        {summary([s for s, _ in errs])}")
        print(f"{'':<10} {'':<8} calibrated  {summary([c for _, c in errs])}")
    print(f"{'all':<19} spec        {summary([err_pct(p['time_s'], t) for p, t in zip(spec, measured)])}")
    print(f"{'':<19} calibrated  {summary([err_pct(c['time_s'], t) for c, t in zip(calibrated, measured)])}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

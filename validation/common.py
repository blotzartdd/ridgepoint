"""Shared helpers for comparing bench/ measurements with the ridgepoint CLI."""

import json
import statistics
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target/release/ridgepoint"
# torch.cuda.get_device_name() -> hardware config
CONFIGS = {
    "NVIDIA L4": "l4.toml",
    "Tesla T4": "t4.toml",
    "NVIDIA A100-SXM4-80GB": "a100_sxm_80gb.toml",
    "NVIDIA H100 80GB HBM3": "h100_sxm.toml",
}


def spec_config(gpu: str, override: Path | None) -> Path:
    """The datasheet config for a GPU; exits if it is missing or already calibrated."""
    hw = override or ROOT / "configs/hardware" / CONFIGS.get(gpu, "")
    if not hw.is_file():
        sys.exit(f"no hardware config for {gpu!r}; pass --hw")
    eff = tomllib.loads(hw.read_text()).get("efficiency", {})
    if (eff.get("compute", 1.0), eff.get("memory", 1.0), eff.get("kernel_overhead_us", 0.0)) != (1.0, 1.0, 0.0):
        sys.exit(f"{hw}: [efficiency] is not the spec-sheet default (1.0, 1.0, 0)")
    return hw


def predict(*args: str | int | Path) -> dict:
    """Run `ridgepoint <args> --json` and return the op timing."""
    if not BIN.exists():
        sys.exit(f"{BIN} not found; run `cargo build --release` first")
    cmd = [str(BIN), *map(str, args), "--json"]
    return json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)


def err_pct(pred: float, meas: float) -> float:
    return 100.0 * (pred / meas - 1.0)


def summary(errors: list[float]) -> str:
    worst = max(errors, key=abs)
    median_abs = statistics.median(abs(e) for e in errors)
    return f"median |err| {median_abs:5.1f}%   worst {worst:+7.1f}%   median signed {statistics.median(errors):+6.1f}%"


def with_efficiency(base_toml: str, compute: float, memory: float, overhead_us: float, note: str) -> str:
    """Base config with its [efficiency] section replaced (it is the last section in every config)."""
    head = base_toml.split("[efficiency]")[0].rstrip().splitlines()
    while head and head[-1].startswith("#"):  # drop the "spec-sheet roofline" comment
        head.pop()
    body = "\n".join(head).rstrip()
    return (
        f"{body}\n\n# {note}\n[efficiency]\ncompute = {compute:.4f}\nmemory = {memory:.4f}\n"
        f"kernel_overhead_us = {overhead_us:.2f}\n"
    )

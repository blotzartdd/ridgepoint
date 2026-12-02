use std::{collections::BTreeMap, path::Path};

use serde::{Deserialize, Serialize};

use crate::{Dtype, Error, Result, config::load_toml};

/// Datasheet peaks of one accelerator plus the efficiency factors that turn them into
/// achievable rates. With all efficiencies at 1.0 this is the pure "spec sheet" roofline.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hardware {
    pub name: String,
    /// Dense matmul peak per dtype in TFLOP/s. Tensor cores, except FP32, which runs on CUDA cores.
    pub matmul_tflops: BTreeMap<Dtype, f64>,
    /// Non-matmul FP32 peak in TFLOP/s, used for elementwise and normalization ops.
    pub vector_tflops: f64,
    pub hbm_bandwidth_gb_s: f64,
    pub hbm_capacity_gb: f64,
    #[serde(default)]
    pub efficiency: Efficiency,
}

/// Calibration knobs, fitted from microbenchmarks.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Efficiency {
    /// Fraction of peak FLOP/s that kernels reach.
    pub compute: f64,
    /// Fraction of peak HBM bandwidth that kernels reach.
    pub memory: f64,
    /// Fixed cost added to every kernel, in microseconds.
    pub kernel_overhead_us: f64,
}

impl Default for Efficiency {
    fn default() -> Self {
        Self {
            compute: 1.0,
            memory: 1.0,
            kernel_overhead_us: 0.0,
        }
    }
}

impl Hardware {
    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self> {
        let hw: Self = load_toml(path.as_ref())?;
        hw.validate()?;
        Ok(hw)
    }

    pub fn validate(&self) -> Result<()> {
        let positive = self.matmul_tflops.values().all(|&v| v > 0.0)
            && self.vector_tflops > 0.0
            && self.hbm_bandwidth_gb_s > 0.0
            && self.hbm_capacity_gb > 0.0;
        if !positive {
            return Err(Error::InvalidConfig(format!(
                "{}: peaks and capacities must be positive",
                self.name
            )));
        }
        let eff = &self.efficiency;
        let in_range = |x: f64| x > 0.0 && x <= 1.0;
        if !in_range(eff.compute) || !in_range(eff.memory) || eff.kernel_overhead_us < 0.0 {
            return Err(Error::InvalidConfig(format!(
                "{}: efficiencies must be in (0, 1] and kernel overhead non-negative",
                self.name
            )));
        }
        Ok(())
    }

    /// Datasheet matmul peak in FLOP/s.
    pub fn peak_matmul_flops(&self, dtype: Dtype) -> Result<f64> {
        self.matmul_tflops
            .get(&dtype)
            .map(|tflops| tflops * 1e12)
            .ok_or_else(|| Error::UnsupportedDtype {
                hardware: self.name.clone(),
                dtype,
            })
    }

    /// Achievable matmul FLOP/s.
    pub fn matmul_flops(&self, dtype: Dtype) -> Result<f64> {
        Ok(self.peak_matmul_flops(dtype)? * self.efficiency.compute)
    }

    /// Achievable non-matmul FLOP/s.
    pub fn vector_flops(&self) -> f64 {
        self.vector_tflops * 1e12 * self.efficiency.compute
    }

    /// Achievable HBM bandwidth in bytes/s.
    pub fn memory_bandwidth(&self) -> f64 {
        self.hbm_bandwidth_gb_s * 1e9 * self.efficiency.memory
    }

    pub fn kernel_overhead_s(&self) -> f64 {
        self.efficiency.kernel_overhead_us * 1e-6
    }

    /// Arithmetic intensity (FLOP/byte) above which a matmul becomes compute-bound.
    pub fn ridge_point(&self, dtype: Dtype) -> Result<f64> {
        Ok(self.matmul_flops(dtype)? / self.memory_bandwidth())
    }
}

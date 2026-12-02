use serde::Serialize;

use crate::{
    Dtype, Hardware, Result,
    ops::{Op, Unit},
};

/// What limits an op's time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Bound {
    Compute,
    Memory,
    /// Fixed per-kernel cost exceeds both compute and memory time.
    Overhead,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpTiming {
    #[serde(flatten)]
    pub op: Op,
    /// Per execution, at achievable FLOP/s.
    pub compute_s: f64,
    /// Per execution, at achievable bandwidth.
    pub memory_s: f64,
    /// Per execution: `max(compute_s, memory_s)` plus kernel overhead.
    pub time_s: f64,
    pub bound: Bound,
}

impl OpTiming {
    pub fn total_s(&self) -> f64 {
        self.time_s * self.op.count as f64
    }
}

/// Roofline time of one op, assuming compute and memory traffic overlap perfectly.
pub fn time_op(op: &Op, hw: &Hardware, dtype: Dtype) -> Result<OpTiming> {
    let flop_rate = match op.unit {
        Unit::Matmul => hw.matmul_flops(dtype)?,
        Unit::Vector => hw.vector_flops(),
    };
    let compute_s = op.flops / flop_rate;
    let memory_s = op.bytes / hw.memory_bandwidth();
    let roofline_s = compute_s.max(memory_s);
    let overhead_s = hw.kernel_overhead_s();
    let bound = if overhead_s > roofline_s {
        Bound::Overhead
    } else if compute_s >= memory_s {
        Bound::Compute
    } else {
        Bound::Memory
    };
    Ok(OpTiming {
        op: op.clone(),
        compute_s,
        memory_s,
        time_s: roofline_s + overhead_s,
        bound,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::{hardware::Efficiency, ops::matmul};

    /// 100 TFLOP/s and 1 TB/s: ridge point at 100 FLOP/byte.
    fn toy_hw() -> Hardware {
        Hardware {
            name: "toy".into(),
            matmul_tflops: BTreeMap::from([(Dtype::Bf16, 100.0)]),
            vector_tflops: 10.0,
            hbm_bandwidth_gb_s: 1000.0,
            hbm_capacity_gb: 80.0,
            efficiency: Efficiency::default(),
        }
    }

    #[test]
    fn large_square_gemm_is_compute_bound() {
        let op = matmul("gemm", 4096, 4096, 4096, Dtype::Bf16);
        let t = time_op(&op, &toy_hw(), Dtype::Bf16).unwrap();
        assert_eq!(t.bound, Bound::Compute);
        assert_eq!(t.time_s, 2.0 * 4096f64.powi(3) / 100e12);
    }

    #[test]
    fn matrix_vector_is_memory_bound() {
        let op = matmul("gemv", 1, 4096, 4096, Dtype::Bf16);
        let t = time_op(&op, &toy_hw(), Dtype::Bf16).unwrap();
        assert_eq!(t.bound, Bound::Memory);
        assert_eq!(t.time_s, op.bytes / 1e12);
    }

    #[test]
    fn tiny_op_is_overhead_bound() {
        let mut hw = toy_hw();
        hw.efficiency.kernel_overhead_us = 5.0;
        let op = matmul("tiny", 1, 64, 64, Dtype::Bf16);
        let t = time_op(&op, &hw, Dtype::Bf16).unwrap();
        assert_eq!(t.bound, Bound::Overhead);
        assert!(t.time_s > 5e-6);
    }

    #[test]
    fn missing_dtype_is_an_error() {
        let op = matmul("gemm", 16, 16, 16, Dtype::Fp8);
        assert!(time_op(&op, &toy_hw(), Dtype::Fp8).is_err());
    }
}

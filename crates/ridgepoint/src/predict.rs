use serde::Serialize;

use crate::{
    Dtype, Hardware, ModelConfig, Result, Workload,
    ops::{Unit, build_ops},
    roofline::{Bound, OpTiming, time_op},
};

#[derive(Debug, Clone, Serialize)]
pub struct Prediction {
    pub hardware: String,
    pub model: String,
    pub workload: Workload,
    pub dtype: Dtype,
    pub ops: Vec<OpTiming>,
    pub step_time_s: f64,
    pub time_by_bound: TimeByBound,
    pub tokens_per_s: f64,
    pub total_flops: f64,
    pub total_bytes: f64,
    /// Matmul FLOPs per second of step time, as a fraction of the datasheet peak (MFU-like).
    pub matmul_utilization: f64,
    /// Inference only; training memory depends on the parallelism and recomputation strategy.
    pub memory: Option<InferenceMemory>,
}

/// Step time split by what bounds each op.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct TimeByBound {
    pub compute_s: f64,
    pub memory_s: f64,
    pub overhead_s: f64,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct InferenceMemory {
    pub weights_bytes: f64,
    pub kv_cache_bytes: f64,
    pub capacity_bytes: f64,
}

impl InferenceMemory {
    pub fn fits(&self) -> bool {
        self.weights_bytes + self.kv_cache_bytes <= self.capacity_bytes
    }
}

pub fn predict(
    hw: &Hardware,
    model: &ModelConfig,
    workload: Workload,
    dtype: Dtype,
) -> Result<Prediction> {
    workload.validate()?;
    let ops = build_ops(model, workload, dtype)
        .iter()
        .map(|op| time_op(op, hw, dtype))
        .collect::<Result<Vec<_>>>()?;

    let mut time_by_bound = TimeByBound::default();
    for t in &ops {
        let slot = match t.bound {
            Bound::Compute => &mut time_by_bound.compute_s,
            Bound::Memory => &mut time_by_bound.memory_s,
            Bound::Overhead => &mut time_by_bound.overhead_s,
        };
        *slot += t.total_s();
    }
    let step_time_s = time_by_bound.compute_s + time_by_bound.memory_s + time_by_bound.overhead_s;

    let matmul_flops: f64 = ops
        .iter()
        .filter(|t| t.op.unit == Unit::Matmul)
        .map(|t| t.op.total_flops())
        .sum();

    let kv_tokens = match workload {
        Workload::Train { .. } => None,
        Workload::Prefill { batch, seq_len } => Some(batch * seq_len),
        Workload::Decode { batch, context_len } => Some(batch * (context_len + 1)),
    };
    let memory = kv_tokens.map(|kv_tokens| InferenceMemory {
        weights_bytes: model.param_count().total as f64 * dtype.bytes(),
        kv_cache_bytes: kv_tokens as f64 * model.kv_cache_bytes_per_token(dtype),
        capacity_bytes: hw.hbm_capacity_gb * 1e9,
    });

    Ok(Prediction {
        hardware: hw.name.clone(),
        model: model.name.clone(),
        workload,
        dtype,
        step_time_s,
        time_by_bound,
        tokens_per_s: workload.tokens() as f64 / step_time_s,
        total_flops: ops.iter().map(|t| t.op.total_flops()).sum(),
        total_bytes: ops.iter().map(|t| t.op.total_bytes()).sum(),
        matmul_utilization: matmul_flops / step_time_s / hw.peak_matmul_flops(dtype)?,
        memory,
        ops,
    })
}

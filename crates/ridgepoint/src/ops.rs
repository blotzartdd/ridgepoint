//! Lowering of a transformer step into ops with FLOP and HBM-traffic counts.
//!
//! Assumptions:
//! - every op reads its inputs from and writes its outputs to HBM once (no cross-op fusion,
//!   no cache reuse), except attention, which is a fused FlashAttention-style kernel;
//! - training keeps all activations (no recomputation);
//! - one dtype for weights and activations; only the optimizer models FP32 state.

use serde::Serialize;

use crate::{Dtype, Error, ModelConfig, Result, model::MlpKind, model::NormKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Phase {
    Forward,
    Backward,
    Optimizer,
}

/// Execution units an op's FLOPs run on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Unit {
    /// Tensor cores (or CUDA-core FMA for FP32 matmuls).
    Matmul,
    /// CUDA cores, for elementwise and reduction ops.
    Vector,
}

#[derive(Debug, Clone, Serialize)]
pub struct Op {
    pub name: String,
    pub phase: Phase,
    pub unit: Unit,
    /// FLOPs of one execution.
    pub flops: f64,
    /// HBM bytes read plus written by one execution.
    pub bytes: f64,
    /// Executions per step, e.g. once per layer.
    pub count: u64,
}

impl Op {
    pub fn arithmetic_intensity(&self) -> f64 {
        self.flops / self.bytes
    }

    pub fn total_flops(&self) -> f64 {
        self.flops * self.count as f64
    }

    pub fn total_bytes(&self) -> f64 {
        self.bytes * self.count as f64
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "mode", rename_all = "lowercase")]
pub enum Workload {
    /// Forward, backward and optimizer step over `batch` sequences of `seq_len` tokens.
    Train { batch: u64, seq_len: u64 },
    /// Forward over whole prompts, computing logits for the last position only.
    Prefill { batch: u64, seq_len: u64 },
    /// One decoding step: each sequence adds one token on top of `context_len` cached tokens.
    Decode { batch: u64, context_len: u64 },
}

impl Workload {
    pub fn validate(&self) -> Result<()> {
        let ok = match *self {
            Self::Train { batch, seq_len } | Self::Prefill { batch, seq_len } => {
                batch > 0 && seq_len > 0
            }
            Self::Decode { batch, .. } => batch > 0,
        };
        if ok {
            Ok(())
        } else {
            Err(Error::InvalidConfig(
                "batch and sequence length must be non-zero".into(),
            ))
        }
    }

    /// Tokens processed (trained on, prefilled or generated) per step.
    pub fn tokens(&self) -> u64 {
        match *self {
            Self::Train { batch, seq_len } | Self::Prefill { batch, seq_len } => batch * seq_len,
            Self::Decode { batch, .. } => batch,
        }
    }
}

/// `[m, k] x [k, n]` matmul that reads both operands and writes the output once.
pub fn matmul(name: &str, m: u64, k: u64, n: u64, dtype: Dtype) -> Op {
    let (m, k, n) = (m as f64, k as f64, n as f64);
    Op {
        name: name.into(),
        phase: Phase::Forward,
        unit: Unit::Matmul,
        flops: 2.0 * m * k * n,
        bytes: dtype.bytes() * (m * k + k * n + m * n),
        count: 1,
    }
}

/// Causal (query, key) pairs per sequence and head when `q_len` new tokens attend to
/// `past_len` cached tokens and to each other: query `i` sees `past_len + i` keys.
pub fn causal_pairs(q_len: u64, past_len: u64) -> f64 {
    let (q, past) = (q_len as f64, past_len as f64);
    q * past + q * (q + 1.0) / 2.0
}

/// Fused causal attention (FlashAttention-style): `q_len` new tokens per sequence attend to
/// `past_len` cached tokens and to each other. Scores stay on chip, so HBM traffic is Q,
/// K, V in and O out. Softmax FLOPs on the vector units are ignored.
pub fn attention(
    batch: u64,
    q_dim: u64,
    kv_dim: u64,
    q_len: u64,
    past_len: u64,
    dtype: Dtype,
) -> Op {
    let b = batch as f64;
    let q = q_len as f64;
    let kv_len = (past_len + q_len) as f64;
    let (q_dim, kv_dim) = (q_dim as f64, kv_dim as f64);
    Op {
        name: "attention".into(),
        phase: Phase::Forward,
        unit: Unit::Matmul,
        // QK^T and PV: 2 FLOPs per multiply-add each, summed over heads (n_heads * head_dim = q_dim).
        flops: 4.0 * b * causal_pairs(q_len, past_len) * q_dim,
        bytes: dtype.bytes() * (2.0 * b * q * q_dim + 2.0 * b * kv_len * kv_dim),
        count: 1,
    }
}

pub fn build_ops(model: &ModelConfig, workload: Workload, dtype: Dtype) -> Vec<Op> {
    let (batch, q_len, past_len, training, logit_rows) = match workload {
        Workload::Train { batch, seq_len } => (batch, seq_len, 0, true, batch * seq_len),
        Workload::Prefill { batch, seq_len } => (batch, seq_len, 0, false, batch),
        Workload::Decode { batch, context_len } => (batch, 1, context_len, false, batch),
    };
    let tokens = batch * q_len;
    let d = model.d_model;
    let kv = model.kv_dim();
    let ff = model.d_ff;
    // Rough per-element FLOPs; these ops are memory-bound by orders of magnitude anyway.
    let norm_flops = match model.norm {
        NormKind::LayerNorm => 8.0,
        NormKind::RmsNorm => 4.0,
    };

    let mut b = Builder::new(dtype, training);

    let emb_reads = if model.learned_positions.is_some() {
        2.0
    } else {
        1.0
    };
    b.elementwise("embedding", tokens * d, emb_reads, 1.0, emb_reads - 1.0);

    b.count = model.n_layers;
    b.elementwise("attn_norm", tokens * d, 1.0, 1.0, norm_flops);
    b.matmul("qkv_proj", tokens, d, d + 2 * kv);
    if model.learned_positions.is_none() {
        b.elementwise("rope", tokens * (d + kv), 1.0, 1.0, 6.0);
    }
    b.attention(batch, d, kv, q_len, past_len);
    b.matmul("attn_out_proj", tokens, d, d);
    b.elementwise("attn_residual", tokens * d, 2.0, 1.0, 1.0);
    b.elementwise("mlp_norm", tokens * d, 1.0, 1.0, norm_flops);
    match model.mlp {
        MlpKind::Gelu => {
            b.matmul("mlp_up", tokens, d, ff);
            b.elementwise("gelu", tokens * ff, 1.0, 1.0, 8.0);
        }
        MlpKind::Swiglu => {
            b.matmul("mlp_gate_up", tokens, d, 2 * ff);
            b.elementwise("swiglu", tokens * ff, 2.0, 1.0, 5.0);
        }
    }
    b.matmul("mlp_down", tokens, ff, d);
    b.elementwise("mlp_residual", tokens * d, 2.0, 1.0, 1.0);

    b.count = 1;
    b.elementwise("final_norm", tokens * d, 1.0, 1.0, norm_flops);
    b.matmul("lm_head", logit_rows, d, model.vocab_size);
    if training {
        // Fused softmax cross-entropy: reads logits, writes their gradient.
        b.elementwise_fwd_only(
            "cross_entropy",
            logit_rows * model.vocab_size,
            1.0,
            1.0,
            6.0,
        );
    }

    let mut ops = b.finish();
    if training {
        ops.push(adamw(model.param_count().total, dtype));
    }
    ops
}

/// Mixed-precision AdamW: per parameter, reads the FP32 master weight, gradient, m and v
/// (16 B), writes the weight, m and v (12 B) and the working-precision weight copy.
fn adamw(params: u64, dtype: Dtype) -> Op {
    let p = params as f64;
    Op {
        name: "adamw".into(),
        phase: Phase::Optimizer,
        unit: Unit::Vector,
        flops: 12.0 * p,
        bytes: (28.0 + dtype.bytes()) * p,
        count: 1,
    }
}

struct Builder {
    dtype: Dtype,
    training: bool,
    /// Executions per step for ops pushed next.
    count: u64,
    forward: Vec<Op>,
    backward: Vec<Op>,
}

impl Builder {
    fn new(dtype: Dtype, training: bool) -> Self {
        Self {
            dtype,
            training,
            count: 1,
            forward: Vec::new(),
            backward: Vec::new(),
        }
    }

    fn matmul(&mut self, name: &str, m: u64, k: u64, n: u64) {
        let fwd = Op {
            count: self.count,
            ..matmul(name, m, k, n, self.dtype)
        };
        if self.training {
            // dX = dY·Wᵀ and dW = Xᵀ·dY have the forward GEMM's FLOPs and operand sizes.
            for grad in ["dx", "dw"] {
                self.backward.push(Op {
                    name: format!("{name}.{grad}"),
                    phase: Phase::Backward,
                    ..fwd.clone()
                });
            }
        }
        self.forward.push(fwd);
    }

    /// Streaming op over tensors of `elems` elements: reads `reads` of them, writes `writes`.
    /// Its backward reads the forward inputs plus the incoming gradient and writes one
    /// gradient per input.
    fn elementwise(
        &mut self,
        name: &str,
        elems: u64,
        reads: f64,
        writes: f64,
        flops_per_elem: f64,
    ) {
        self.elementwise_fwd_only(name, elems, reads, writes, flops_per_elem);
        if self.training {
            let bwd = self.streaming(
                format!("{name}.bwd"),
                Phase::Backward,
                elems,
                reads + 1.0,
                reads,
                2.0 * flops_per_elem,
            );
            self.backward.push(bwd);
        }
    }

    fn elementwise_fwd_only(
        &mut self,
        name: &str,
        elems: u64,
        reads: f64,
        writes: f64,
        flops_per_elem: f64,
    ) {
        let fwd = self.streaming(
            name.into(),
            Phase::Forward,
            elems,
            reads,
            writes,
            flops_per_elem,
        );
        self.forward.push(fwd);
    }

    fn streaming(
        &self,
        name: String,
        phase: Phase,
        elems: u64,
        reads: f64,
        writes: f64,
        flops_per_elem: f64,
    ) -> Op {
        let elems = elems as f64;
        Op {
            name,
            phase,
            unit: Unit::Vector,
            flops: elems * flops_per_elem,
            bytes: self.dtype.bytes() * elems * (reads + writes),
            count: self.count,
        }
    }

    fn attention(&mut self, batch: u64, q_dim: u64, kv_dim: u64, q_len: u64, past_len: u64) {
        let fwd = Op {
            count: self.count,
            ..attention(batch, q_dim, kv_dim, q_len, past_len, self.dtype)
        };
        if self.training {
            // FlashAttention-2 backward runs 5 forward-sized matmuls (score recompute plus
            // dV, dP, dQ, dK), reads Q, K, V, O, dO and writes dQ, dK, dV: twice the forward traffic.
            self.backward.push(Op {
                name: "attention.bwd".into(),
                phase: Phase::Backward,
                flops: 2.5 * fwd.flops,
                bytes: 2.0 * fwd.bytes,
                ..fwd.clone()
            });
        }
        self.forward.push(fwd);
    }

    fn finish(mut self) -> Vec<Op> {
        self.backward.reverse();
        self.forward.append(&mut self.backward);
        self.forward
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_matmul_counts() {
        let op = matmul("gemm", 1024, 1024, 1024, Dtype::Bf16);
        assert_eq!(op.flops, 2.0 * 1024f64.powi(3));
        assert_eq!(op.bytes, 2.0 * 3.0 * 1024f64.powi(2));
    }

    #[test]
    fn causal_pairs_prefill_and_decode() {
        // Prefill of 4 tokens: 1 + 2 + 3 + 4.
        assert_eq!(causal_pairs(4, 0), 10.0);
        // Decoding one token over 7 cached ones sees all 8.
        assert_eq!(causal_pairs(1, 7), 8.0);
    }

    /// Llama-3 8B heads: 32 query heads and 8 KV heads of 128, so q_dim 4096 and kv_dim 1024.
    #[test]
    fn attention_prefill_counts() {
        let op = attention(1, 4096, 1024, 4096, 0, Dtype::Bf16);
        // 4 * (4096 * 4097 / 2 pairs) * 4096.
        assert_eq!(op.flops, 137_472_507_904.0);
        // Q and O: 2 * 4096 * 4096, K and V: 2 * 4096 * 1024, at 2 bytes.
        assert_eq!(op.bytes, 83_886_080.0);
    }

    #[test]
    fn attention_decode_reads_the_kv_cache() {
        let op = attention(1, 4096, 1024, 1, 4095, Dtype::Bf16);
        // One query over 4096 keys.
        assert_eq!(op.flops, 4.0 * 4096.0 * 4096.0);
        // Q and O: 2 * 4096, K and V: 2 * 4096 * 1024, at 2 bytes.
        assert_eq!(op.bytes, 16_793_600.0);
    }
}

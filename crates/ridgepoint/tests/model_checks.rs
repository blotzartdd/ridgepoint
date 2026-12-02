//! Checks against hand-computed values and published parameter counts.

use std::path::PathBuf;

use ridgepoint::{
    Dtype, Hardware, ModelConfig, Workload,
    ops::{Unit, build_ops, causal_pairs},
    predict,
};

fn configs() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs")
}

fn model(name: &str) -> ModelConfig {
    ModelConfig::from_toml_file(configs().join("models").join(name)).unwrap()
}

fn hardware(name: &str) -> Hardware {
    Hardware::from_toml_file(configs().join("hardware").join(name)).unwrap()
}

#[test]
fn param_counts_match_published_checkpoints() {
    // Hugging Face checkpoint sizes.
    assert_eq!(model("gpt2_small.toml").param_count().total, 124_439_808);
    assert_eq!(model("llama3_2_1b.toml").param_count().total, 1_235_814_400);
    assert_eq!(model("llama3_8b.toml").param_count().total, 8_030_261_248);
    assert_eq!(model("llama3_70b.toml").param_count().total, 70_553_706_496);
}

#[test]
fn llama3_8b_kv_cache_is_128_kib_per_token() {
    // 2 (K and V) * 32 layers * 8 heads * 128 head_dim * 2 bytes.
    assert_eq!(
        model("llama3_8b.toml").kv_cache_bytes_per_token(Dtype::Bf16),
        131_072.0
    );
}

#[test]
fn all_hardware_configs_load() {
    for name in ["h100_sxm.toml", "a100_sxm_80gb.toml", "l4.toml", "t4.toml"] {
        hardware(name);
    }
}

#[test]
fn t4_rejects_bf16() {
    let result = predict(
        &hardware("t4.toml"),
        &model("gpt2_small.toml"),
        Workload::Prefill {
            batch: 1,
            seq_len: 128,
        },
        Dtype::Bf16,
    );
    assert!(result.is_err());
}

/// Training matmul FLOPs = 6 * tokens * (matmul weights) + attention fwd (1x) and bwd (2.5x).
#[test]
fn training_matmul_flops_follow_6nt_rule() {
    let m = model("llama3_8b.toml");
    let (batch, seq_len) = (2, 512);
    let ops = build_ops(&m, Workload::Train { batch, seq_len }, Dtype::Bf16);
    let matmul_flops: f64 = ops
        .iter()
        .filter(|op| op.unit == Unit::Matmul)
        .map(|op| op.total_flops())
        .sum();

    let (d, kv, ff, l) = (
        m.d_model as f64,
        m.kv_dim() as f64,
        m.d_ff as f64,
        m.n_layers as f64,
    );
    let layer_weights = d * (d + 2.0 * kv) + d * d + 3.0 * d * ff;
    let matmul_weights = l * layer_weights + d * m.vocab_size as f64;
    let tokens = (batch * seq_len) as f64;
    let attention = l * 3.5 * 4.0 * batch as f64 * d * causal_pairs(seq_len, 0);
    let expected = 6.0 * tokens * matmul_weights + attention;

    assert!(
        (matmul_flops - expected).abs() / expected < 1e-12,
        "{matmul_flops} vs {expected}"
    );
}

/// Batch-1 decode streams every matmul weight once per token, so it is memory-bound and
/// its time is close to weight bytes / bandwidth.
#[test]
fn batch1_decode_is_weight_streaming_bound() {
    let m = model("llama3_8b.toml");
    let hw = hardware("h100_sxm.toml");
    let p = predict(
        &hw,
        &m,
        Workload::Decode {
            batch: 1,
            context_len: 128,
        },
        Dtype::Bf16,
    )
    .unwrap();

    assert!(p.time_by_bound.memory_s / p.step_time_s > 0.99);
    let params = m.param_count();
    // Embedding rows are gathered, not streamed.
    let streamed_bytes = (params.total - params.embedding) as f64 * 2.0;
    let expected_s = streamed_bytes / (hw.hbm_bandwidth_gb_s * 1e9);
    let rel_err = (p.step_time_s - expected_s).abs() / expected_s;
    assert!(
        rel_err < 0.02,
        "predicted {} s, expected ~{expected_s} s",
        p.step_time_s
    );
}

#[test]
fn large_batch_prefill_is_compute_bound() {
    let p = predict(
        &hardware("h100_sxm.toml"),
        &model("llama3_8b.toml"),
        Workload::Prefill {
            batch: 4,
            seq_len: 2048,
        },
        Dtype::Bf16,
    )
    .unwrap();
    assert!(p.time_by_bound.compute_s > p.time_by_bound.memory_s);
}

use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use ridgepoint::{
    Dtype, Hardware, ModelConfig, Prediction, Workload,
    ops::{self, Op},
    roofline::{Bound, OpTiming, time_op},
};

#[derive(Parser)]
#[command(
    version,
    about = "Analytical roofline model for transformer training and inference"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Predict the time of one training or inference step.
    Predict(PredictArgs),
    /// Predict a single [m, k] x [k, n] GEMM, for comparison with bench/gemm.py.
    Gemm(GemmArgs),
    /// Predict a single fused attention call, for comparison with bench/attention.py.
    Attention(AttentionArgs),
}

#[derive(Args)]
struct PredictArgs {
    /// Hardware config (TOML).
    #[arg(long)]
    hw: PathBuf,
    /// Model config (TOML).
    #[arg(long)]
    model: PathBuf,
    #[arg(long, value_enum)]
    mode: Mode,
    #[arg(long, default_value_t = 1)]
    batch: u64,
    /// Tokens per sequence; for decode, the number of tokens already in the KV cache.
    #[arg(long)]
    seq_len: u64,
    #[arg(long, default_value = "bf16")]
    dtype: Dtype,
    /// Number of ops to list, slowest first (0 lists all).
    #[arg(long, default_value_t = 12)]
    top: usize,
    /// Print the full prediction as JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum Mode {
    Train,
    Prefill,
    Decode,
}

#[derive(Args)]
struct GemmArgs {
    /// Hardware config (TOML).
    #[arg(long)]
    hw: PathBuf,
    #[arg(short)]
    m: u64,
    #[arg(short)]
    k: u64,
    #[arg(short)]
    n: u64,
    #[arg(long, default_value = "bf16")]
    dtype: Dtype,
    /// Print the prediction as JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct AttentionArgs {
    /// Hardware config (TOML).
    #[arg(long)]
    hw: PathBuf,
    #[arg(long, default_value_t = 1)]
    batch: u64,
    #[arg(long)]
    n_heads: u64,
    /// Key/value heads; fewer than --n-heads means grouped-query attention.
    #[arg(long)]
    n_kv_heads: u64,
    #[arg(long)]
    head_dim: u64,
    /// New tokens per sequence: the prompt length for prefill, 1 for decode.
    #[arg(long)]
    q_len: u64,
    /// Keys each sequence attends to, including the new tokens (cached + q_len).
    #[arg(long)]
    kv_len: u64,
    #[arg(long, default_value = "bf16")]
    dtype: Dtype,
    /// Print the prediction as JSON.
    #[arg(long)]
    json: bool,
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Predict(args) => run_predict(args),
        Command::Gemm(args) => run_gemm(args),
        Command::Attention(args) => run_attention(args),
    }
}

fn run_predict(args: PredictArgs) -> Result<()> {
    let hw = Hardware::from_toml_file(&args.hw)?;
    let model = ModelConfig::from_toml_file(&args.model)?;
    let workload = match args.mode {
        Mode::Train => Workload::Train {
            batch: args.batch,
            seq_len: args.seq_len,
        },
        Mode::Prefill => Workload::Prefill {
            batch: args.batch,
            seq_len: args.seq_len,
        },
        Mode::Decode => Workload::Decode {
            batch: args.batch,
            context_len: args.seq_len,
        },
    };
    let prediction = ridgepoint::predict(&hw, &model, workload, args.dtype)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&prediction)?);
    } else {
        print_prediction(&prediction, &hw, args.top)?;
    }
    Ok(())
}

fn run_gemm(args: GemmArgs) -> Result<()> {
    let hw = Hardware::from_toml_file(&args.hw)?;
    let op = ops::matmul("gemm", args.m, args.k, args.n, args.dtype);
    let title = format!(
        "GEMM [{}, {}] x [{}, {}], {} on {}",
        args.m, args.k, args.k, args.n, args.dtype, hw.name
    );
    print_op(&op, &hw, args.dtype, args.json, &title)
}

fn run_attention(args: AttentionArgs) -> Result<()> {
    if args.n_kv_heads == 0 || !args.n_heads.is_multiple_of(args.n_kv_heads) {
        bail!("--n-heads must be a multiple of --n-kv-heads");
    }
    let Some(past_len) = args.kv_len.checked_sub(args.q_len) else {
        bail!("--kv-len counts the new tokens too, so it must be at least --q-len");
    };
    let hw = Hardware::from_toml_file(&args.hw)?;
    let op = ops::attention(
        args.batch,
        args.n_heads * args.head_dim,
        args.n_kv_heads * args.head_dim,
        args.q_len,
        past_len,
        args.dtype,
    );
    let title = format!(
        "attention, batch {}, {}/{} heads of {}, {} queries over {} keys, {} on {}",
        args.batch,
        args.n_heads,
        args.n_kv_heads,
        args.head_dim,
        args.q_len,
        args.kv_len,
        args.dtype,
        hw.name
    );
    print_op(&op, &hw, args.dtype, args.json, &title)
}

fn print_op(op: &Op, hw: &Hardware, dtype: Dtype, json: bool, title: &str) -> Result<()> {
    let t = time_op(op, hw, dtype)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&t)?);
        return Ok(());
    }
    println!("{title}");
    println!("work        {}FLOP, {}B", si(op.flops), si(op.bytes));
    println!(
        "intensity   {:.1} FLOP/B (ridge point {:.1} FLOP/B)",
        op.arithmetic_intensity(),
        hw.ridge_point(dtype)?
    );
    println!("compute     {}", fmt_time(t.compute_s));
    println!("memory      {}", fmt_time(t.memory_s));
    println!(
        "predicted   {} ({}-bound, {}FLOP/s)",
        fmt_time(t.time_s),
        bound_str(t.bound),
        si(op.flops / t.time_s)
    );
    Ok(())
}

fn print_prediction(p: &Prediction, hw: &Hardware, top: usize) -> Result<()> {
    let workload = match p.workload {
        Workload::Train { batch, seq_len } => format!("train, batch {batch} x {seq_len} tokens"),
        Workload::Prefill { batch, seq_len } => {
            format!("prefill, batch {batch} x {seq_len} tokens")
        }
        Workload::Decode { batch, context_len } => {
            format!("decode, batch {batch}, context {context_len}")
        }
    };
    println!("{} on {}: {workload}, {}\n", p.model, p.hardware, p.dtype);

    println!(
        "{:<22} {:<9} {:>5} {:>10} {:>10} {:>8} {:>10} {:>6}  bound",
        "op", "phase", "count", "FLOP", "bytes", "FLOP/B", "time", "share"
    );
    let mut ops: Vec<&OpTiming> = p.ops.iter().collect();
    ops.sort_by(|a, b| b.total_s().total_cmp(&a.total_s()));
    let shown = if top == 0 {
        ops.len()
    } else {
        top.min(ops.len())
    };
    for t in &ops[..shown] {
        println!(
            "{:<22} {:<9} {:>5} {:>10} {:>10} {:>8.1} {:>10} {:>5.1}%  {}",
            t.op.name,
            serde_json::to_value(t.op.phase)?
                .as_str()
                .unwrap_or_default(),
            t.op.count,
            si(t.op.total_flops()),
            si(t.op.total_bytes()),
            t.op.arithmetic_intensity(),
            fmt_time(t.total_s()),
            100.0 * t.total_s() / p.step_time_s,
            bound_str(t.bound),
        );
    }
    if shown < ops.len() {
        println!("... {} more ops (--top 0 lists all)", ops.len() - shown);
    }

    let b = &p.time_by_bound;
    println!();
    println!(
        "step time     {}  (compute-bound {}, memory-bound {}, overhead {})",
        fmt_time(p.step_time_s),
        fmt_time(b.compute_s),
        fmt_time(b.memory_s),
        fmt_time(b.overhead_s)
    );
    println!("throughput    {:.0} tokens/s", p.tokens_per_s);
    println!(
        "matmul util   {:.1}% of {}FLOP/s {} peak",
        100.0 * p.matmul_utilization,
        si(hw.peak_matmul_flops(p.dtype)?),
        p.dtype
    );
    if let Some(mem) = &p.memory {
        println!(
            "memory        weights {}B + KV cache {}B of {}B{}",
            si(mem.weights_bytes),
            si(mem.kv_cache_bytes),
            si(mem.capacity_bytes),
            if mem.fits() { "" } else { "  (DOES NOT FIT)" }
        );
    }
    Ok(())
}

fn bound_str(bound: Bound) -> &'static str {
    match bound {
        Bound::Compute => "compute",
        Bound::Memory => "memory",
        Bound::Overhead => "overhead",
    }
}

/// Decimal SI prefix, e.g. 1.23e12 -> "1.23 T".
fn si(x: f64) -> String {
    const PREFIXES: [&str; 7] = ["", "K", "M", "G", "T", "P", "E"];
    let mut x = x;
    let mut i = 0;
    while x.abs() >= 1000.0 && i < PREFIXES.len() - 1 {
        x /= 1000.0;
        i += 1;
    }
    format!("{x:.2} {}", PREFIXES[i])
}

fn fmt_time(s: f64) -> String {
    if s == 0.0 {
        "0".into()
    } else if s >= 1.0 {
        format!("{s:.2} s")
    } else if s >= 1e-3 {
        format!("{:.2} ms", s * 1e3)
    } else {
        format!("{:.2} us", s * 1e6)
    }
}

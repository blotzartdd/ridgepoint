use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{Dtype, Error, Result, config::load_toml};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MlpKind {
    /// `down(gelu(up(x)))`, as in GPT-2.
    Gelu,
    /// `down(silu(gate(x)) * up(x))`, as in Llama.
    Swiglu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NormKind {
    /// Scale and shift: 2 parameters per channel.
    LayerNorm,
    /// Scale only: 1 parameter per channel.
    RmsNorm,
}

/// Decoder-only pre-norm transformer.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    pub name: String,
    pub n_layers: u64,
    pub d_model: u64,
    pub n_heads: u64,
    /// Fewer than `n_heads` means grouped-query attention.
    pub n_kv_heads: u64,
    pub d_ff: u64,
    pub vocab_size: u64,
    pub mlp: MlpKind,
    pub norm: NormKind,
    /// Linear layers carry bias vectors (GPT-2 style).
    #[serde(default)]
    pub bias: bool,
    /// The LM head reuses the token embedding matrix.
    #[serde(default)]
    pub tied_embeddings: bool,
    /// Size of a learned absolute position table. Absent means RoPE.
    #[serde(default)]
    pub learned_positions: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ParamCount {
    pub embedding: u64,
    pub per_layer: u64,
    pub lm_head: u64,
    pub total: u64,
}

impl ModelConfig {
    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self> {
        let model: Self = load_toml(path.as_ref())?;
        model.validate()?;
        Ok(model)
    }

    pub fn validate(&self) -> Result<()> {
        let dims = [
            self.n_layers,
            self.d_model,
            self.n_heads,
            self.n_kv_heads,
            self.d_ff,
            self.vocab_size,
        ];
        if dims.contains(&0) {
            return Err(Error::InvalidConfig(format!(
                "{}: dimensions must be non-zero",
                self.name
            )));
        }
        if !self.d_model.is_multiple_of(self.n_heads) {
            return Err(Error::InvalidConfig(format!(
                "{}: d_model must be divisible by n_heads",
                self.name
            )));
        }
        if !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return Err(Error::InvalidConfig(format!(
                "{}: n_heads must be divisible by n_kv_heads",
                self.name
            )));
        }
        Ok(())
    }

    pub fn head_dim(&self) -> u64 {
        self.d_model / self.n_heads
    }

    /// Width of the K (or V) projection output.
    pub fn kv_dim(&self) -> u64 {
        self.n_kv_heads * self.head_dim()
    }

    pub fn param_count(&self) -> ParamCount {
        let d = self.d_model;
        let linear = |d_in: u64, d_out: u64| d_in * d_out + if self.bias { d_out } else { 0 };
        let norm = match self.norm {
            NormKind::LayerNorm => 2 * d,
            NormKind::RmsNorm => d,
        };
        let attention = linear(d, d + 2 * self.kv_dim()) + linear(d, d);
        let mlp = match self.mlp {
            MlpKind::Gelu => linear(d, self.d_ff) + linear(self.d_ff, d),
            MlpKind::Swiglu => linear(d, 2 * self.d_ff) + linear(self.d_ff, d),
        };
        let per_layer = 2 * norm + attention + mlp;
        let embedding = (self.vocab_size + self.learned_positions.unwrap_or(0)) * d;
        let lm_head = if self.tied_embeddings {
            0
        } else {
            self.vocab_size * d
        };
        ParamCount {
            embedding,
            per_layer,
            lm_head,
            total: embedding + self.n_layers * per_layer + norm + lm_head,
        }
    }

    /// K and V for one token across all layers.
    pub fn kv_cache_bytes_per_token(&self, dtype: Dtype) -> f64 {
        (2 * self.n_layers * self.kv_dim()) as f64 * dtype.bytes()
    }
}

use std::path::PathBuf;

use crate::Dtype;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("failed to read {path}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse {path}")]
    Parse {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
    #[error("invalid config: {0}")]
    InvalidConfig(String),
    #[error("{hardware} has no matmul peak for {dtype}")]
    UnsupportedDtype { hardware: String, dtype: Dtype },
}

pub type Result<T> = std::result::Result<T, Error>;

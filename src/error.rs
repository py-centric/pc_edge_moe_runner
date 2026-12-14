//! Error types for pc_edge_moe_runner

use std::fmt;
use std::io;
use std::num::{ParseFloatError, ParseIntError};

#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    ParseInt(ParseIntError),
    ParseFloat(ParseFloatError),
    InvalidRequest(String),
    ModelNotFound(String),
    MemoryExceeded { requested: u64, limit: u64 },
    BudgetExceeded { requested: u64, limit: u64 },
    QuantizationError(String),
    PiiError(String),
    StorageError(String),
    ServerError(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "IO error: {}", e),
            Error::ParseInt(e) => write!(f, "Parse error: {}", e),
            Error::ParseFloat(e) => write!(f, "Parse float error: {}", e),
            Error::InvalidRequest(msg) => write!(f, "Invalid request: {}", msg),
            Error::ModelNotFound(name) => write!(f, "Model not found: {}", name),
            Error::MemoryExceeded { requested, limit } => {
                write!(
                    f,
                    "Memory exceeded: requested {} MB, limit {} MB",
                    requested, limit
                )
            }
            Error::BudgetExceeded { requested, limit } => {
                write!(
                    f,
                    "Budget exceeded: requested {} cents, limit {} cents",
                    requested, limit
                )
            }
            Error::QuantizationError(msg) => write!(f, "Quantization error: {}", msg),
            Error::PiiError(msg) => write!(f, "PII error: {}", msg),
            Error::StorageError(msg) => write!(f, "Storage error: {}", msg),
            Error::ServerError(msg) => write!(f, "Server error: {}", msg),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            Error::ParseInt(e) => Some(e),
            Error::ParseFloat(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<ParseIntError> for Error {
    fn from(e: ParseIntError) -> Self {
        Error::ParseInt(e)
    }
}

impl From<ParseFloatError> for Error {
    fn from(e: ParseFloatError) -> Self {
        Error::ParseFloat(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

//! pc_edge_moe_runner - Sovereign RAM/NVMe Edge MoE Runner
//! Hexagonal Architecture: Core domain, Driver/Driven ports, Adapters

pub mod core;
pub mod ports;
pub mod adapters;
pub mod dto;
pub mod error;

// Re-export core types (not ports to avoid ambiguity)
pub use core::{
    MoeEngine, DefaultMemoryPlanner, DefaultQuantizationCalculator, DefaultPiiBlinder,
    MemoryCheckpointStore, MemoryPlanner, QuantizationCalculator, PiiBlinder, CheckpointStore,
    ModelRegistry,
};
pub use adapters::{HttpServerAdapter, SqliteCheckpointStore, FernetPiiBlinder, MemoryModelRegistry, handle_connection};
pub use dto::*;
pub use error::*;
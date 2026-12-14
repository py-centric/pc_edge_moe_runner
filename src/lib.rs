//! pc_edge_moe_runner - Sovereign RAM/NVMe Edge MoE Runner
//! Hexagonal Architecture: Core domain, Driver/Driven ports, Adapters

pub mod adapters;
pub mod core;
pub mod dto;
pub mod error;
pub mod ports;

// Re-export core types (not ports to avoid ambiguity)
pub use adapters::{
    handle_connection, FernetPiiBlinder, HttpServerAdapter, MemoryModelRegistry,
    SqliteCheckpointStore,
};
pub use core::{
    CheckpointStore, DefaultMemoryPlanner, DefaultPiiBlinder, DefaultQuantizationCalculator,
    MemoryCheckpointStore, MemoryPlanner, ModelRegistry, MoeEngine, PiiBlinder,
    QuantizationCalculator,
};
pub use dto::*;
pub use error::*;

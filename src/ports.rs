//! Ports (Interfaces) for Hexagonal Architecture

use crate::dto::*;
use crate::error::*;
use std::net::SocketAddr;

/// Driver Port: Inference Gateway (OpenAI-compatible API)
pub trait InferenceGateway: Send + Sync {
    fn handle_inference(&self, request: InferenceRequest) -> Result<InferenceResponse>;
    fn handle_models(&self) -> Result<ModelsResponse>;
    fn handle_health(&self) -> Result<HealthResponse>;
}

/// Driver Port: CLI Interface
pub trait CliInterface: Send + Sync {
    fn run_plan(&self, request: PlanRequest) -> Result<PlanResponse>;
    fn run_infer(&self, request: InferenceRequest) -> Result<InferenceResponse>;
    fn run_serve(&self, addr: SocketAddr) -> Result<()>;
}

// Re-export driven port traits from core to avoid duplication
pub use crate::core::{
    CheckpointStore, MemoryPlanner, ModelRegistry, PiiBlinder, QuantizationCalculator,
};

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

/// Driven Port: Memory Planner
pub trait MemoryPlanner: Send + Sync {
    fn plan(&self, model: &ModelConfig, max_tokens: u32) -> Result<MemoryPlan>;
}

/// Driven Port: Quantization Calculator
pub trait QuantizationCalculator: Send + Sync {
    fn calculate_fit(&self, model: &ModelConfig, quantization: &str, available_ram_mb: u64) -> Result<QuantizationFit>;
}

/// Driven Port: PII Blinding Service
pub trait PiiBlinder: Send + Sync {
    fn encrypt(&self, plaintext: &str) -> Result<String>;
    fn decrypt(&self, ciphertext: &str) -> Result<String>;
}

/// Driven Port: Checkpoint Store
pub trait CheckpointStore: Send + Sync {
    fn save(&self, checkpoint: Checkpoint) -> Result<()>;
    fn load(&self, run_id: &str) -> Result<Option<Checkpoint>>;
}

/// Driven Port: Model Registry
pub trait ModelRegistry: Send + Sync {
    fn register(&self, config: ModelConfig) -> Result<()>;
    fn get(&self, basename: &str) -> Result<ModelConfig>;
    fn list(&self) -> Vec<ModelConfig>;
}

// Blanket implementations for Box<dyn Trait> to allow trait objects as concrete types
impl MemoryPlanner for Box<dyn MemoryPlanner> {
    fn plan(&self, model: &ModelConfig, max_tokens: u32) -> Result<MemoryPlan> {
        (**self).plan(model, max_tokens)
    }
}

impl QuantizationCalculator for Box<dyn QuantizationCalculator> {
    fn calculate_fit(&self, model: &ModelConfig, quantization: &str, available_ram_mb: u64) -> Result<QuantizationFit> {
        (**self).calculate_fit(model, quantization, available_ram_mb)
    }
}

impl PiiBlinder for Box<dyn PiiBlinder> {
    fn encrypt(&self, plaintext: &str) -> Result<String> {
        (**self).encrypt(plaintext)
    }
    fn decrypt(&self, ciphertext: &str) -> Result<String> {
        (**self).decrypt(ciphertext)
    }
}

impl CheckpointStore for Box<dyn CheckpointStore> {
    fn save(&self, checkpoint: Checkpoint) -> Result<()> {
        (**self).save(checkpoint)
    }
    fn load(&self, run_id: &str) -> Result<Option<Checkpoint>> {
        (**self).load(run_id)
    }
}

impl ModelRegistry for Box<dyn ModelRegistry> {
    fn register(&self, config: ModelConfig) -> Result<()> {
        (**self).register(config)
    }
    fn get(&self, basename: &str) -> Result<ModelConfig> {
        (**self).get(basename)
    }
    fn list(&self) -> Vec<ModelConfig> {
        (**self).list()
    }
}
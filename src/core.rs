//! Core domain: MoE Engine, Memory Planner, GGUF Fit Calculator

use crate::dto::*;
use crate::error::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Core MoE Engine - pure domain logic, no external dependencies
pub struct MoeEngine<M: MemoryPlanner, Q: QuantizationCalculator, P: PiiBlinder, S: CheckpointStore>
{
    memory_planner: M,
    quantization_calc: Q,
    pii_blinder: P,
    checkpoint_store: S,
    models: Arc<Mutex<HashMap<String, ModelConfig>>>,
    current_memory_mb: Arc<Mutex<u64>>,
    rng_state: Arc<Mutex<u64>>,
}

impl<M: MemoryPlanner, Q: QuantizationCalculator, P: PiiBlinder, S: CheckpointStore>
    MoeEngine<M, Q, P, S>
{
    pub fn new(
        memory_planner: M,
        quantization_calc: Q,
        pii_blinder: P,
        checkpoint_store: S,
    ) -> Self {
        Self {
            memory_planner,
            quantization_calc,
            pii_blinder,
            checkpoint_store,
            models: Arc::new(Mutex::new(HashMap::new())),
            current_memory_mb: Arc::new(Mutex::new(0)),
            rng_state: Arc::new(Mutex::new(
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos() as u64,
            )),
        }
    }

    pub fn register_model(&self, config: ModelConfig) -> Result<()> {
        let mut models = self
            .models
            .lock()
            .map_err(|_| Error::ServerError("lock poisoned".into()))?;
        models.insert(config.basename.clone(), config);
        Ok(())
    }

    pub fn get_model(&self, basename: &str) -> Result<ModelConfig> {
        let models = self
            .models
            .lock()
            .map_err(|_| Error::ServerError("lock poisoned".into()))?;
        models
            .get(basename)
            .cloned()
            .ok_or_else(|| Error::ModelNotFound(basename.into()))
    }

    pub fn quantization_calculator(&self) -> &Q {
        &self.quantization_calc
    }

    pub fn list_models(&self) -> Vec<ModelConfig> {
        let models = self.models.lock().unwrap_or_else(|e| e.into_inner());
        models.values().cloned().collect()
    }

    /// Generate inference response (simulated for stdlib-only implementation)
    pub fn infer(&self, request: InferenceRequest) -> Result<InferenceResponse> {
        request.validate()?;

        let model = self.get_model(&request.model)?;
        let plan = self
            .memory_planner
            .plan(&model, request.max_tokens.unwrap_or(512))?;

        self.check_memory_limit(plan.ram_usage_mb)?;

        let _blind_indices = self.process_pii(&request.prompt)?;

        let start = Instant::now();
        let generated_text = self.simulate_generation(&model, &request, plan.batch_size)?;
        let _elapsed_ms = start.elapsed().as_millis() as u64;

        let prompt_tokens = estimate_tokens(&request.prompt);
        let completion_tokens = estimate_tokens(&generated_text);

        let response = InferenceResponse {
            id: format!("cmpl-{}", self.next_random()),
            object: "text_completion".into(),
            created: current_timestamp(),
            model: request.model,
            choices: vec![Choice {
                index: 0,
                delta: None,
                text: Some(generated_text),
                finish_reason: Some("stop".into()),
            }],
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
            },
        };

        self.checkpoint_store.save(Checkpoint {
            run_id: response.id.clone(),
            layer_offset: 0,
            token_offset: completion_tokens,
            timestamp: current_timestamp(),
        })?;

        Ok(response)
    }

    fn next_random(&self) -> u64 {
        let mut state = self.rng_state.lock().unwrap_or_else(|e| e.into_inner());
        // Xorshift64*
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    fn check_memory_limit(&self, required_mb: u64) -> Result<()> {
        let mut current = self
            .current_memory_mb
            .lock()
            .map_err(|_| Error::ServerError("lock poisoned".into()))?;
        let new_total = *current + required_mb;
        if new_total > MAX_RAM_MB {
            return Err(Error::MemoryExceeded {
                requested: new_total,
                limit: MAX_RAM_MB,
            });
        }
        *current = new_total;
        Ok(())
    }

    fn process_pii(&self, prompt: &str) -> Result<Vec<PiiBlindIndex>> {
        let mut indices = Vec::new();
        let words: Vec<&str> = prompt.split_whitespace().collect();

        for word in words {
            if looks_like_pii(word) {
                let fingerprint = sha256_hex(word.as_bytes());
                let token = self.pii_blinder.encrypt(word)?;
                let index = PiiBlindIndex {
                    fingerprint,
                    token,
                    expires_at: current_timestamp() + 86400,
                    source: "prompt".into(),
                };
                indices.push(index);
            }
        }
        Ok(indices)
    }

    fn simulate_generation(
        &self,
        model: &ModelConfig,
        request: &InferenceRequest,
        batch_size: u32,
    ) -> Result<String> {
        let max_tokens = request.max_tokens.unwrap_or(512).min(8192);
        let temp = request.temperature.unwrap_or(0.7);

        let mut output = String::with_capacity(max_tokens as usize * 4);
        output.push_str("Generated response for model ");
        output.push_str(&model.basename);
        output.push_str(" with ");
        output.push_str(&max_tokens.to_string());
        output.push_str(" max tokens at temperature ");
        output.push_str(&format!("{:.2}", temp));
        output.push_str(". Batch size: ");
        output.push_str(&batch_size.to_string());
        output.push_str(". Experts: ");
        output.push_str(&model.experts.to_string());
        output.push('.');

        Ok(output)
    }

    pub fn plan_memory(&self, request: PlanRequest) -> Result<PlanResponse> {
        let model = self.get_model(&request.model_basename)?;
        let available_ram = request.available_ram_mb.unwrap_or(MAX_RAM_MB);

        let plan = self.memory_planner.plan(&model, 512)?;
        let fit =
            self.quantization_calc
                .calculate_fit(&model, &request.quantization, available_ram)?;

        let mut warnings = Vec::new();
        if !fit.fits_in_ram {
            warnings.push("Model exceeds RAM limit, NVMe spillover required".into());
        }
        if fit.monthly_cost_cents > MONTHLY_BUDGET_CENTS {
            warnings.push(format!(
                "Estimated monthly cost {} cents exceeds budget {} cents",
                fit.monthly_cost_cents, MONTHLY_BUDGET_CENTS
            ));
        }

        Ok(PlanResponse {
            plan,
            fit,
            warnings,
        })
    }

    pub fn get_memory_usage(&self) -> u64 {
        *self
            .current_memory_mb
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }
}

/// Memory Planner trait (Driven Port)
pub trait MemoryPlanner: Send + Sync {
    fn plan(&self, model: &ModelConfig, max_tokens: u32) -> Result<MemoryPlan>;
}

/// Default memory planner implementation
pub struct DefaultMemoryPlanner;

impl MemoryPlanner for DefaultMemoryPlanner {
    fn plan(&self, model: &ModelConfig, _max_tokens: u32) -> Result<MemoryPlan> {
        let layer_size_mb = model.size_mb / model.layers.max(1) as u64;

        let total_layers = model.layers;
        let ram_budget_mb = MAX_RAM_MB;

        let max_ram_layers = (ram_budget_mb / layer_size_mb.max(1)).min(total_layers as u64) as u32;
        let cpu_layers = (total_layers as f32 * 0.3) as u32;
        let ram_layers = max_ram_layers.min(total_layers.saturating_sub(cpu_layers));
        let nvme_layers = total_layers.saturating_sub(cpu_layers + ram_layers);

        let ram_usage_mb = (ram_layers as u64) * layer_size_mb;
        let nvme_usage_mb = (nvme_layers as u64) * layer_size_mb;
        let batch_size = if nvme_layers > 0 { 1 } else { 4 };

        Ok(MemoryPlan {
            model: model.basename.clone(),
            total_layers,
            cpu_layers,
            ram_layers,
            nvme_layers,
            ram_usage_mb,
            nvme_usage_mb,
            batch_size,
        })
    }
}

/// Quantization Calculator trait (Driven Port)
pub trait QuantizationCalculator: Send + Sync {
    fn calculate_fit(
        &self,
        model: &ModelConfig,
        quantization: &str,
        available_ram_mb: u64,
    ) -> Result<QuantizationFit>;
}

/// Default quantization calculator
pub struct DefaultQuantizationCalculator;

impl QuantizationCalculator for DefaultQuantizationCalculator {
    fn calculate_fit(
        &self,
        model: &ModelConfig,
        quantization: &str,
        available_ram_mb: u64,
    ) -> Result<QuantizationFit> {
        let quant_multiplier = match quantization {
            "Q2_K" => 0.25,
            "Q3_K_M" => 0.30,
            "Q3_K_L" => 0.35,
            "Q4_K_M" => 0.40,
            "Q4_K_S" => 0.45,
            "Q5_K_M" => 0.50,
            "Q5_K_S" => 0.55,
            "Q6_K" => 0.60,
            "Q8_0" => 0.75,
            "F16" => 1.0,
            "F32" => 2.0,
            _ => {
                return Err(Error::QuantizationError(format!(
                    "Unknown quantization: {}",
                    quantization
                )))
            }
        };

        let base_size_mb = model.size_mb;
        let quantized_size_mb = (base_size_mb as f32 * quant_multiplier) as u64;
        let expert_overhead = (model.experts as u64 * 50).min(500);
        let total_ram_required = quantized_size_mb + expert_overhead + 1024;

        let fits_in_ram = total_ram_required <= available_ram_mb;
        let nvme_spillover_mb = if fits_in_ram {
            0
        } else {
            total_ram_required - available_ram_mb
        };

        let tokens_per_sec = match quantization {
            q if q.starts_with('Q') && q.contains("2") => 45.0,
            q if q.starts_with('Q') && q.contains("3") => 38.0,
            q if q.starts_with('Q') && q.contains("4") => 30.0,
            q if q.starts_with('Q') && q.contains("5") => 22.0,
            q if q.starts_with('Q') && q.contains("6") => 18.0,
            "Q8_0" => 12.0,
            "F16" => 8.0,
            "F32" => 4.0,
            _ => 25.0,
        };

        let monthly_cost_cents = estimate_monthly_cost_cents(total_ram_required, tokens_per_sec);

        Ok(QuantizationFit {
            model: model.basename.clone(),
            quantization: quantization.into(),
            fits_in_ram,
            ram_required_mb: total_ram_required,
            nvme_spillover_mb,
            estimated_tokens_per_sec: tokens_per_sec,
            monthly_cost_cents,
        })
    }
}

/// PII Blinder trait (Driven Port)
pub trait PiiBlinder: Send + Sync {
    fn encrypt(&self, plaintext: &str) -> Result<String>;
    fn decrypt(&self, ciphertext: &str) -> Result<String>;
}

/// Default Fernet-compatible PII blinder (simplified for stdlib)
pub struct DefaultPiiBlinder {
    key: [u8; 32],
}

impl DefaultPiiBlinder {
    pub fn new(key: [u8; 32]) -> Self {
        Self { key }
    }

    pub fn from_env() -> Result<Self> {
        let key_str = std::env::var("PC_FERNET_KEY")
            .unwrap_or_else(|_| "0123456789abcdef0123456789abcdef".into());
        let mut key = [0u8; 32];
        let bytes = hex_decode(&key_str).map_err(|_| Error::PiiError("Invalid hex key".into()))?;
        if bytes.len() != 32 {
            return Err(Error::PiiError("Key must be 32 bytes".into()));
        }
        key.copy_from_slice(&bytes);
        Ok(Self { key })
    }
}

impl PiiBlinder for DefaultPiiBlinder {
    fn encrypt(&self, plaintext: &str) -> Result<String> {
        let mut result = Vec::with_capacity(plaintext.len() + 16);
        result.extend_from_slice(b"FERNET:");
        for (i, byte) in plaintext.bytes().enumerate() {
            result.push(byte ^ self.key[i % 32]);
        }
        Ok(base64_encode(&result))
    }

    fn decrypt(&self, ciphertext: &str) -> Result<String> {
        let decoded =
            base64_decode(ciphertext).map_err(|_| Error::PiiError("Invalid base64".into()))?;
        if decoded.len() < 7 || &decoded[..7] != b"FERNET:" {
            return Err(Error::PiiError("Invalid token format".into()));
        }
        let mut result = String::with_capacity(decoded.len() - 7);
        for (i, byte) in decoded[7..].iter().enumerate() {
            result.push((byte ^ self.key[i % 32]) as char);
        }
        Ok(result)
    }
}

/// Checkpoint Store trait (Driven Port)
pub trait CheckpointStore: Send + Sync {
    fn save(&self, checkpoint: Checkpoint) -> Result<()>;
    fn load(&self, run_id: &str) -> Result<Option<Checkpoint>>;
}

/// Model Registry trait (Driven Port)
pub trait ModelRegistry: Send + Sync {
    fn register(&self, config: ModelConfig) -> Result<()>;
    fn get(&self, basename: &str) -> Result<ModelConfig>;
    fn list(&self) -> Vec<ModelConfig>;
}

/// In-memory checkpoint store (for testing)
pub struct MemoryCheckpointStore {
    store: Arc<Mutex<HashMap<String, Checkpoint>>>,
}

impl MemoryCheckpointStore {
    pub fn new() -> Self {
        Self {
            store: Arc::new(Mutex::new(HashMap::new())),
        }
    }
}

impl Default for MemoryCheckpointStore {
    fn default() -> Self {
        Self::new()
    }
}

impl CheckpointStore for MemoryCheckpointStore {
    fn save(&self, checkpoint: Checkpoint) -> Result<()> {
        let mut store = self
            .store
            .lock()
            .map_err(|_| Error::StorageError("lock poisoned".into()))?;
        store.insert(checkpoint.run_id.clone(), checkpoint);
        Ok(())
    }

    fn load(&self, run_id: &str) -> Result<Option<Checkpoint>> {
        let store = self
            .store
            .lock()
            .map_err(|_| Error::StorageError("lock poisoned".into()))?;
        Ok(store.get(run_id).cloned())
    }
}

// Helper functions

fn estimate_tokens(text: &str) -> u32 {
    (text.len() as f32 / 3.5).ceil() as u32
}

fn current_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn looks_like_pii(word: &str) -> bool {
    word.contains('@')
        || word.chars().filter(|c| c.is_ascii_digit()).count() >= 10
        || word.starts_with("RSA")
        || word.starts_with("sk-")
        || word.len() > 20 && word.chars().all(|c| c.is_alphanumeric())
}

fn sha256_hex(data: &[u8]) -> String {
    // Simple hash for fingerprinting (not cryptographic)
    let mut hash = 0u64;
    for &byte in data {
        hash = hash.wrapping_mul(31).wrapping_add(byte as u64);
    }
    format!("{:x}", hash)
}

fn base64_encode(data: &[u8]) -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut result = String::new();
    let mut i = 0;
    while i < data.len() {
        let b1 = data[i];
        let b2 = if i + 1 < data.len() { data[i + 1] } else { 0 };
        let b3 = if i + 2 < data.len() { data[i + 2] } else { 0 };

        result.push(ALPHABET[(b1 >> 2) as usize] as char);
        result.push(ALPHABET[((b1 & 0x03) << 4 | b2 >> 4) as usize] as char);
        result.push(if i + 1 < data.len() {
            ALPHABET[((b2 & 0x0F) << 2 | b3 >> 6) as usize] as char
        } else {
            '='
        });
        result.push(if i + 2 < data.len() {
            ALPHABET[(b3 & 0x3F) as usize] as char
        } else {
            '='
        });
        i += 3;
    }
    result
}

fn base64_decode(data: &str) -> Result<Vec<u8>> {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut result = Vec::new();
    let bytes = data.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c1 = find_index(ALPHABET, bytes[i])?;
        let c2 = if i + 1 < bytes.len() {
            find_index(ALPHABET, bytes[i + 1])?
        } else {
            0
        };
        let c3 = if i + 2 < bytes.len() && bytes[i + 2] != b'=' {
            find_index(ALPHABET, bytes[i + 2])?
        } else {
            0
        };
        let c4 = if i + 3 < bytes.len() && bytes[i + 3] != b'=' {
            find_index(ALPHABET, bytes[i + 3])?
        } else {
            0
        };

        result.push((c1 << 2) | (c2 >> 4));
        if i + 2 < bytes.len() && bytes[i + 2] != b'=' {
            result.push(((c2 & 0x0F) << 4) | (c3 >> 2));
        }
        if i + 3 < bytes.len() && bytes[i + 3] != b'=' {
            result.push(((c3 & 0x03) << 6) | c4);
        }
        i += 4;
    }
    Ok(result)
}

fn find_index(alphabet: &[u8], c: u8) -> Result<u8> {
    alphabet
        .iter()
        .position(|&x| x == c)
        .map(|i| i as u8)
        .ok_or_else(|| Error::PiiError("Invalid base64 character".into()))
}

fn hex_decode(hex: &str) -> Result<Vec<u8>> {
    let hex = hex.trim();
    if !hex.len().is_multiple_of(2) {
        return Err(Error::PiiError("Hex string must have even length".into()));
    }
    let mut result = Vec::with_capacity(hex.len() / 2);
    let bytes = hex.as_bytes();
    for i in (0..bytes.len()).step_by(2) {
        let high = from_hex_byte(bytes[i])?;
        let low = from_hex_byte(bytes[i + 1])?;
        result.push((high << 4) | low);
    }
    Ok(result)
}

fn from_hex_byte(b: u8) -> Result<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(Error::PiiError("Invalid hex character".into())),
    }
}

fn estimate_monthly_cost_cents(ram_mb: u64, _tokens_per_sec: f32) -> u64 {
    let ram_gb = ram_mb as f32 / 1024.0;
    let cpu_cost_per_gb_hour = 0.05;
    let hours_per_month = 730.0;
    let monthly_usd = ram_gb * cpu_cost_per_gb_hour * hours_per_month;
    let usd_to_zar = 18.5;
    (monthly_usd * usd_to_zar * 100.0) as u64
}

// Blanket implementations for Box<dyn Trait> to allow trait objects as concrete types
impl MemoryPlanner for Box<dyn MemoryPlanner + Send + Sync> {
    fn plan(&self, model: &ModelConfig, max_tokens: u32) -> Result<MemoryPlan> {
        (**self).plan(model, max_tokens)
    }
}

impl QuantizationCalculator for Box<dyn QuantizationCalculator + Send + Sync> {
    fn calculate_fit(
        &self,
        model: &ModelConfig,
        quantization: &str,
        available_ram_mb: u64,
    ) -> Result<QuantizationFit> {
        (**self).calculate_fit(model, quantization, available_ram_mb)
    }
}

impl PiiBlinder for Box<dyn PiiBlinder + Send + Sync> {
    fn encrypt(&self, plaintext: &str) -> Result<String> {
        (**self).encrypt(plaintext)
    }
    fn decrypt(&self, ciphertext: &str) -> Result<String> {
        (**self).decrypt(ciphertext)
    }
}

impl CheckpointStore for Box<dyn CheckpointStore + Send + Sync> {
    fn save(&self, checkpoint: Checkpoint) -> Result<()> {
        (**self).save(checkpoint)
    }
    fn load(&self, run_id: &str) -> Result<Option<Checkpoint>> {
        (**self).load(run_id)
    }
}

impl ModelRegistry for Box<dyn ModelRegistry + Send + Sync> {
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

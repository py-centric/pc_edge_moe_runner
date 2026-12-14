//! Data Transfer Objects and Schemas - Manual JSON (no serde)

/// Maximum RAM limit in MB (16 GB)
pub const MAX_RAM_MB: u64 = 16384;

/// Monthly budget ceiling in ZAR cents (R7,810 = 781000 cents)
pub const MONTHLY_BUDGET_CENTS: u64 = 781000;

/// Inference request matching OpenAI chat/completions format
#[derive(Debug, Clone)]
pub struct InferenceRequest {
    pub model: String,
    pub prompt: String,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_tokens: Option<u32>,
    pub stream: Option<bool>,
}

impl InferenceRequest {
    pub fn validate(&self) -> crate::Result<()> {
        if self.model.is_empty() {
            return Err(crate::Error::InvalidRequest("model is required".into()));
        }
        if self.prompt.len() > 16384 {
            return Err(crate::Error::InvalidRequest(
                "prompt too long (max 16384 chars)".into(),
            ));
        }
        if let Some(temp) = self.temperature {
            if !(0.0..=2.0).contains(&temp) {
                return Err(crate::Error::InvalidRequest(
                    "temperature must be 0.0-2.0".into(),
                ));
            }
        }
        if let Some(top_p) = self.top_p {
            if !(0.0..=1.0).contains(&top_p) {
                return Err(crate::Error::InvalidRequest("top_p must be 0.0-1.0".into()));
            }
        }
        if let Some(max_tokens) = self.max_tokens {
            if !(1..=8192).contains(&max_tokens) {
                return Err(crate::Error::InvalidRequest(
                    "max_tokens must be 1-8192".into(),
                ));
            }
        }
        Ok(())
    }

    pub fn from_json(json: &str) -> crate::Result<Self> {
        parse_inference_request(json)
    }

    pub fn to_json(&self) -> String {
        format_inference_request(self)
    }
}

/// Inference response matching OpenAI format
#[derive(Debug, Clone)]
pub struct InferenceResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
}

impl InferenceResponse {
    pub fn to_json(&self) -> String {
        format_inference_response(self)
    }
}

#[derive(Debug, Clone)]
pub struct Choice {
    pub index: u32,
    pub delta: Option<String>,
    pub text: Option<String>,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

/// Model metadata for /v1/models endpoint
#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
    pub permission: Vec<ModelPermission>,
    pub root: String,
    pub parent: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ModelPermission {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub allow_create_engine: bool,
    pub allow_sampling: bool,
    pub allow_logprobs: bool,
    pub allow_search_indices: bool,
    pub allow_view: bool,
    pub allow_fine_tuning: bool,
    pub organization: String,
    pub group: Option<String>,
    pub is_blocking: bool,
}

/// Models list response
#[derive(Debug, Clone)]
pub struct ModelsResponse {
    pub object: String,
    pub data: Vec<ModelInfo>,
}

impl ModelsResponse {
    pub fn to_json(&self) -> String {
        format_models_response(self)
    }
}

/// Health check response
#[derive(Debug, Clone)]
pub struct HealthResponse {
    pub status: String,
    pub timestamp: u64,
    pub version: String,
    pub memory_usage_mb: u64,
    pub memory_limit_mb: u64,
}

impl HealthResponse {
    pub fn to_json(&self) -> String {
        format_health_response(self)
    }
}

impl Default for HealthResponse {
    fn default() -> Self {
        Self {
            status: "healthy".into(),
            timestamp: current_timestamp(),
            version: env!("CARGO_PKG_VERSION").into(),
            memory_usage_mb: 0,
            memory_limit_mb: MAX_RAM_MB,
        }
    }
}

/// Model configuration from GGUF metadata
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub basename: String,
    pub experts: u32,
    pub context_tokens: u32,
    pub quantization_level: String,
    pub parameter_count: u64,
    pub size_mb: u64,
    pub layers: u32,
    pub hidden_size: u32,
}

/// GGUF quantization fit calculation result
#[derive(Debug, Clone)]
pub struct QuantizationFit {
    pub model: String,
    pub quantization: String,
    pub fits_in_ram: bool,
    pub ram_required_mb: u64,
    pub nvme_spillover_mb: u64,
    pub estimated_tokens_per_sec: f32,
    pub monthly_cost_cents: u64,
}

impl QuantizationFit {
    pub fn to_json(&self) -> String {
        format_quantization_fit(self)
    }
}

/// PII blind index entry
#[derive(Debug, Clone)]
pub struct PiiBlindIndex {
    pub fingerprint: String,
    pub token: String,
    pub expires_at: u64,
    pub source: String,
}

/// Memory plan for layer streaming
#[derive(Debug, Clone)]
pub struct MemoryPlan {
    pub model: String,
    pub total_layers: u32,
    pub cpu_layers: u32,
    pub ram_layers: u32,
    pub nvme_layers: u32,
    pub ram_usage_mb: u64,
    pub nvme_usage_mb: u64,
    pub batch_size: u32,
}

impl MemoryPlan {
    pub fn to_json(&self) -> String {
        format_memory_plan(self)
    }
}

/// Checkpoint for graceful shutdown
#[derive(Debug, Clone)]
pub struct Checkpoint {
    pub run_id: String,
    pub layer_offset: u32,
    pub token_offset: u32,
    pub timestamp: u64,
}

/// Request/Response for memory planning CLI
#[derive(Debug, Clone)]
pub struct PlanRequest {
    pub model_basename: String,
    pub quantization: String,
    pub available_ram_mb: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct PlanResponse {
    pub plan: MemoryPlan,
    pub fit: QuantizationFit,
    pub warnings: Vec<String>,
}

impl PlanResponse {
    pub fn to_json(&self) -> String {
        format_plan_response(self)
    }
}

// JSON formatting functions

fn current_timestamp() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn escape_json(s: &str) -> String {
    s.chars()
        .flat_map(|c| match c {
            '"' => r#"\""#.chars().collect::<Vec<_>>(),
            '\\' => r#"\\"#.chars().collect::<Vec<_>>(),
            '\n' => r#"\n"#.chars().collect::<Vec<_>>(),
            '\r' => r#"\r"#.chars().collect::<Vec<_>>(),
            '\t' => r#"\t"#.chars().collect::<Vec<_>>(),
            c if c.is_control() => format!("\\u{:04x}", c as u32).chars().collect::<Vec<_>>(),
            c => vec![c],
        })
        .collect()
}

fn format_inference_request(req: &InferenceRequest) -> String {
    let mut parts = Vec::new();
    parts.push(format!(r#""model":"{}""#, escape_json(&req.model)));
    parts.push(format!(r#""prompt":"{}""#, escape_json(&req.prompt)));
    if let Some(t) = req.temperature {
        parts.push(format!(r#""temperature":{}"#, t));
    }
    if let Some(p) = req.top_p {
        parts.push(format!(r#""top_p":{}"#, p));
    }
    if let Some(m) = req.max_tokens {
        parts.push(format!(r#""max_tokens":{}"#, m));
    }
    if let Some(s) = req.stream {
        parts.push(format!(r#""stream":{}"#, s));
    }
    format!("{{{}}}", parts.join(","))
}

fn parse_inference_request(json: &str) -> crate::Result<InferenceRequest> {
    let json = json.trim();
    if !json.starts_with('{') || !json.ends_with('}') {
        return Err(crate::Error::InvalidRequest("Invalid JSON".into()));
    }

    let mut model = String::new();
    let mut prompt = String::new();
    let mut temperature = None;
    let mut top_p = None;
    let mut max_tokens = None;
    let mut stream = None;

    let content = &json[1..json.len() - 1];
    for pair in content.split(',') {
        let pair = pair.trim();
        if let Some((key, value)) = pair.split_once(':') {
            let key = key.trim().trim_matches('"');
            let value = value.trim();

            match key {
                "model" => model = value.trim_matches('"').to_string(),
                "prompt" => prompt = value.trim_matches('"').to_string(),
                "temperature" => temperature = value.parse().ok(),
                "top_p" => top_p = value.parse().ok(),
                "max_tokens" => max_tokens = value.parse().ok(),
                "stream" => stream = value.parse().ok(),
                _ => {}
            }
        }
    }

    Ok(InferenceRequest {
        model,
        prompt,
        temperature,
        top_p,
        max_tokens,
        stream,
    })
}

fn format_choice(c: &Choice) -> String {
    let mut parts = Vec::new();
    parts.push(format!(r#""index":{}"#, c.index));
    if let Some(ref d) = c.delta {
        parts.push(format!(r#""delta":"{}""#, escape_json(d)));
    }
    if let Some(ref t) = c.text {
        parts.push(format!(r#""text":"{}""#, escape_json(t)));
    }
    if let Some(ref f) = c.finish_reason {
        parts.push(format!(r#""finish_reason":"{}""#, escape_json(f)));
    }
    format!("{{{}}}", parts.join(","))
}

fn format_usage(u: &Usage) -> String {
    format!(
        r#"{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}"#,
        u.prompt_tokens, u.completion_tokens, u.total_tokens
    )
}

fn format_inference_response(resp: &InferenceResponse) -> String {
    let choices_json: Vec<String> = resp.choices.iter().map(format_choice).collect();
    let usage_json = format_usage(&resp.usage);
    format!(
        r#"{{"id":"{}","object":"{}","created":{},"model":"{}","choices":[{}],"usage":{}}}"#,
        escape_json(&resp.id),
        escape_json(&resp.object),
        resp.created,
        escape_json(&resp.model),
        choices_json.join(","),
        usage_json
    )
}

fn format_model_permission(p: &ModelPermission) -> String {
    format!(
        r#"{{"id":"{}","object":"{}","created":{},"allow_create_engine":{},"allow_sampling":{},"allow_logprobs":{},"allow_search_indices":{},"allow_view":{},"allow_fine_tuning":{},"organization":"{}","group":{},"is_blocking":{}}}"#,
        escape_json(&p.id),
        escape_json(&p.object),
        p.created,
        p.allow_create_engine,
        p.allow_sampling,
        p.allow_logprobs,
        p.allow_search_indices,
        p.allow_view,
        p.allow_fine_tuning,
        escape_json(&p.organization),
        p.group
            .as_ref()
            .map(|g| format!(r#""{}""#, escape_json(g)))
            .unwrap_or("null".into()),
        p.is_blocking
    )
}

fn format_model_info(m: &ModelInfo) -> String {
    let permissions_json: Vec<String> = m.permission.iter().map(format_model_permission).collect();
    let parent_json = m
        .parent
        .as_ref()
        .map(|p| format!(r#""{}""#, escape_json(p)))
        .unwrap_or("null".into());
    format!(
        r#"{{"id":"{}","object":"{}","created":{},"owned_by":"{}","permission":[{}],"root":"{}","parent":{}}}"#,
        escape_json(&m.id),
        escape_json(&m.object),
        m.created,
        escape_json(&m.owned_by),
        permissions_json.join(","),
        escape_json(&m.root),
        parent_json
    )
}

fn format_models_response(resp: &ModelsResponse) -> String {
    let data_json: Vec<String> = resp.data.iter().map(format_model_info).collect();
    format!(
        r#"{{"object":"{}","data":[{}]}}"#,
        escape_json(&resp.object),
        data_json.join(",")
    )
}

fn format_health_response(h: &HealthResponse) -> String {
    format!(
        r#"{{"status":"{}","timestamp":{},"version":"{}","memory_usage_mb":{},"memory_limit_mb":{}}}"#,
        escape_json(&h.status),
        h.timestamp,
        escape_json(&h.version),
        h.memory_usage_mb,
        h.memory_limit_mb
    )
}

fn format_memory_plan(p: &MemoryPlan) -> String {
    format!(
        r#"{{"model":"{}","total_layers":{},"cpu_layers":{},"ram_layers":{},"nvme_layers":{},"ram_usage_mb":{},"nvme_usage_mb":{},"batch_size":{}}}"#,
        escape_json(&p.model),
        p.total_layers,
        p.cpu_layers,
        p.ram_layers,
        p.nvme_layers,
        p.ram_usage_mb,
        p.nvme_usage_mb,
        p.batch_size
    )
}

fn format_quantization_fit(f: &QuantizationFit) -> String {
    format!(
        r#"{{"model":"{}","quantization":"{}","fits_in_ram":{},"ram_required_mb":{},"nvme_spillover_mb":{},"estimated_tokens_per_sec":{},"monthly_cost_cents":{}}}"#,
        escape_json(&f.model),
        escape_json(&f.quantization),
        f.fits_in_ram,
        f.ram_required_mb,
        f.nvme_spillover_mb,
        f.estimated_tokens_per_sec,
        f.monthly_cost_cents
    )
}

fn format_plan_response(r: &PlanResponse) -> String {
    let warnings_json: Vec<String> = r
        .warnings
        .iter()
        .map(|w| format!(r#""{}""#, escape_json(w)))
        .collect();
    format!(
        r#"{{"plan":{},"fit":{},"warnings":[{}]}}"#,
        r.plan.to_json(),
        r.fit.to_json(),
        warnings_json.join(",")
    )
}

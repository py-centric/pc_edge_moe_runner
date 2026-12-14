//! Integration tests for pc_edge_moe_runner

use pc_edge_moe_runner::adapters::{
    handle_connection, FernetPiiBlinder, MemoryModelRegistry, SqliteCheckpointStore,
};
use pc_edge_moe_runner::core::*;
use pc_edge_moe_runner::dto::*;
use pc_edge_moe_runner::error::*;
use std::io::{BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

fn create_test_engine() -> MoeEngine<
    DefaultMemoryPlanner,
    DefaultQuantizationCalculator,
    DefaultPiiBlinder,
    MemoryCheckpointStore,
> {
    let pii_blinder = DefaultPiiBlinder::new([0u8; 32]);
    let checkpoint_store = MemoryCheckpointStore::new();
    let engine = MoeEngine::new(
        DefaultMemoryPlanner,
        DefaultQuantizationCalculator,
        pii_blinder,
        checkpoint_store,
    );

    engine
        .register_model(ModelConfig {
            basename: "test-model".into(),
            experts: 8,
            context_tokens: 4096,
            quantization_level: "Q4_K_M".into(),
            parameter_count: 7_000_000_000,
            size_mb: 4000,
            layers: 32,
            hidden_size: 4096,
        })
        .unwrap();

    engine
}

#[test]
fn test_memory_planner_basic() {
    let planner = DefaultMemoryPlanner;
    let model = ModelConfig {
        basename: "test".into(),
        experts: 8,
        context_tokens: 4096,
        quantization_level: "Q4_K_M".into(),
        parameter_count: 7_000_000_000,
        size_mb: 4000,
        layers: 32,
        hidden_size: 4096,
    };

    let plan = planner.plan(&model, 512).unwrap();

    assert_eq!(plan.model, "test");
    assert_eq!(plan.total_layers, 32);
    assert!(plan.cpu_layers > 0);
    assert!(plan.ram_layers > 0);
    assert!(plan.ram_usage_mb <= MAX_RAM_MB);
    assert!(plan.batch_size > 0);
}

#[test]
fn test_memory_planner_large_model() {
    let planner = DefaultMemoryPlanner;
    let model = ModelConfig {
        basename: "large".into(),
        experts: 8,
        context_tokens: 32768,
        quantization_level: "Q4_K_M".into(),
        parameter_count: 140_000_000_000,
        size_mb: 78000,
        layers: 56,
        hidden_size: 6144,
    };

    let plan = planner.plan(&model, 512).unwrap();

    assert!(plan.nvme_layers > 0);
    assert!(plan.ram_usage_mb <= MAX_RAM_MB);
    assert_eq!(plan.batch_size, 1);
}

#[test]
fn test_quantization_calculator_q4km() {
    let calc = DefaultQuantizationCalculator;
    let model = ModelConfig {
        basename: "test".into(),
        experts: 8,
        context_tokens: 4096,
        quantization_level: "Q4_K_M".into(),
        parameter_count: 7_000_000_000,
        size_mb: 4000,
        layers: 32,
        hidden_size: 4096,
    };

    let fit = calc.calculate_fit(&model, "Q4_K_M", MAX_RAM_MB).unwrap();

    assert_eq!(fit.model, "test");
    assert_eq!(fit.quantization, "Q4_K_M");
    assert!(fit.fits_in_ram);
    assert!(fit.ram_required_mb > 0);
    assert!(fit.estimated_tokens_per_sec > 0.0);
    assert!(fit.monthly_cost_cents > 0);
}

#[test]
fn test_quantization_calculator_various_levels() {
    let calc = DefaultQuantizationCalculator;
    let model = ModelConfig {
        basename: "test".into(),
        experts: 8,
        context_tokens: 4096,
        quantization_level: "Q4_K_M".into(),
        parameter_count: 7_000_000_000,
        size_mb: 4000,
        layers: 32,
        hidden_size: 4096,
    };

    for quant in [
        "Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "F16", "F32",
    ] {
        let fit = calc.calculate_fit(&model, quant, MAX_RAM_MB).unwrap();
        assert_eq!(fit.quantization, quant);
        assert!(fit.ram_required_mb > 0);
    }
}

#[test]
fn test_quantization_calculator_unknown_fails() {
    let calc = DefaultQuantizationCalculator;
    let model = ModelConfig {
        basename: "test".into(),
        experts: 8,
        context_tokens: 4096,
        quantization_level: "Q4_K_M".into(),
        parameter_count: 7_000_000_000,
        size_mb: 4000,
        layers: 32,
        hidden_size: 4096,
    };

    let result = calc.calculate_fit(&model, "UNKNOWN", MAX_RAM_MB);
    assert!(result.is_err());
    match result.unwrap_err() {
        Error::QuantizationError(msg) => assert!(msg.contains("UNKNOWN")),
        _ => panic!("Expected QuantizationError"),
    }
}

#[test]
fn test_pii_blinder_encrypt_decrypt() {
    let blinder = DefaultPiiBlinder::new([42u8; 32]);
    let plaintext = "sensitive@example.com";

    let encrypted = blinder.encrypt(plaintext).unwrap();
    assert!(encrypted.len() > 10);

    let decrypted = blinder.decrypt(&encrypted).unwrap();
    assert_eq!(decrypted, plaintext);
}

#[test]
fn test_pii_blinder_fernet_format() {
    let blinder = FernetPiiBlinder::new([99u8; 32]);
    let plaintext = "sk-abcdef1234567890";

    let encrypted = blinder.encrypt(plaintext).unwrap();
    assert!(encrypted.len() > 20);

    let decrypted = blinder.decrypt(&encrypted).unwrap();
    assert_eq!(decrypted, plaintext);
}

#[test]
fn test_pii_blinder_tamper_detection() {
    let blinder = FernetPiiBlinder::new([123u8; 32]);
    let plaintext = "secret";

    let encrypted = blinder.encrypt(plaintext).unwrap();
    let bytes = base64_decode(&encrypted).unwrap();
    let mut modified = bytes.clone();
    if modified.len() > 15 {
        modified[15] ^= 0xFF;
    }
    let tampered = base64_encode(&modified);

    let result = blinder.decrypt(&tampered);
    assert!(result.is_err());
    match result.unwrap_err() {
        Error::PiiError(msg) => assert!(msg.contains("HMAC")),
        _ => panic!("Expected PiiError for HMAC failure"),
    }
}

#[test]
fn test_engine_inference_basic() {
    let engine = create_test_engine();

    let request = InferenceRequest {
        model: "test-model".into(),
        prompt: "Hello world".into(),
        temperature: Some(0.7),
        top_p: Some(0.9),
        max_tokens: Some(100),
        stream: Some(false),
    };

    let response = engine.infer(request).unwrap();

    assert!(response.id.starts_with("cmpl-"));
    assert_eq!(response.object, "text_completion");
    assert_eq!(response.model, "test-model");
    assert_eq!(response.choices.len(), 1);
    assert!(response.choices[0].text.is_some());
    assert!(response.usage.total_tokens > 0);
}

#[test]
fn test_engine_inference_validation() {
    let engine = create_test_engine();

    let request = InferenceRequest {
        model: "".into(),
        prompt: "test".into(),
        temperature: Some(0.7),
        top_p: Some(0.9),
        max_tokens: Some(100),
        stream: Some(false),
    };

    let result = engine.infer(request);
    assert!(result.is_err());
    match result.unwrap_err() {
        Error::InvalidRequest(msg) => assert!(msg.contains("model is required")),
        _ => panic!("Expected InvalidRequest"),
    }
}

#[test]
fn test_engine_inference_temperature_bounds() {
    let engine = create_test_engine();

    let request = InferenceRequest {
        model: "test-model".into(),
        prompt: "test".into(),
        temperature: Some(3.0),
        top_p: Some(0.9),
        max_tokens: Some(100),
        stream: Some(false),
    };

    let result = engine.infer(request);
    assert!(result.is_err());
    match result.unwrap_err() {
        Error::InvalidRequest(msg) => assert!(msg.contains("temperature")),
        _ => panic!("Expected InvalidRequest"),
    }
}

#[test]
fn test_engine_model_not_found() {
    let engine = create_test_engine();

    let request = InferenceRequest {
        model: "nonexistent".into(),
        prompt: "test".into(),
        temperature: Some(0.7),
        top_p: Some(0.9),
        max_tokens: Some(100),
        stream: Some(false),
    };

    let result = engine.infer(request);
    assert!(result.is_err());
    match result.unwrap_err() {
        Error::ModelNotFound(name) => assert_eq!(name, "nonexistent"),
        _ => panic!("Expected ModelNotFound"),
    }
}

#[test]
fn test_engine_nvme_spillover_for_huge_model() {
    let pii_blinder = DefaultPiiBlinder::new([0u8; 32]);
    let checkpoint_store = MemoryCheckpointStore::new();
    let engine = MoeEngine::new(
        DefaultMemoryPlanner,
        DefaultQuantizationCalculator,
        pii_blinder,
        checkpoint_store,
    );

    // Model with single layer larger than MAX_RAM_MB to force NVMe spillover
    engine
        .register_model(ModelConfig {
            basename: "huge".into(),
            experts: 8,
            context_tokens: 32768,
            quantization_level: "Q4_K_M".into(),
            parameter_count: 1_000_000_000_000,
            size_mb: 500_000,
            layers: 1,
            hidden_size: 8192,
        })
        .unwrap();

    let request = InferenceRequest {
        model: "huge".into(),
        prompt: "test".into(),
        temperature: Some(0.7),
        top_p: Some(0.9),
        max_tokens: Some(100),
        stream: Some(false),
    };

    let result = engine.infer(request);
    assert!(result.is_ok());

    // Verify memory plan uses NVMe spillover
    let plan_request = PlanRequest {
        model_basename: "huge".into(),
        quantization: "Q4_K_M".into(),
        available_ram_mb: Some(MAX_RAM_MB),
    };
    let plan_response = engine.plan_memory(plan_request).unwrap();
    assert!(plan_response.plan.nvme_layers > 0);
    assert_eq!(plan_response.plan.batch_size, 1);
}
#[test]
fn test_engine_plan_memory() {
    let engine = create_test_engine();

    let request = PlanRequest {
        model_basename: "test-model".into(),
        quantization: "Q4_K_M".into(),
        available_ram_mb: Some(MAX_RAM_MB),
    };

    let response = engine.plan_memory(request).unwrap();

    assert!(response.plan.ram_usage_mb <= MAX_RAM_MB);
    assert_eq!(response.fit.model, "test-model");
    assert_eq!(response.fit.quantization, "Q4_K_M");
}

#[test]
fn test_checkpoint_store_save_load() {
    let store = MemoryCheckpointStore::new();
    let checkpoint = Checkpoint {
        run_id: "test-run-123".into(),
        layer_offset: 5,
        token_offset: 100,
        timestamp: current_timestamp(),
    };

    store.save(checkpoint.clone()).unwrap();
    let loaded = store.load("test-run-123").unwrap();

    assert!(loaded.is_some());
    let loaded = loaded.unwrap();
    assert_eq!(loaded.run_id, "test-run-123");
    assert_eq!(loaded.layer_offset, 5);
    assert_eq!(loaded.token_offset, 100);
}

#[test]
fn test_checkpoint_store_missing() {
    let store = MemoryCheckpointStore::new();
    let loaded = store.load("nonexistent").unwrap();
    assert!(loaded.is_none());
}

#[test]
fn test_sqlite_checkpoint_store() {
    let temp_dir = std::env::temp_dir();
    let db_path = temp_dir.join("test_moe_checkpoints.db");
    let _ = std::fs::remove_file(&db_path);

    let store = SqliteCheckpointStore::new(db_path.to_str().unwrap()).unwrap();
    let checkpoint = Checkpoint {
        run_id: "sqlite-test-456".into(),
        layer_offset: 10,
        token_offset: 250,
        timestamp: current_timestamp(),
    };

    store.save(checkpoint.clone()).unwrap();
    let loaded = store.load("sqlite-test-456").unwrap();

    assert!(loaded.is_some());
    let loaded = loaded.unwrap();
    assert_eq!(loaded.run_id, "sqlite-test-456");
    assert_eq!(loaded.layer_offset, 10);
    assert_eq!(loaded.token_offset, 250);

    let _ = std::fs::remove_file(&db_path);
}

#[test]
fn test_model_registry() {
    let registry = MemoryModelRegistry::new();
    let model = ModelConfig {
        basename: "registry-test".into(),
        experts: 4,
        context_tokens: 2048,
        quantization_level: "Q4_K_M".into(),
        parameter_count: 3_000_000_000,
        size_mb: 2000,
        layers: 24,
        hidden_size: 3072,
    };

    registry.register(model.clone()).unwrap();
    let retrieved = registry.get("registry-test").unwrap();
    assert_eq!(retrieved.basename, "registry-test");
    assert_eq!(retrieved.experts, 4);

    let list = registry.list();
    assert_eq!(list.len(), 1);
}

#[test]
fn test_http_server_health_endpoint() {
    let engine = Arc::new(create_test_engine());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let server_thread = thread::spawn(move || {
        for stream in listener.incoming().flatten().take(1) {
            let engine = engine.clone();
            handle_connection(stream, engine).ok();
        }
    });

    thread::sleep(Duration::from_millis(100));

    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .write_all(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .unwrap();
    stream.flush().unwrap();

    let mut reader = BufReader::new(&stream);
    let mut response = String::new();
    reader.read_to_string(&mut response).unwrap();

    assert!(response.contains("200 OK"));
    assert!(response.contains("healthy"));
    assert!(response.contains("memory_usage_mb"));

    drop(stream);
    server_thread.join().ok();
}

#[test]
fn test_http_server_models_endpoint() {
    let engine = Arc::new(create_test_engine());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let server_thread = thread::spawn(move || {
        for stream in listener.incoming().flatten().take(1) {
            let engine = engine.clone();
            handle_connection(stream, engine).ok();
        }
    });

    thread::sleep(Duration::from_millis(100));

    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .unwrap();
    stream.flush().unwrap();

    let mut reader = BufReader::new(&stream);
    let mut response = String::new();
    reader.read_to_string(&mut response).unwrap();

    assert!(response.contains("200 OK"));
    assert!(response.contains("test-model"));
    assert!(response.contains("pycentric"));

    drop(stream);
    server_thread.join().ok();
}

#[test]
fn test_http_server_inference_endpoint() {
    let engine = Arc::new(create_test_engine());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let server_thread = thread::spawn(move || {
        for stream in listener.incoming().flatten().take(1) {
            let engine = engine.clone();
            handle_connection(stream, engine).ok();
        }
    });

    thread::sleep(Duration::from_millis(100));

    let request_body = r#"{"model":"test-model","prompt":"test","max_tokens":50}"#;
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        request_body.len(),
        request_body
    );

    let mut stream = TcpStream::connect(addr).unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    stream.flush().unwrap();

    let mut reader = BufReader::new(&stream);
    let mut response = String::new();
    reader.read_to_string(&mut response).unwrap();

    assert!(response.contains("200 OK"));
    assert!(response.contains("cmpl-"));
    assert!(response.contains("text_completion"));
    assert!(response.contains("usage"));

    drop(stream);
    server_thread.join().ok();
}

#[test]
fn test_budget_ceiling_verification() {
    let calc = DefaultQuantizationCalculator;
    let model = ModelConfig {
        basename: "budget-test".into(),
        experts: 8,
        context_tokens: 4096,
        quantization_level: "Q4_K_M".into(),
        parameter_count: 7_000_000_000,
        size_mb: 4000,
        layers: 32,
        hidden_size: 4096,
    };

    let fit = calc.calculate_fit(&model, "Q4_K_M", MAX_RAM_MB).unwrap();

    assert!(
        fit.monthly_cost_cents <= MONTHLY_BUDGET_CENTS,
        "Monthly cost {} cents exceeds budget {} cents",
        fit.monthly_cost_cents,
        MONTHLY_BUDGET_CENTS
    );
}

#[test]
fn test_ram_hard_guard_16gb() {
    let planner = DefaultMemoryPlanner;
    let model = ModelConfig {
        basename: "ram-guard".into(),
        experts: 8,
        context_tokens: 32768,
        quantization_level: "Q4_K_M".into(),
        parameter_count: 200_000_000_000,
        size_mb: 100_000,
        layers: 80,
        hidden_size: 8192,
    };

    let plan = planner.plan(&model, 512).unwrap();

    assert!(
        plan.ram_usage_mb <= MAX_RAM_MB,
        "RAM usage {} MB exceeds hard limit {} MB",
        plan.ram_usage_mb,
        MAX_RAM_MB
    );
}

#[test]
fn test_pii_detection_in_prompt() {
    let engine = create_test_engine();

    let request = InferenceRequest {
        model: "test-model".into(),
        prompt: "My email is user@example.com and key is sk-abc123".into(),
        temperature: Some(0.7),
        top_p: Some(0.9),
        max_tokens: Some(100),
        stream: Some(false),
    };

    let response = engine.infer(request).unwrap();
    assert!(response.choices[0].text.is_some());
}

#[test]
fn test_dto_serialization() {
    let request = InferenceRequest {
        model: "test".into(),
        prompt: "hello".into(),
        temperature: Some(0.5),
        top_p: Some(0.9),
        max_tokens: Some(100),
        stream: Some(false),
    };

    let json = request.to_json();
    let parsed = InferenceRequest::from_json(&json).unwrap();

    assert_eq!(parsed.model, "test");
    assert_eq!(parsed.prompt, "hello");
    assert_eq!(parsed.temperature, Some(0.5));
}

#[test]
fn test_health_response_default() {
    let health = HealthResponse::default();
    assert_eq!(health.status, "healthy");
    assert_eq!(health.memory_limit_mb, MAX_RAM_MB);
    assert!(health.timestamp > 0);
}

#[test]
fn test_response_json_format() {
    let response = InferenceResponse {
        id: "cmpl-test".into(),
        object: "text_completion".into(),
        created: 1234567890,
        model: "test-model".into(),
        choices: vec![Choice {
            index: 0,
            delta: None,
            text: Some("Hello world".into()),
            finish_reason: Some("stop".into()),
        }],
        usage: Usage {
            prompt_tokens: 10,
            completion_tokens: 20,
            total_tokens: 30,
        },
    };

    let json = response.to_json();
    assert!(json.contains("cmpl-test"));
    assert!(json.contains("text_completion"));
    assert!(json.contains("Hello world"));
    assert!(json.contains("prompt_tokens"));
}

fn current_timestamp() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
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

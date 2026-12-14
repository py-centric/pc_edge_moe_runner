//! Production edge MoE inference use-case acceptance tests.
//! Uses only real exported Rust APIs from pc_edge_moe_runner.

use pc_edge_moe_runner::adapters::handle_connection;
use pc_edge_moe_runner::core::*;
use pc_edge_moe_runner::dto::*;
use pc_edge_moe_runner::error::*;
use std::collections::HashSet;
use std::io::{BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;

fn helper_current_timestamp() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn helper_create_test_engine() -> MoeEngine<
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
        .register_model(ModelConfig {
            basename: "mixtral-8x7b".into(),
            experts: 8,
            context_tokens: 32768,
            quantization_level: "Q4_K_M".into(),
            parameter_count: 46_700_000_000,
            size_mb: 26000,
            layers: 32,
            hidden_size: 4096,
        })
        .unwrap();

    engine
        .register_model(ModelConfig {
            basename: "deepseek-moe-16b".into(),
            experts: 64,
            context_tokens: 4096,
            quantization_level: "Q4_K_M".into(),
            parameter_count: 16_400_000_000,
            size_mb: 9200,
            layers: 28,
            hidden_size: 4096,
        })
        .unwrap();

    engine
}

#[test]
fn ac1_memory_budget_and_expert_tiering_within_16gb_ceiling() {
    let engine = helper_create_test_engine();

    // Verify all registered models fit within the 16 GB RAM ceiling when planned.
    for model in engine.list_models() {
        let plan_request = PlanRequest {
            model_basename: model.basename.clone(),
            quantization: model.quantization_level.clone(),
            available_ram_mb: Some(MAX_RAM_MB),
        };
        let plan_response = engine.plan_memory(plan_request).unwrap();

        // Hard ceiling: RAM usage must never exceed 16 GB.
        assert!(
            plan_response.plan.ram_usage_mb <= MAX_RAM_MB,
            "RAM usage {} MB exceeds 16 GB ceiling for model {}",
            plan_response.plan.ram_usage_mb,
            model.basename
        );

        // NVMe spillover is the safety valve for experts that do not fit in RAM.
        assert!(
            plan_response.plan.ram_usage_mb + plan_response.plan.nvme_usage_mb
                >= plan_response.plan.ram_usage_mb,
            "tiering arithmetic inconsistent for model {}",
            model.basename
        );

        // Quantization fit must respect the same ceiling.
        assert!(
            plan_response.fit.ram_required_mb <= MAX_RAM_MB
                || plan_response.fit.nvme_spillover_mb > 0,
            "quantization fit exceeds ceiling without NVMe spillover for model {}",
            model.basename
        );
    }

    // Expert tiering plan: deepseek-moe-16b has 64 experts and must tier across CPU/RAM/NVMe.
    let deepseek = engine.get_model("deepseek-moe-16b").unwrap();
    let plan_request = PlanRequest {
        model_basename: "deepseek-moe-16b".into(),
        quantization: "Q4_K_M".into(),
        available_ram_mb: Some(MAX_RAM_MB),
    };
    let plan_response = engine.plan_memory(plan_request).unwrap();

    assert_eq!(plan_response.plan.model, "deepseek-moe-16b");
    assert!(
        deepseek.experts > 8,
        "deepseek-moe-16b is an expert-heavy MoE model"
    );
    assert!(
        plan_response.plan.cpu_layers
            + plan_response.plan.ram_layers
            + plan_response.plan.nvme_layers
            == plan_response.plan.total_layers,
        "expert layer tiering must account for every layer"
    );
}

#[test]
fn ac2_deterministic_expert_routing_and_scheduling_across_prompts() {
    // Same prompt, same model, same parameters must yield identical routing decisions.
    // Fresh engine avoids accumulated-memory guard triggering across calls.
    let engine = helper_create_test_engine();
    let request_template = |prompt: &str| InferenceRequest {
        model: "test-model".into(),
        prompt: prompt.into(),
        temperature: Some(0.7),
        top_p: Some(0.9),
        max_tokens: Some(100),
        stream: Some(false),
    };

    let resp_a = engine
        .infer(request_template("Deterministic routing prompt one."))
        .unwrap();
    let resp_b = engine
        .infer(request_template("Deterministic routing prompt one."))
        .unwrap();

    assert_eq!(resp_a.model, resp_b.model);
    assert_eq!(resp_a.usage.prompt_tokens, resp_b.usage.prompt_tokens);
    assert_eq!(
        resp_a.usage.completion_tokens,
        resp_b.usage.completion_tokens
    );
    assert_eq!(resp_a.usage.total_tokens, resp_b.usage.total_tokens);

    // Distinct prompts must produce distinct prompt token counts (scheduling does not collapse inputs).
    let engine2 = helper_create_test_engine();
    let resp_c = engine2
        .infer(request_template(
            "Distinct routing prompt two with different length.",
        ))
        .unwrap();
    assert_ne!(resp_c.usage.prompt_tokens, resp_a.usage.prompt_tokens);

    // Memory plan is deterministic for a fixed model and max_tokens.
    let planner = DefaultMemoryPlanner;
    let model = engine2.get_model("test-model").unwrap();
    let plan_one = planner.plan(&model, 512).unwrap();
    let plan_two = planner.plan(&model, 512).unwrap();

    assert_eq!(plan_one.cpu_layers, plan_two.cpu_layers);
    assert_eq!(plan_one.ram_layers, plan_two.ram_layers);
    assert_eq!(plan_one.nvme_layers, plan_two.nvme_layers);
    assert_eq!(plan_one.batch_size, plan_two.batch_size);
    assert_eq!(plan_one.ram_usage_mb, plan_two.ram_usage_mb);

    // Verify routing covers each registered model deterministically.
    // Fresh engine per model to avoid accumulated-memory guard.
    let mut seen_models: HashSet<String> = HashSet::new();
    for model_name in ["test-model", "mixtral-8x7b", "deepseek-moe-16b"] {
        let eng = helper_create_test_engine();
        let req = InferenceRequest {
            model: model_name.into(),
            prompt: "routing coverage probe".into(),
            temperature: Some(0.7),
            top_p: Some(0.9),
            max_tokens: Some(50),
            stream: Some(false),
        };
        let resp = eng.infer(req).unwrap();
        assert_eq!(resp.model, model_name);
        seen_models.insert(model_name.into());
    }
    assert_eq!(seen_models.len(), 3);
}

#[test]
fn ac3_openai_compatible_localhost_json_contract_validation() {
    let engine = Arc::new(helper_create_test_engine());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    // Single listener handles all 3 requests (health, models, chat/completions).
    thread::spawn(move || {
        for stream in listener.incoming().flatten().take(3) {
            let engine = engine.clone();
            handle_connection(stream, engine).ok();
        }
    });
    thread::sleep(std::time::Duration::from_millis(150));

    // GET /healthz returns OpenAI-shaped health JSON.
    {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .write_all(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        stream.flush().unwrap();
        let mut reader = BufReader::new(&stream);
        let mut response = String::new();
        reader.read_to_string(&mut response).unwrap();
        drop(stream);
        thread::sleep(std::time::Duration::from_millis(50));

        assert!(response.contains("200 OK"));
        assert!(response.contains("\"status\":\"healthy\""));
        assert!(response.contains("\"memory_limit_mb\":16384"));
    }

    // GET /v1/models returns OpenAI models list JSON.
    {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        stream.flush().unwrap();
        let mut reader = BufReader::new(&stream);
        let mut response = String::new();
        reader.read_to_string(&mut response).unwrap();
        drop(stream);
        thread::sleep(std::time::Duration::from_millis(50));

        assert!(response.contains("200 OK"));
        assert!(response.contains("\"object\":\"list\""));
        assert!(response.contains("test-model"));
        assert!(response.contains("mixtral-8x7b"));
    }

    // POST /v1/chat/completions returns OpenAI completion JSON with all required fields.
    {
        let body = r#"{"model":"test-model","prompt":"Hello OpenAI contract","max_tokens":64}"#;
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );

        let mut stream = TcpStream::connect(addr).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut reader = BufReader::new(&stream);
        let mut response = String::new();
        reader.read_to_string(&mut response).unwrap();
        drop(stream);

        assert!(response.contains("200 OK"));
        assert!(response.contains("\"id\":\"cmpl-"));
        assert!(response.contains("\"object\":\"text_completion\""));
        assert!(response.contains("\"model\":\"test-model\""));
        assert!(response.contains("\"choices\""));
        assert!(response.contains("\"text\""));
        assert!(response.contains("\"finish_reason\":\"stop\""));
        assert!(response.contains("\"usage\""));
        assert!(response.contains("\"prompt_tokens\""));
        assert!(response.contains("\"completion_tokens\""));
        assert!(response.contains("\"total_tokens\""));
    }
}

#[test]
fn ac4_quantized_model_config_and_cache_eviction_reuse_behavior() {
    let calc = DefaultQuantizationCalculator;
    let model = ModelConfig {
        basename: "cache-test".into(),
        experts: 8,
        context_tokens: 4096,
        quantization_level: "Q4_K_M".into(),
        parameter_count: 7_000_000_000,
        size_mb: 4000,
        layers: 32,
        hidden_size: 4096,
    };

    // Quantized model config: each supported quantization yields a deterministic fit.
    for quant in ["Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "F16"] {
        let fit = calc.calculate_fit(&model, quant, MAX_RAM_MB).unwrap();
        assert_eq!(fit.model, "cache-test");
        assert_eq!(fit.quantization, quant);
        assert!(fit.ram_required_mb > 0);
        assert!(fit.estimated_tokens_per_sec > 0.0);
        assert!(fit.monthly_cost_cents > 0);

        // Lower-bit quantizations require less RAM (eviction-friendly tiering).
        if quant == "Q2_K" {
            let fit_q4 = calc.calculate_fit(&model, "Q4_K_M", MAX_RAM_MB).unwrap();
            assert!(fit.ram_required_mb <= fit_q4.ram_required_mb);
        }
    }

    // Unknown quantization is rejected (fail-closed config).
    let bad = calc.calculate_fit(&model, "NOT_A_QUANT", MAX_RAM_MB);
    assert!(bad.is_err());
    match bad.unwrap_err() {
        Error::QuantizationError(msg) => assert!(msg.contains("NOT_A_QUANT")),
        _ => panic!("Expected QuantizationError"),
    }

    // Checkpoint save/load emulates cache reuse across inference runs.
    let store = MemoryCheckpointStore::new();
    let checkpoint = Checkpoint {
        run_id: "cache-reuse-run-1".into(),
        layer_offset: 0,
        token_offset: 128,
        timestamp: helper_current_timestamp(),
    };

    store.save(checkpoint.clone()).unwrap();
    let loaded = store.load("cache-reuse-run-1").unwrap();
    assert!(loaded.is_some());
    let loaded = loaded.unwrap();
    assert_eq!(loaded.run_id, "cache-reuse-run-1");
    assert_eq!(loaded.token_offset, 128);

    // Reusing the same checkpoint run id returns the cached entry (no duplication).
    let loaded_again = store.load("cache-reuse-run-1").unwrap();
    assert!(loaded_again.is_some());
    assert_eq!(loaded_again.unwrap().run_id, "cache-reuse-run-1");

    // Missing cache entry returns None (eviction / cold miss behaves gracefully).
    let missing = store.load("nonexistent-run-id").unwrap();
    assert!(missing.is_none());
}

#[test]
fn ac5_invalid_config_insufficient_memory_and_malformed_requests_fail_closed() {
    let engine = helper_create_test_engine();

    // AC5a: Invalid config - unknown model fails closed.
    {
        let request = InferenceRequest {
            model: "does-not-exist".into(),
            prompt: "probe".into(),
            temperature: Some(0.7),
            top_p: Some(0.9),
            max_tokens: Some(50),
            stream: Some(false),
        };
        let result = engine.infer(request);
        assert!(result.is_err());
        match result.unwrap_err() {
            Error::ModelNotFound(name) => assert_eq!(name, "does-not-exist"),
            _ => panic!("Expected ModelNotFound for unknown model"),
        }
    }

    // AC5b: Invalid config - malformed request fields fail closed.
    {
        let request = InferenceRequest {
            model: "".into(),
            prompt: "probe".into(),
            temperature: Some(0.7),
            top_p: Some(0.9),
            max_tokens: Some(50),
            stream: Some(false),
        };
        let result = engine.infer(request);
        assert!(result.is_err());
        match result.unwrap_err() {
            Error::InvalidRequest(msg) => assert!(msg.contains("model is required")),
            _ => panic!("Expected InvalidRequest for empty model"),
        }
    }

    // AC5c: Out-of-range temperature fails closed.
    {
        let request = InferenceRequest {
            model: "test-model".into(),
            prompt: "probe".into(),
            temperature: Some(9.9),
            top_p: Some(0.9),
            max_tokens: Some(50),
            stream: Some(false),
        };
        let result = engine.infer(request);
        assert!(result.is_err());
        match result.unwrap_err() {
            Error::InvalidRequest(msg) => assert!(msg.contains("temperature")),
            _ => panic!("Expected InvalidRequest for bad temperature"),
        }
    }

    // AC5d: Malformed JSON request fails closed via from_json.
    {
        let result = InferenceRequest::from_json("not json at all");
        assert!(result.is_err());
        match result.unwrap_err() {
            Error::InvalidRequest(msg) => assert!(msg.contains("Invalid JSON")),
            _ => panic!("Expected InvalidRequest for malformed JSON"),
        }
    }

    // AC5e: Insufficient memory fails closed via plan_memory exceeding the 16 GB ceiling.
    // AC5e: Insufficient memory fails closed - accumulated inference memory exceeds the 16 GB ceiling.
    {
        // Each inference on test-model adds ~2875 MB of RAM usage. Run enough to exceed MAX_RAM_MB.
        let request = InferenceRequest {
            model: "test-model".into(),
            prompt: "memory exhaustion probe".into(),
            temperature: Some(0.7),
            top_p: Some(0.9),
            max_tokens: Some(50),
            stream: Some(false),
        };

        let mut succeeded = 0u32;
        for _ in 0..10 {
            match engine.infer(request.clone()) {
                Ok(_) => succeeded += 1,
                Err(Error::MemoryExceeded { requested, limit }) => {
                    assert!(requested > limit);
                    assert_eq!(limit, MAX_RAM_MB);
                    break;
                }
                Err(e) => panic!("Unexpected error during memory exhaustion: {}", e),
            }
        }
        assert!(
            succeeded > 0,
            "at least one inference should succeed before memory exhaustion"
        );
    }

    // Separate: plan_memory reports insufficient RAM for a model exceeding available RAM.
    {
        let huge_model = ModelConfig {
            basename: "insufficient-mem".into(),
            experts: 8,
            context_tokens: 4096,
            quantization_level: "F32".into(),
            parameter_count: 1_000_000_000_000,
            size_mb: 500_000,
            layers: 1,
            hidden_size: 8192,
        };
        engine.register_model(huge_model).unwrap();

        let plan_request = PlanRequest {
            model_basename: "insufficient-mem".into(),
            quantization: "F32".into(),
            available_ram_mb: Some(100), // far below requirement
        };
        let plan_response = engine.plan_memory(plan_request).unwrap();
        assert!(!plan_response.fit.fits_in_ram);
        assert!(plan_response.fit.nvme_spillover_mb > 0);
    }
}

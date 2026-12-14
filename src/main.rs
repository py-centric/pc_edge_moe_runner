//! pc_edge_moe_runner - Main binary entry point

use pc_edge_moe_runner::adapters::*;
use pc_edge_moe_runner::core::*;
use pc_edge_moe_runner::dto::*;
use pc_edge_moe_runner::error::*;
use std::net::SocketAddr;
use std::str::FromStr;
use std::sync::Arc;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();

    if args.len() < 2 {
        print_usage();
        return Ok(());
    }

    match args[1].as_str() {
        "serve" => run_server(&args[2..]),
        "plan" => run_plan(&args[2..]),
        "infer" => run_infer(&args[2..]),
        "models" => run_models(&args[2..]),
        "health" => run_health(&args[2..]),
        "benchmark" => run_benchmark(&args[2..]),
        "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        _ => {
            eprintln!("Unknown command: {}", args[1]);
            print_usage();
            Err(Error::InvalidRequest(format!(
                "Unknown command: {}",
                args[1]
            )))
        }
    }
}

fn print_usage() {
    println!(
        r#"pc_edge_moe_runner - Sovereign RAM/NVMe Edge MoE Runner

USAGE:
    pc_edge_moe_runner <COMMAND> [OPTIONS]

COMMANDS:
    serve       Start OpenAI-compatible HTTP server
    plan        Calculate memory plan for a model
    infer       Run single inference request
    models      List registered models
    health      Check server health
    benchmark   Run performance benchmark

OPTIONS:
    --help, -h  Show this help

EXAMPLES:
    pc_edge_moe_runner serve --addr 127.0.0.1:8080
    pc_edge_moe_runner plan --model mixtral-8x7b --quant Q4_K_M --ram 16384
    pc_edge_moe_runner infer --model mixtral-8x7b --prompt "Hello world" --max-tokens 100
"#
    );
}

fn run_server(args: &[String]) -> Result<()> {
    let mut addr = "127.0.0.1:8080".to_string();
    let mut db_path = "moe_checkpoints.db".to_string();
    let mut fernet_key = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--addr" => {
                i += 1;
                if i < args.len() {
                    addr = args[i].clone();
                }
            }
            "--db" => {
                i += 1;
                if i < args.len() {
                    db_path = args[i].clone();
                }
            }
            "--fernet-key" => {
                i += 1;
                if i < args.len() {
                    fernet_key = Some(args[i].clone());
                }
            }
            _ => {}
        }
        i += 1;
    }

    let socket_addr: SocketAddr = SocketAddr::from_str(&addr)
        .map_err(|_| Error::InvalidRequest(format!("Invalid address: {}", addr)))?;

    let pii_blinder: Box<dyn PiiBlinder + Send + Sync> = if let Some(key) = fernet_key {
        Box::new(FernetPiiBlinder::from_base64(&key)?)
    } else {
        Box::new(DefaultPiiBlinder::from_env()?)
    };

    let checkpoint_store: Box<dyn CheckpointStore + Send + Sync> =
        Box::new(SqliteCheckpointStore::new(&db_path)?);

    let engine = Arc::new(MoeEngine::new(
        DefaultMemoryPlanner,
        DefaultQuantizationCalculator,
        pii_blinder,
        checkpoint_store,
    ));

    register_default_models(&*engine)?;

    let server = HttpServerAdapter::new(engine, socket_addr);
    server.run()
}

fn run_plan(args: &[String]) -> Result<()> {
    let mut model = "mixtral-8x7b".to_string();
    let mut quantization = "Q4_K_M".to_string();
    let mut ram = MAX_RAM_MB;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                if i < args.len() {
                    model = args[i].clone();
                }
            }
            "--quant" => {
                i += 1;
                if i < args.len() {
                    quantization = args[i].clone();
                }
            }
            "--ram" => {
                i += 1;
                if i < args.len() {
                    ram = args[i].parse()?;
                }
            }
            _ => {}
        }
        i += 1;
    }

    let pii_blinder = DefaultPiiBlinder::from_env()?;
    let checkpoint_store = MemoryCheckpointStore::new();

    let engine = MoeEngine::new(
        DefaultMemoryPlanner,
        DefaultQuantizationCalculator,
        pii_blinder,
        checkpoint_store,
    );

    register_default_models(&engine)?;

    let request = PlanRequest {
        model_basename: model,
        quantization,
        available_ram_mb: Some(ram),
    };

    let response = engine.plan_memory(request)?;

    println!("{}", response.to_json());
    Ok(())
}

fn run_infer(args: &[String]) -> Result<()> {
    let mut model = "mixtral-8x7b".to_string();
    let mut prompt = "Hello, how are you?".to_string();
    let mut max_tokens = 512;
    let mut temperature = 0.7;
    let mut top_p = 0.9;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                if i < args.len() {
                    model = args[i].clone();
                }
            }
            "--prompt" => {
                i += 1;
                if i < args.len() {
                    prompt = args[i].clone();
                }
            }
            "--max-tokens" => {
                i += 1;
                if i < args.len() {
                    max_tokens = args[i].parse()?;
                }
            }
            "--temperature" => {
                i += 1;
                if i < args.len() {
                    temperature = args[i].parse()?;
                }
            }
            "--top-p" => {
                i += 1;
                if i < args.len() {
                    top_p = args[i].parse()?;
                }
            }
            _ => {}
        }
        i += 1;
    }

    let pii_blinder = DefaultPiiBlinder::from_env()?;
    let checkpoint_store = MemoryCheckpointStore::new();

    let engine = MoeEngine::new(
        DefaultMemoryPlanner,
        DefaultQuantizationCalculator,
        pii_blinder,
        checkpoint_store,
    );

    register_default_models(&engine)?;

    let request = InferenceRequest {
        model,
        prompt,
        temperature: Some(temperature),
        top_p: Some(top_p),
        max_tokens: Some(max_tokens),
        stream: Some(false),
    };

    let response = engine.infer(request)?;
    println!("{}", response.to_json());
    Ok(())
}

fn run_models(_args: &[String]) -> Result<()> {
    let pii_blinder = DefaultPiiBlinder::from_env()?;
    let checkpoint_store = MemoryCheckpointStore::new();

    let engine = MoeEngine::new(
        DefaultMemoryPlanner,
        DefaultQuantizationCalculator,
        pii_blinder,
        checkpoint_store,
    );

    register_default_models(&engine)?;

    let models = engine.list_models();
    let resp = ModelsResponse {
        object: "list".into(),
        data: models
            .into_iter()
            .map(|m| ModelInfo {
                id: m.basename.clone(),
                object: "model".into(),
                created: current_timestamp(),
                owned_by: "pycentric".into(),
                permission: vec![ModelPermission {
                    id: format!("perm-{}", next_random()),
                    object: "model_permission".into(),
                    created: current_timestamp(),
                    allow_create_engine: true,
                    allow_sampling: true,
                    allow_logprobs: true,
                    allow_search_indices: false,
                    allow_view: true,
                    allow_fine_tuning: false,
                    organization: "pycentric".into(),
                    group: None,
                    is_blocking: false,
                }],
                root: m.basename.clone(),
                parent: None,
            })
            .collect(),
    };

    println!("{}", resp.to_json());
    Ok(())
}

fn run_health(_args: &[String]) -> Result<()> {
    let pii_blinder = DefaultPiiBlinder::from_env()?;
    let checkpoint_store = MemoryCheckpointStore::new();

    let engine = MoeEngine::new(
        DefaultMemoryPlanner,
        DefaultQuantizationCalculator,
        pii_blinder,
        checkpoint_store,
    );

    let resp = HealthResponse {
        status: "healthy".into(),
        timestamp: current_timestamp(),
        version: env!("CARGO_PKG_VERSION").into(),
        memory_usage_mb: engine.get_memory_usage(),
        memory_limit_mb: MAX_RAM_MB,
    };

    println!("{}", resp.to_json());
    Ok(())
}

fn run_benchmark(args: &[String]) -> Result<()> {
    let mut model = "mixtral-8x7b".to_string();
    let mut quantization = "Q4_K_M".to_string();
    let mut iterations = 10;
    let mut ram = MAX_RAM_MB;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                if i < args.len() {
                    model = args[i].clone();
                }
            }
            "--quant" => {
                i += 1;
                if i < args.len() {
                    quantization = args[i].clone();
                }
            }
            "--iterations" => {
                i += 1;
                if i < args.len() {
                    iterations = args[i].parse()?;
                }
            }
            "--ram" => {
                i += 1;
                if i < args.len() {
                    ram = args[i].parse()?;
                }
            }
            _ => {}
        }
        i += 1;
    }

    let pii_blinder = DefaultPiiBlinder::from_env()?;
    let checkpoint_store = MemoryCheckpointStore::new();

    let engine = MoeEngine::new(
        DefaultMemoryPlanner,
        DefaultQuantizationCalculator,
        pii_blinder,
        checkpoint_store,
    );

    register_default_models(&engine)?;

    let model_config = engine.get_model(&model)?;
    let fit = engine
        .quantization_calculator()
        .calculate_fit(&model_config, &quantization, ram)?;

    println!("Benchmark: {} @ {}", model, quantization);
    println!("  Fits in RAM: {}", fit.fits_in_ram);
    println!("  RAM required: {} MB", fit.ram_required_mb);
    println!("  NVMe spillover: {} MB", fit.nvme_spillover_mb);
    println!("  Est. tokens/sec: {:.1}", fit.estimated_tokens_per_sec);
    println!("  Monthly cost: {} ZAR cents", fit.monthly_cost_cents);
    println!("  Budget limit: {} ZAR cents", MONTHLY_BUDGET_CENTS);
    println!(
        "  Within budget: {}",
        fit.monthly_cost_cents <= MONTHLY_BUDGET_CENTS
    );

    let mut total_tokens = 0u64;
    let mut total_time = 0u128;

    for i in 0..iterations {
        let request = InferenceRequest {
            model: model.clone(),
            prompt: format!("Benchmark iteration {}", i),
            temperature: Some(0.7),
            top_p: Some(0.9),
            max_tokens: Some(128),
            stream: Some(false),
        };

        let start = std::time::Instant::now();
        let response = engine.infer(request)?;
        let elapsed = start.elapsed().as_millis();

        total_tokens += response.usage.completion_tokens as u64;
        total_time += elapsed;

        if i < 3 || i >= iterations - 3 {
            println!(
                "  Iter {}: {} tokens in {} ms ({:.1} tok/s)",
                i,
                response.usage.completion_tokens,
                elapsed,
                response.usage.completion_tokens as f64 / (elapsed as f64 / 1000.0)
            );
        } else if i == 3 {
            println!("  ...");
        }
    }

    let avg_tok_s = total_tokens as f64 / (total_time as f64 / 1000.0);
    println!(
        "\n  Average: {:.1} tokens/sec over {} iterations",
        avg_tok_s, iterations
    );
    println!("  Total tokens: {}", total_tokens);
    println!("  Total time: {} ms", total_time);

    Ok(())
}

fn register_default_models<M, Q, P, S>(engine: &MoeEngine<M, Q, P, S>) -> Result<()>
where
    M: MemoryPlanner,
    Q: QuantizationCalculator,
    P: PiiBlinder,
    S: CheckpointStore,
{
    let models = vec![
        ModelConfig {
            basename: "mixtral-8x7b".into(),
            experts: 8,
            context_tokens: 32768,
            quantization_level: "Q4_K_M".into(),
            parameter_count: 46_700_000_000,
            size_mb: 26000,
            layers: 32,
            hidden_size: 4096,
        },
        ModelConfig {
            basename: "mixtral-8x22b".into(),
            experts: 8,
            context_tokens: 65536,
            quantization_level: "Q4_K_M".into(),
            parameter_count: 141_000_000_000,
            size_mb: 78000,
            layers: 56,
            hidden_size: 6144,
        },
        ModelConfig {
            basename: "deepseek-moe-16b".into(),
            experts: 64,
            context_tokens: 4096,
            quantization_level: "Q4_K_M".into(),
            parameter_count: 16_400_000_000,
            size_mb: 9200,
            layers: 28,
            hidden_size: 4096,
        },
        ModelConfig {
            basename: "qwen-moe-14b".into(),
            experts: 60,
            context_tokens: 32768,
            quantization_level: "Q4_K_M".into(),
            parameter_count: 14_200_000_000,
            size_mb: 8000,
            layers: 32,
            hidden_size: 4096,
        },
    ];

    for model in models {
        engine.register_model(model)?;
    }

    Ok(())
}

fn current_timestamp() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

static mut RNG_STATE: u64 = 0;

fn next_random() -> u64 {
    unsafe {
        if RNG_STATE == 0 {
            RNG_STATE = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64;
        }
        RNG_STATE ^= RNG_STATE << 13;
        RNG_STATE ^= RNG_STATE >> 7;
        RNG_STATE ^= RNG_STATE << 17;
        RNG_STATE
    }
}

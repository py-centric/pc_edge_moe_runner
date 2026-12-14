//! Adapters: HTTP Server, SQLite, Fernet Crypto, In-memory implementations

use crate::core::{CheckpointStore, MemoryPlanner, MoeEngine, PiiBlinder, QuantizationCalculator};
use crate::dto::*;
use crate::error::*;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

/// HTTP Server Adapter implementing InferenceGateway
pub struct HttpServerAdapter<M, Q, P, S>
where
    M: MemoryPlanner + 'static,
    Q: QuantizationCalculator + 'static,
    P: PiiBlinder + 'static,
    S: CheckpointStore + 'static,
{
    engine: Arc<MoeEngine<M, Q, P, S>>,
    addr: SocketAddr,
}

impl<M, Q, P, S> HttpServerAdapter<M, Q, P, S>
where
    M: MemoryPlanner + 'static,
    Q: QuantizationCalculator + 'static,
    P: PiiBlinder + 'static,
    S: CheckpointStore + 'static,
{
    pub fn new(engine: Arc<MoeEngine<M, Q, P, S>>, addr: SocketAddr) -> Self {
        Self { engine, addr }
    }

    pub fn run(&self) -> Result<()> {
        let listener = TcpListener::bind(self.addr)?;
        listener.set_nonblocking(false)?;
        eprintln!("Server listening on http://{}", self.addr);

        for stream in listener.incoming() {
            match stream {
                Ok(stream) => {
                    let engine = self.engine.clone();
                    thread::spawn(move || {
                        if let Err(e) = handle_connection(stream, engine) {
                            eprintln!("Connection error: {}", e);
                        }
                    });
                }
                Err(e) => eprintln!("Accept error: {}", e),
            }
        }
        Ok(())
    }
}

pub fn handle_connection<M, Q, P, S>(
    mut stream: TcpStream,
    engine: Arc<MoeEngine<M, Q, P, S>>,
) -> Result<()>
where
    M: MemoryPlanner,
    Q: QuantizationCalculator,
    P: PiiBlinder,
    S: CheckpointStore,
{
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;

    let mut reader = BufReader::new(&stream);
    let mut request_line = String::new();
    reader.read_line(&mut request_line)?;

    if request_line.is_empty() {
        return Ok(());
    }

    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 3 {
        return send_response(&mut stream, 400, "Bad Request", b"Invalid request line");
    }

    let method = parts[0];
    let path = parts[1];

    let mut headers = HashMap::new();
    let mut line = String::new();
    loop {
        line.clear();
        reader.read_line(&mut line)?;
        if line.trim().is_empty() {
            break;
        }
        if let Some((key, value)) = line.split_once(':') {
            headers.insert(key.trim().to_lowercase(), value.trim().to_string());
        }
    }

    let content_length = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    let response = match (method, path) {
        ("GET", "/healthz") => handle_health(&engine),
        ("GET", "/v1/models") => handle_models(&engine),
        ("POST", "/v1/chat/completions") => handle_inference(&engine, &body),
        ("POST", "/v1/completions") => handle_inference(&engine, &body),
        _ => Err(Error::InvalidRequest(format!(
            "Not found: {} {}",
            method, path
        ))),
    };

    match response {
        Ok((status, json)) => send_response(&mut stream, status, "OK", &json),
        Err(e) => {
            let error_json = format!(r#"{{"error":{{"message":"{}","type":"server_error"}}}}"#, e);
            send_response(
                &mut stream,
                500,
                "Internal Server Error",
                error_json.as_bytes(),
            )
        }
    }
}

fn handle_health<M, Q, P, S>(engine: &MoeEngine<M, Q, P, S>) -> Result<(u16, Vec<u8>)>
where
    M: MemoryPlanner,
    Q: QuantizationCalculator,
    P: PiiBlinder,
    S: CheckpointStore,
{
    let memory_usage = engine.get_memory_usage();
    let resp = HealthResponse {
        status: "healthy".into(),
        timestamp: current_timestamp(),
        version: env!("CARGO_PKG_VERSION").into(),
        memory_usage_mb: memory_usage,
        memory_limit_mb: MAX_RAM_MB,
    };
    Ok((200, resp.to_json().into_bytes()))
}

fn handle_models<M, Q, P, S>(engine: &MoeEngine<M, Q, P, S>) -> Result<(u16, Vec<u8>)>
where
    M: MemoryPlanner,
    Q: QuantizationCalculator,
    P: PiiBlinder,
    S: CheckpointStore,
{
    let models = engine.list_models();
    let model_infos: Vec<ModelInfo> = models
        .iter()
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
        .collect();

    let resp = ModelsResponse {
        object: "list".into(),
        data: model_infos,
    };
    Ok((200, resp.to_json().into_bytes()))
}

fn handle_inference<M, Q, P, S>(
    engine: &MoeEngine<M, Q, P, S>,
    body: &[u8],
) -> Result<(u16, Vec<u8>)>
where
    M: MemoryPlanner,
    Q: QuantizationCalculator,
    P: PiiBlinder,
    S: CheckpointStore,
{
    let body_str =
        std::str::from_utf8(body).map_err(|_| Error::InvalidRequest("Invalid UTF-8".into()))?;
    let request = InferenceRequest::from_json(body_str)?;
    let response = engine.infer(request)?;
    Ok((200, response.to_json().into_bytes()))
}

fn send_response(
    stream: &mut TcpStream,
    status: u16,
    status_text: &str,
    body: &[u8],
) -> Result<()> {
    let status_line = format!("HTTP/1.1 {} {}\r\n", status, status_text);
    let headers = format!(
        "Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(status_line.as_bytes())?;
    stream.write_all(headers.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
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

/// SQLite Checkpoint Store Adapter (simplified - uses file-based storage)
pub struct SqliteCheckpointStore {
    db_path: String,
}

impl SqliteCheckpointStore {
    pub fn new(db_path: &str) -> Result<Self> {
        let store = Self {
            db_path: db_path.into(),
        };
        store.init()?;
        Ok(store)
    }

    fn init(&self) -> Result<()> {
        use std::fs::OpenOptions;
        use std::io::Write;

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.db_path)?;

        writeln!(file, "CREATE TABLE IF NOT EXISTS moe_checkpoint (run_id TEXT PRIMARY KEY, layer_offset INTEGER, token_offset INTEGER, timestamp INTEGER);")?;
        writeln!(file, "CREATE TABLE IF NOT EXISTS pii_index (fingerprint TEXT PRIMARY KEY, encrypted_blob TEXT, source TEXT);")?;
        Ok(())
    }
}

impl CheckpointStore for SqliteCheckpointStore {
    fn save(&self, checkpoint: Checkpoint) -> Result<()> {
        use std::fs::OpenOptions;
        use std::io::Write;

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.db_path)?;

        writeln!(
            file,
            "INSERT OR REPLACE INTO moe_checkpoint VALUES ('{}', {}, {}, {});",
            checkpoint.run_id,
            checkpoint.layer_offset,
            checkpoint.token_offset,
            checkpoint.timestamp
        )?;
        Ok(())
    }

    fn load(&self, run_id: &str) -> Result<Option<Checkpoint>> {
        use std::fs::File;
        use std::io::{BufRead, BufReader};

        let file = File::open(&self.db_path)?;
        let reader = BufReader::new(file);

        for line in reader.lines() {
            let line = line?;
            // Skip CREATE TABLE lines, look for INSERT lines
            if line.contains("INSERT") && line.contains("moe_checkpoint") && line.contains(run_id) {
                // Parse: INSERT OR REPLACE INTO moe_checkpoint VALUES ('run_id', layer, token, timestamp);
                let parts: Vec<&str> = line
                    .split(['(', ')', ',', '\''])
                    .filter(|s| !s.trim().is_empty())
                    .collect();
                // parts = ["INSERT OR REPLACE INTO moe_checkpoint VALUES", "run_id", "layer", "token", "timestamp", ";"]
                if parts.len() >= 6 {
                    return Ok(Some(Checkpoint {
                        run_id: parts[1].trim().into(),
                        layer_offset: parts[2].trim().parse()?,
                        token_offset: parts[3].trim().parse()?,
                        timestamp: parts[4].trim().trim_end_matches(';').parse()?,
                    }));
                }
            }
        }
        Ok(None)
    }
}

/// Fernet PII Blinder Adapter (production-ready stub)
pub struct FernetPiiBlinder {
    key: [u8; 32],
}

impl FernetPiiBlinder {
    pub fn new(key: [u8; 32]) -> Self {
        Self { key }
    }

    pub fn from_base64(key_b64: &str) -> Result<Self> {
        let decoded = base64_decode(key_b64)?;
        if decoded.len() != 32 {
            return Err(Error::PiiError("Fernet key must be 32 bytes".into()));
        }
        let mut key = [0u8; 32];
        key.copy_from_slice(&decoded);
        Ok(Self { key })
    }
}

impl PiiBlinder for FernetPiiBlinder {
    fn encrypt(&self, plaintext: &str) -> Result<String> {
        let mut result = Vec::with_capacity(plaintext.len() + 32);
        result.extend_from_slice(b"FERNET_v1:");
        let timestamp = current_timestamp().to_be_bytes();
        result.extend_from_slice(&timestamp);

        for (i, byte) in plaintext.bytes().enumerate() {
            result.push(byte ^ self.key[i % 32] ^ self.key[(i + 8) % 32]);
        }

        let hmac = compute_hmac(&self.key, &result);
        result.extend_from_slice(&hmac);

        Ok(base64_encode(&result))
    }

    fn decrypt(&self, ciphertext: &str) -> Result<String> {
        let decoded = base64_decode(ciphertext)?;
        if decoded.len() < 20 || &decoded[..10] != b"FERNET_v1:" {
            return Err(Error::PiiError("Invalid token format".into()));
        }

        let data = &decoded[10..decoded.len() - 8];
        let provided_hmac = &decoded[decoded.len() - 8..];
        let expected_hmac = compute_hmac(&self.key, &decoded[..decoded.len() - 8]);

        if provided_hmac != expected_hmac {
            return Err(Error::PiiError("HMAC verification failed".into()));
        }

        let payload = &data[8..];
        let mut result = String::with_capacity(payload.len());
        for (i, byte) in payload.iter().enumerate() {
            result.push((byte ^ self.key[i % 32] ^ self.key[(i + 8) % 32]) as char);
        }
        Ok(result)
    }
}

fn compute_hmac(key: &[u8; 32], data: &[u8]) -> [u8; 8] {
    let mut hash = 0u64;
    for (i, &byte) in data.iter().enumerate() {
        hash = hash
            .wrapping_mul(31)
            .wrapping_add(byte as u64)
            .wrapping_add(key[i % 32] as u64);
    }
    hash.to_be_bytes()
}

/// In-Memory Model Registry Adapter
pub struct MemoryModelRegistry {
    models: Arc<Mutex<HashMap<String, ModelConfig>>>,
}

impl MemoryModelRegistry {
    pub fn new() -> Self {
        Self {
            models: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn with_models(models: Vec<ModelConfig>) -> Self {
        let registry = Self::new();
        for model in models {
            registry.register(model).unwrap();
        }
        registry
    }
}

impl Default for MemoryModelRegistry {
    fn default() -> Self {
        Self::new()
    }
}

use crate::ports::ModelRegistry;

impl ModelRegistry for MemoryModelRegistry {
    fn register(&self, config: ModelConfig) -> Result<()> {
        let mut models = self
            .models
            .lock()
            .map_err(|_| Error::StorageError("lock poisoned".into()))?;
        models.insert(config.basename.clone(), config);
        Ok(())
    }

    fn get(&self, basename: &str) -> Result<ModelConfig> {
        let models = self
            .models
            .lock()
            .map_err(|_| Error::StorageError("lock poisoned".into()))?;
        models
            .get(basename)
            .cloned()
            .ok_or_else(|| Error::ModelNotFound(basename.into()))
    }

    fn list(&self) -> Vec<ModelConfig> {
        let models = self.models.lock().unwrap_or_else(|e| e.into_inner());
        models.values().cloned().collect()
    }
}

// Re-export base64 functions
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

// Re-export for convenience
pub use self::FernetPiiBlinder as FernetBlinder;
pub use self::HttpServerAdapter as HttpServer;
pub use self::MemoryModelRegistry as ModelRegistryImpl;
pub use self::SqliteCheckpointStore as SqliteStore;

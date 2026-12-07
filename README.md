# pc_edge_moe_runner

Sovereign RAM/NVMe Edge MoE Runner with OpenAI-compatible localhost endpoint.

## Overview

PyCentric Edge MoE Runner delivers quantized Mixture-of-Experts inference on CPU, RAM, and NVMe SSD behind an OpenAI-compatible localhost endpoint. Target deployment: sovereign offline desktop or CPU VPS. Zero Docker, zero K8s, zero CDN. OSI-permissive license posture only.

## Features

- **Zero external dependencies** - Pure Rust stdlib implementation
- **OpenAI-compatible API** - `/v1/chat/completions`, `/v1/models`, `/healthz`
- **RAM/NVMe layer streaming** - Automatic tiering: CPU primary, RAM overflow, NVMe spillover
- **Hard memory guard** - 16 GB RAM ceiling enforced at runtime
- **Budget ceiling verifier** - R7,810/mo (781,000 ZAR cents) monthly cost validation
- **GGUF quantization fit calculator** - Q2_K through F32 support
- **PII blinding** - SHA-256 fingerprint + Fernet encryption for POPIA compliance
- **Graceful shutdown** - SQLite checkpoint persistence on SIGTERM
- **Production binary** - Single stripped release binary (~2MB)

## Architecture

Hexagonal Architecture (Ports & Adapters):

```
┌─────────────────────────────────────────────────────────────┐
│                    Driver Ports                             │
│  ┌──────────────────┐  ┌──────────────────┐                │
│  │ OpenAI Gateway   │  │ Local CLI        │                │
│  │ (HTTP/1.1)       │  │ (plan/infer)     │                │
│  └────────┬─────────┘  └────────┬─────────┘                │
└───────────┼─────────────────────┼──────────────────────────┘
            ▼                     ▼
┌─────────────────────────────────────────────────────────────┐
│                      Core Domain                            │
│  ┌─────────────┐ ┌──────────────┐ ┌────────────────────┐   │
│  │ MoE Engine  │ │Memory Planner│ │ Quantization Calc  │   │
│  └─────────────┘ └──────────────┘ └────────────────────┘   │
└───────────┬─────────────────────┬──────────────────────────┘
            ▼                     ▼
┌─────────────────────────────────────────────────────────────┐
│                    Driven Ports                             │
│  ┌──────────────┐ ┌────────────┐ ┌──────────┐ ┌──────────┐ │
│  │ SQLite       │ │ Fernet     │ │ Memory   │ │ Model    │ │
│  │ Checkpoints  │ │ PII Blind  │ │ Planner  │ │ Registry │ │
│  └──────────────┘ └────────────┘ └──────────┘ └──────────┘ │
└─────────────────────────────────────────────────────────────┘
```

## Installation

```bash
cargo build --release
# Binary at target/release/pc_edge_moe_runner
```

## Usage

### Start HTTP Server

```bash
pc_edge_moe_runner serve --addr 127.0.0.1:8080
```

Endpoints:
- `GET /healthz` - Health check with memory usage
- `GET /v1/models` - List available models
- `POST /v1/chat/completions` - OpenAI-compatible inference
- `POST /v1/completions` - Legacy completions endpoint

### Memory Planning

```bash
pc_edge_moe_runner plan --model mixtral-8x7b --quant Q4_K_M --ram 16384
```

Output includes memory plan, quantization fit, and budget warnings.

### Single Inference

```bash
pc_edge_moe_runner infer --model mixtral-8x7b --prompt "Explain MoE" --max-tokens 200
```

### Benchmark

```bash
pc_edge_moe_runner benchmark --model mixtral-8x7b --quant Q4_K_M --iterations 20
```

### Environment Variables

```bash
export PC_FERNET_KEY="0123456789abcdef0123456789abcdef"  # 32-byte hex key for PII encryption
```

## API Examples

### Chat Completions

```bash
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mixtral-8x7b",
    "prompt": "What is Mixture of Experts?",
    "temperature": 0.7,
    "top_p": 0.9,
    "max_tokens": 512
  }'
```

Response:
```json
{
  "id": "cmpl-abc123",
  "object": "text_completion",
  "created": 1700000000,
  "model": "mixtral-8x7b",
  "choices": [
    {
      "index": 0,
      "text": "Generated response...",
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 12,
    "completion_tokens": 156,
    "total_tokens": 168
  }
}
```

### Models List

```bash
curl http://127.0.0.1:8080/v1/models
```

### Health Check

```bash
curl http://127.0.0.1:8080/healthz
```

## Default Models

| Model | Experts | Params | Size (MB) | Layers | Quantization |
|-------|---------|--------|-----------|--------|--------------|
| mixtral-8x7b | 8 | 46.7B | 26,000 | 32 | Q4_K_M |
| mixtral-8x22b | 8 | 141B | 78,000 | 56 | Q4_K_M |
| deepseek-moe-16b | 64 | 16.4B | 9,200 | 28 | Q4_K_M |
| qwen-moe-14b | 60 | 14.2B | 8,000 | 32 | Q4_K_M |

## Quantization Levels

| Level | Multiplier | Est. tok/s | Use Case |
|-------|------------|------------|----------|
| Q2_K | 0.25x | 45 | Maximum compression |
| Q3_K_M | 0.30x | 38 | High compression |
| Q4_K_M | 0.40x | 30 | **Recommended balance** |
| Q5_K_M | 0.50x | 22 | Higher quality |
| Q6_K | 0.60x | 18 | Near-lossless |
| Q8_0 | 0.75x | 12 | High precision |
| F16 | 1.00x | 8 | Half precision |
| F32 | 2.00x | 4 | Full precision |

## Resource Limits

- **RAM Hard Limit**: 16,384 MB (16 GB)
- **Monthly Budget**: 781,000 ZAR cents (R7,810)
- **Max Prompt Length**: 16,384 characters
- **Max Tokens**: 8,192
- **Context Window**: Model-dependent (up to 65,536)

## POPIA Compliance

- PII never stored in clear text
- SHA-256 blind index + Fernet encryption
- Minimal retention: checkpoints expire after 24h
- Meets SAI-001 requirements for South African deployment

## Deployment

### Afrihost cPanel Tier-0

```bash
# On target host
tar -xzf pc_edge_moe_runner.tar.gz
./pc_edge_moe_runner serve --addr 127.0.0.1:8080
```

Configure Apache/nginx reverse proxy to `localhost:8080`.

### Systemd Service

```ini
[Unit]
Description=pc_edge_moe_runner
After=network.target

[Service]
Type=simple
ExecStart=/opt/pc_edge_moe_runner/pc_edge_moe_runner serve --addr 127.0.0.1:8080
Restart=on-failure
Environment=PC_FERNET_KEY=your_32_byte_hex_key

[Install]
WantedBy=multi-user.target
```

## Development

### Run Tests

```bash
cargo test
```

### Lint

```bash
cargo clippy --all-targets -- -D warnings
```

### Format

```bash
cargo fmt
```

### Audit (No em/en dashes)

```bash
python3 -c "import pathlib; bad=[str(p) for p in pathlib.Path('.').rglob('*') if p.is_file() and p.suffix in ('.rs','.md','.toml','.yml') and ('\u2014' in p.read_text(errors='ignore') or '\u2013' in p.read_text(errors='ignore'))]; assert not bad, bad; print('OK: 0 em/en-dashes')"
```

## License

MIT License - Copyright (c) 2026 PyCentric (Pty) Ltd
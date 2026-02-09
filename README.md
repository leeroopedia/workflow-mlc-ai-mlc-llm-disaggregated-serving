# MLC-LLM Disaggregated Serving

> Cross-engine orchestration for disaggregated prefill-decode LLM serving across multiple GPUs using the MLC-LLM microserving protocol.

## Overview

### What is this?

Disaggregated serving separates the two main phases of LLM inference -- **prefill** (processing the input prompt) and **decode** (generating tokens one by one) -- onto different engine instances running on different GPUs. A programmable router coordinates the handoff between these engines, transferring KV cache data so the decode engine can continue generation without re-processing the prompt.

### Why use this?

In standard LLM serving, a single engine handles both prefill and decode. Under high concurrency, long prompts create a bottleneck: the compute-heavy prefill phase blocks the memory-bound decode phase. Disaggregated serving solves this by letting each engine specialize:

- **Prefill engines** focus on compute-intensive prompt processing
- **Decode engines** focus on memory-bound autoregressive generation

This separation improves overall throughput and reduces latency for concurrent users.

### When to use this?

Use disaggregated serving when:

- You have **multiple GPUs** available and want to maximize utilization
- Your workload has **high concurrency** with many simultaneous users
- **Long prompts** are a bottleneck (prefill latency dominates)
- You need **production-grade throughput** beyond what a single engine provides

**Example use cases:**
- High-traffic LLM API services handling hundreds of concurrent requests
- RAG pipelines with large context windows (long prefill phases)
- Multi-tenant serving platforms where GPU utilization must be maximized

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPUs with CUDA support (minimum 2 GPUs for disaggregated mode)
- NVSHMEM for GPU-to-GPU KV cache transfer (included with MLC-LLM)
- A compiled MLC-LLM model (see [MLC-LLM docs](https://llm.mlc.ai/docs))

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-mlc-ai-mlc-llm-disaggregated-serving.git
cd workflow-mlc-ai-mlc-llm-disaggregated-serving
pip install -r requirements.txt
```

For the full MLC-LLM runtime (required for actual model serving):

```bash
pip install mlc-llm-nightly-cu122 mlc-ai-nightly-cu122 -f https://mlc.ai/wheels
```

### Basic Usage

```bash
# Launch disaggregated serving with 2 engines (1 prefill + 1 decode)
python scripts/launch_serving.py \
    --model HF://mlc-ai/Llama-3.1-8B-Instruct-q4f16_1-MLC \
    --endpoint-hosts 127.0.0.1,127.0.0.1 \
    --endpoint-ports 8080 8081 \
    --endpoint-num-gpus 1 1

# In another terminal, test with a client request
python scripts/test_client.py --prompt "What is disaggregated serving?"
```

---

## Project Structure

```
workflow-mlc-ai-mlc-llm-disaggregated-serving/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default deployment configuration
├── src/
│   ├── __init__.py
│   ├── protocol/                  # Pydantic models for microserving API
│   │   ├── __init__.py
│   │   ├── microserving.py        # PrepRecv, RemoteSend, StartGenerate models
│   │   └── debug.py               # DisaggConfig, DebugConfig models
│   ├── router/                    # Request routing and orchestration
│   │   ├── __init__.py
│   │   ├── base_router.py         # Base Router with disagg + round-robin modes
│   │   └── custom_router.py       # Example custom router subclass
│   ├── server/                    # FastAPI server and endpoint definitions
│   │   ├── __init__.py
│   │   ├── router_server.py       # Router frontend server (client-facing)
│   │   └── microserving_endpoints.py  # Engine-side microserving API endpoints
│   └── engine/                    # Engine configuration
│       ├── __init__.py
│       └── config.py              # EngineConfig dataclass
├── scripts/
│   ├── launch_serving.py          # Main entry point for deployment
│   ├── launch_custom_router.py    # Entry point with custom router example
│   └── test_client.py             # Test client for sending requests
└── tests/
    ├── __init__.py
    ├── test_protocol.py           # Protocol model tests
    ├── test_router.py             # Router logic tests
    └── test_engine_config.py      # Engine config tests
```

**Why this structure?** This is an inference/serving workflow, so the code is organized around the serving architecture:
- `protocol/` defines the wire format for cross-engine communication
- `router/` contains the orchestration logic that coordinates engines
- `server/` handles HTTP endpoints for both the client-facing router and engine-side microserving API
- `engine/` manages engine instance configuration

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | Path to compiled model or HuggingFace ID | (required) |
| `--model-lib` | Path to compiled model library (.so) | `null` (JIT) |
| `--router-mode` | `"disagg"` or `"round-robin"` | `"disagg"` |
| `--router-host` | Router frontend host | `"127.0.0.1"` |
| `--router-port` | Router frontend port | `8000` |
| `--endpoint-hosts` | Comma-separated engine hosts | `"127.0.0.1,127.0.0.1"` |
| `--endpoint-ports` | Space-separated engine ports | `8080 8081` |
| `--endpoint-num-gpus` | GPUs per engine endpoint | `1 1` |
| `--enable-prefix-cache` | Enable radix prefix caching | `false` |
| `--pd-balance-factor` | Prefill-decode balance (0.0 = full disagg) | `0.0` |

You can also use the YAML config file at `config/default.yaml` as a reference for parameter values.

---

## Detailed Usage

### How Disaggregated Serving Works

The router implements a three-phase handoff protocol for each request:

```
Client Request
      │
      ▼
┌─────────────┐
│   Router     │  (client-facing, port 8000)
└──────┬──────┘
       │
       ├──── Phase 1: prep_recv ──────► Decode Engine (port 8081)
       │     "Allocate KV cache slots"   Returns: kv_metadata, prefix_match
       │
       ├──── Phase 2: remote_send ────► Prefill Engine (port 8080)
       │     "Compute KV + transfer"     Uses: kv_metadata from Phase 1
       │
       └──── Phase 3: start_generate ─► Decode Engine (port 8081)
             "Begin token generation"    Streams: completion response
                    │
                    ▼
            Client Response (streaming)
```

### Step-by-Step Deployment Guide

**Step 1: Prepare Multi-Engine Infrastructure**

Each engine needs its own GPU(s). The prefill engine (engine 0) handles prompt processing, and decode engine(s) handle generation.

```bash
# 2 engines, 1 GPU each (minimum setup)
--endpoint-num-gpus 1 1

# 2 engines with tensor parallelism (2 GPUs each, 4 total)
--endpoint-num-gpus 2 2

# 3 engines: 2-GPU prefill + two 1-GPU decode instances
--endpoint-hosts 127.0.0.1,127.0.0.1,127.0.0.1
--endpoint-ports 8080 8081 8082
--endpoint-num-gpus 2 1 1
```

**Step 2: Launch the Deployment**

```bash
python scripts/launch_serving.py \
    --model HF://mlc-ai/Llama-3.1-8B-Instruct-q4f16_1-MLC \
    --router-host 0.0.0.0 \
    --router-port 8000 \
    --endpoint-hosts 127.0.0.1,127.0.0.1 \
    --endpoint-ports 8080 8081 \
    --endpoint-num-gpus 1 1
```

**Step 3: Send Requests**

The router exposes a standard OpenAI-compatible `/v1/completions` endpoint:

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "prompt": "Explain disaggregated serving in one paragraph.",
        "max_tokens": 256,
        "temperature": 0.7,
        "stream": true
    }'
```

Or use the test client:

```bash
python scripts/test_client.py \
    --url http://127.0.0.1:8000 \
    --prompt "What is KV cache in transformers?" \
    --max-tokens 256
```

### Custom Router

Subclass `Router` and override `translate_request` to implement custom orchestration:

```python
from src.router.base_router import Router
from src.protocol.microserving import (
    CompletionRequest, CompletionResponse,
    PrepRecvRequest, RemoteSendRequest, StartGenerateRequest,
)

class MyRouter(Router):
    async def translate_request(self, request, request_id):
        # Custom routing logic here
        # Phase 1: prep_recv on decode engine
        # Phase 2: remote_send on prefill engine
        # Phase 3: start_generate on decode engine
        ...
```

See `src/router/custom_router.py` and `scripts/launch_custom_router.py` for a working example.

### Preemption Handling

When the decode engine is under memory pressure, it signals preemption via `finish_reason="preempt"`. The router automatically retries the full three-phase pipeline:

```
translate_request → preempt signal → retry translate_request → success
```

Monitor preemption frequency as a signal to add more decode capacity.

---

## Development

### Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

### Code Style

The codebase follows PEP 8 conventions with type hints on all function signatures.

---

## References

- [MLC-LLM Repository](https://github.com/mlc-ai/mlc-llm) - Source implementation
- [MLC-LLM Documentation](https://llm.mlc.ai/docs) - Official docs
- [Microserving Tutorial](https://llm.mlc.ai/docs/microserving/tutorial.html) - Detailed tutorial on disaggregated serving
- Key source files in MLC-LLM:
  - `python/mlc_llm/router/router.py` - Base router implementation
  - `python/mlc_llm/interface/router.py` - Router server setup
  - `python/mlc_llm/serve/entrypoints/microserving_entrypoints.py` - Microserving endpoints
  - `python/mlc_llm/protocol/microserving_protocol.py` - Protocol models

---

## License

This project is provided as a reference implementation for the MLC-LLM disaggregated serving workflow. See the [MLC-LLM repository](https://github.com/mlc-ai/mlc-llm) for the original license terms.

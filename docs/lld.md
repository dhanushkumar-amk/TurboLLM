# TurboLLM Low-Level Design (LLD) & SOLID Architecture

TurboLLM is structured around clean **SOLID** object-oriented and functional boundaries so each subsystem can be read, tested, and extended independently.

```mermaid
flowchart LR
  CLI["cli.py (turbollm serve)"] --> Server["server.py (FastAPI + Auth + CORS)"]
  Server -->|"SchedulerProtocol"| Sched["scheduler.py (ContinuousBatchScheduler)"]
  Server -->|"speculative_generate"| Spec["speculative.py (Draft + Target)"]
  Server -->|"structured.py"| Struct["JSON & Tool Call Parser"]
  Sched -->|"KVCacheAllocator"| Cache["cache.py (PagedKVCache + Prefix APC)"]
  Sched -->|"CausalLMProtocol"| Model["model.py (CausalLMModel + ARCH_REGISTRY)"]
  Model --> Layers["layers/ (RMSNorm, RoPE, PagedAttention, SwiGLU)"]
  Model -->|"QuantizationStrategy"| Quant["quantize.py (INT8 / INT4)"]
  Layers --> CUDA["csrc/kernels.cu (CUDA C++ + PyTorch fallback)"]
```

## How SOLID Principles Are Applied

| Principle | Where in TurboLLM | Benefit |
|---|---|---|
| **S — Single Responsibility** | `model.py` (graph), `cache.py` (KV pages), `sampling.py` (token selection), `scheduler.py` (batching), `structured.py` (JSON/tools), `server.py` (HTTP/SSE) | No monolithic engine file; every module has one clear job and unit test file. |
| **O — Open / Closed** | `ARCH_REGISTRY` in `model.py`, `ACTIVATION_REGISTRY` in `layers/mlp.py`, `QUANTIZER_REGISTRY` in `quantize.py` | Add new model families, activations, or bit-widths by registering a strategy without editing core loops. |
| **L — Liskov Substitution** | `CausalLMProtocol`, `KVCacheAllocator`, `QuantizedLinear` (drop-in `nn.Linear`), `QwenModel = CausalLMModel` | Swap `FP16`, `INT8`, `INT4`, mock tiny models, or any of 7 HF families interchangeably. |
| **I — Interface Segregation** | `turbo_llm/protocols.py` (`CausalLMProtocol`, `TokenizerProtocol`, `KVCacheAllocator`, `SchedulerProtocol`) | Server and scheduler depend only on the exact methods they call. |
| **D — Dependency Inversion** | `Engine(model, tokenizer)` & `ContinuousBatchScheduler(model, paged_cache=...)` | FastAPI server and scheduler depend on injected protocols, enabling 0.01s CPU mock tests alongside live CUDA inference. |

## Extending TurboLLM

1. **Add a new model family**: Register an `ArchSpec` builder in `ARCH_REGISTRY` in `turbo_llm/model.py`.
2. **Add a new quantization format (e.g., FP8)**: Implement `QuantizationStrategy` in `turbo_llm/quantize.py` and register it in `QUANTIZER_REGISTRY`.
3. **Add a custom kernel backend**: Add the CUDA C++ kernel in `turbo_llm/csrc/kernels.cu`, expose it in `ops.cpp`, and dispatch from `layers/` with automatic PyTorch fallback.

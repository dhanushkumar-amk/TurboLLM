# TurboLLM

**LLM inference, down to the tensor.**

TurboLLM is a ground-up PyTorch LLM inference engine and interactive web study built around [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (pinned revision `7ae557604adf67be50417f59c2c2f167def9a775`). Follow every operation from tokenization and RMSNorm through RoPE, grouped-query attention, SwiGLU, KV-cache allocation, continuous decode batching, and OpenAI-compatible SSE serving.

![TurboLLM landing page hero](public/images/landing-hero.png)

---

## Highlights

- **Readable PyTorch Runtime (`turbo_llm/`)**: Clean implementations of `RMSNorm` (FP32 intermediate accumulation), `RoPE`, causal `GQA` (14 query heads / 2 KV heads, eager + PyTorch SDPA), `SwiGLU`, and tied LM head logits.
- **Explicit KV-Cache Memory**: Contiguous decode cache and educational paged block allocator (`(layers, K_or_V, blocks, KV_heads, block_size, head_dim)`) with exact FP16 VRAM accounting (`12,288 bytes/token`, `0.375 GiB` at 32K tokens, batch 1).
- **Serving & Continuous Batching**: FastAPI server (`turbo_llm.server:app`) exposing `/health`, `/metrics`, `/v1/chat/completions` (including SSE streaming), and `/batch`, plus a prototype continuous decode scheduler admitting requests at token boundaries.
- **Interactive Web Showcase (`src/`)**: Next.js 16 + Astryx (`turbollm` theme) + Motion + GSAP + Recharts landing page with live execution trace, forward-pass node pipeline, KV-cache & scheduler simulator, and local RTX 3050 benchmark charts.

---

## Model & Architecture Baseline

| Parameter | Value | Module |
|---|---|---|
| Reference model | `Qwen/Qwen2.5-0.5B-Instruct` | `turbo_llm/model.py` |
| Pinned revision | `7ae557604adf67be50417f59c2c2f167def9a775` | `scripts/reference_run.py` |
| Decoder layers | `24` | `turbo_llm/layers/decoder.py` |
| Hidden width / SwiGLU | `896` -> `4,864` -> `896` | `turbo_llm/layers/mlp.py` |
| Attention heads | `14` query / `2` KV (`64` head dim) | `turbo_llm/layers/attention.py` |
| Vocabulary logits | `151,936` (tied embedding) | `turbo_llm/shapes.py` |
| KV cache (FP16) | `12,288 B/token` (`24 × 2 × 2 × 64 × 2`) | `turbo_llm/cache.py` |

```text
Messages -> Qwen tokenizer/chat template -> token IDs (B, S)
  -> embedding (B, S, 896)
  -> 24 decoder layers:
       RMSNorm -> Q/K/V projections -> RoPE on Q and K
       -> causal GQA (14 Q heads, 2 KV heads) -> residual
       -> RMSNorm -> SwiGLU (896 -> 4,864 -> 896) -> residual
  -> final RMSNorm -> tied LM head (151,936 logits) -> sampler -> repeat
```

---

## Repository Layout

```text
turbo_llm/
├── model.py              # Full Qwen2.5-0.5B forward pass & weight loading
├── shapes.py             # Pinned model dimensions & head math
├── cache.py              # Contiguous decode KV cache & paged block allocator
├── generation.py         # Prefill & autoregressive decode loops
├── sampling.py           # Greedy, temperature, top-k, top-p, repetition penalty
├── scheduler.py          # Prototype continuous decode batching scheduler
├── server.py             # FastAPI server (/health, /metrics, /v1/chat/completions, /batch)
└── layers/               # rms_norm.py, rope.py, attention.py, mlp.py, decoder.py

scripts/                  # Verification, profiling, smoke tests, and serving benchmarks
tests/                    # Unit & API tests (test_core.py, test_scheduler.py, test_server.py)
benchmarks/               # Workload matrix and recorded JSON/CSV/chart artifacts
src/                      # Next.js 16 + Astryx landing page & interactive engine visualizers
```

---

## Quickstart

### 1. Python Inference Engine & API Server

Keep ML dependencies in `.venv` separate from the Next.js frontend:

```powershell
python -m pip install -r requirements-ml.txt
python scripts/reference_run.py
uvicorn turbo_llm.server:app --host 127.0.0.1 --port 8000
```

Exercise the live server (`/health`, completion, and SSE streaming):

```powershell
python scripts/smoke_server.py
```

### 2. Verify Layer & Cache Correctness

Every layer is verified against the pinned Hugging Face checkpoint before benchmarking:

```powershell
python scripts/verify_rms_norm.py
python scripts/verify_rope.py
python scripts/verify_attention.py
python scripts/verify_swiglu.py
python scripts/verify_model.py
python scripts/verify_cache.py
python -m unittest discover -s tests -v
```

### 3. Next.js Landing Page

The web interface uses Next.js 16, TypeScript, Tailwind CSS v4, `@astryxdesign/core` (custom `turbollm` theme), Motion, GSAP, Recharts, and Lucide icons:

```bash
npm install
npm run dev
```

Open `http://localhost:3000` in your browser. Verify lint, production build, and Astryx checks:

```bash
npm run lint
npm run build
npx astryx doctor --built .
```

---

## Local Serving Measurements (`benchmarks/results/latest.json`)

Recorded on the development baseline (`AMD Ryzen 7 5800X`, `32 GB RAM`, `NVIDIA GeForce RTX 3050 8 GB`, PyTorch `2.15.0+cu132`, CUDA FP16):

| Workload | Concurrency | TTFT p50 | TPOT est. p50 | E2E p50 | Output tok/s | Greedy match |
|---|---:|---:|---:|---:|---:|---:|
| `short-68-in-128-out` | `C1` | `38.9 ms` | `35.5 ms` | `4,544.3 ms` | `27.9` | `100%` |
| `short-68-in-128-out` | `C2` | `4,589.0 ms` | `36.1 ms` | `9,171.2 ms` | `27.7` | `100%` |
| `long-142-in-256-out` | `C1` | `44.3 ms` | `38.1 ms` | `9,753.9 ms` | `26.7` | `100%` |
| `long-142-in-256-out` | `C2` | `9,402.4 ms` | `36.6 ms` | `18,555.0 ms` | `27.3` | `100%` |

> **Methodology caveat:** Preliminary local sample (`3` measured requests per workload and concurrency level, `1` warmup request). TPOT is estimated from streamed duration; host GPU utilization, memory bandwidth, MFU, and cache hit counters were not collected in this endpoint pass.

Run additional profiling and benchmark scripts:

```powershell
python scripts/profile_inference.py --tokens 8
python scripts/benchmark_attention.py --runs 5 --new-tokens 24
python scripts/benchmark_reference.py --runs 5 --new-tokens 24 --dtype fp16
python scripts/benchmark_scheduler.py --dtype fp32 --runs 3
python scripts/benchmark_serving.py --workload-matrix benchmarks/workloads.json --concurrency 1,2
```

---

## Project Documents

- [Product requirements](PRD.md)
- [Architecture notes](architecture.md)
- [50-phase implementation plan](plans.md)
- [Learning roadmap](learning.md)
- [Local benchmark notes](benchmarks/local-baseline.md)
- [Reference generation record](benchmarks/reference-run.md)
- [Development hardware and software baseline](environment.md)
- [Interview notes](interview.md)

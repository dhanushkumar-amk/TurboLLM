<div align="center">

# TurboLLM

**LLM inference, down to the tensor.**

An open PyTorch inference engine and interactive web studio supporting **7 open-weight model families** (`qwen2`, `qwen3`, `llama`, `mistral`, `gemma`, `gemma2`, `phi3`) with a pinned **`Qwen/Qwen2.5-0.5B-Instruct`** baseline.
Follow every operation from tokenization and `RMSNorm` to `RoPE`, grouped-query attention, `SwiGLU`, `PagedKVCache`, continuous decode batching, and scheduled SSE streaming.

[![Live Demo](https://img.shields.io/badge/Live_Demo-turbollm.vercel.app-F03603?style=flat-square&logo=vercel&logoColor=white)](https://turbollm.vercel.app/)
[![CI](https://github.com/dhanushkumar-amk/TurboLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/dhanushkumar-amk/TurboLLM/actions/workflows/ci.yml)
![PyTorch](https://img.shields.io/badge/PyTorch-FP16_CUDA-111111?style=flat-square&logo=pytorch&logoColor=white)
![Model](https://img.shields.io/badge/Model-Qwen2.5--0.5B-111111?style=flat-square)
![FastAPI](https://img.shields.io/badge/Serving-FastAPI_%2B_SSE-111111?style=flat-square&logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Web-Next.js_16-111111?style=flat-square&logo=nextdotjs&logoColor=white)

**[Live Landing Page ↗](https://turbollm.vercel.app/)** · [Architecture](#architecture) · [Quickstart](#quickstart) · [API Routes](#api-routes) · [Verification](#verification) · [Benchmarks](#local-benchmarks) · [Docs](#project-documentation)

<br />

<img src="public/images/landing-hero.png" alt="TurboLLM interactive landing page hero" width="100%" />

</div>

---

## What TurboLLM Explores

| Component | Implementation | Key File |
|---|---|---|
| **Multi-Model Engine** | `CausalLMModel` supporting `qwen2`, `qwen3`, `llama`, `mistral`, `gemma`, `gemma2`, and `phi3` + INT8/INT4 quantization | [`turbo_llm/model.py`](turbo_llm/model.py) |
| **Zero-Gather Paged KV** | `PagedKVCache` with Automatic Prefix Caching and direct block-table `paged_attention` decode | [`turbo_llm/cache.py`](turbo_llm/cache.py) |
| **Continuous Scheduler** | Batches prefill + decode steps with `torch.compile` option, speculative decoding, and scheduled SSE | [`turbo_llm/scheduler.py`](turbo_llm/scheduler.py) |
| **Self-Hosted Serving** | `turbollm serve` CLI (`--quantize`, `--compile`, `--draft-model`), `Dockerfile`, `/v1/models`, `tools` & JSON mode | [`turbo_llm/cli.py`](turbo_llm/cli.py) |
| **Web Studio & Playground** | Dark-mode landing page, interactive forward-pass & KV lab, and live `/playground` connected to CUDA | [`src/app/playground/page.tsx`](src/app/playground/page.tsx) |

---

## Architecture

TurboLLM targets one pinned checkpoint—[`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) at revision `7ae557604adf67be50417f59c2c2f167def9a775`—so every tensor dimension and memory calculation is concrete:

<div align="center">
  <img src="public/images/architecture-diagram.png" alt="TurboLLM end-to-end architecture diagram" width="100%" />
</div>

| Dimension | Spec | Notes |
|---|---|---|
| Layers | `24` | Identical transformer decoder blocks |
| Hidden / MLP width | `896` -> `4,864` -> `896` | SwiGLU gated activation |
| Attention heads | `14` query / `2` KV (`64` head dim) | `7:1` GQA ratio; eager reference & PyTorch SDPA |
| Vocabulary | `151,936` | Input/output tied embedding weights |
| KV footprint (FP16) | `12,288 B/token` | `0.375 GiB` (`402,653,184 B`) at `32,768` tokens, batch `1` |

<details>
<summary><strong>Repository directory structure</strong></summary>

```text
TurboLLM/
├── turbo_llm/
│   ├── model.py              # Multi-family CausalLMModel (Qwen2/3, Llama, Mistral, Gemma, Phi-3)
│   ├── protocols.py          # SOLID interfaces (CausalLMProtocol, KVCacheAllocator, SchedulerProtocol)
│   ├── quantize.py           # INT8 & packed INT4 weight quantization (Strategy/Registry)
│   ├── cache.py              # PagedKVCache with Automatic Prefix Caching
│   ├── scheduler.py          # Continuous batching + zero-gather decode + torch.compile
│   ├── speculative.py        # Lossless draft + target speculative decoding
│   ├── structured.py         # JSON object mode & OpenAI tool-call parsing
│   ├── schemas.py            # OpenAI-compatible Pydantic request schemas
│   ├── engine.py             # Engine state, semaphores, and env-driven model loader
│   ├── server.py             # FastAPI HTTP/SSE routes, Bearer auth, and CORS
│   ├── cli.py                # vLLM-style `turbollm serve` entrypoint
│   ├── csrc/                 # CUDA C++ kernels (kernels.cu, ops.cpp)
│   └── layers/               # rms_norm, rope, attention (paged_attention), mlp, decoder, triton_ops
├── docs/                     # architecture.md, PRD.md, plans.md, learning.md, environment.md
├── scripts/                  # Verifiers, smoke_server.py, profilers, benchmarks
├── tests/                    # 34 unit & API tests
├── benchmarks/               # Workload definitions & recorded JSON/CSV outputs
└── src/
    ├── app/                  # App Router (/, /playground, /benchmark, /api/engine/*)
    ├── components/           # brand/, motion/, playground/, sections/
    ├── lib/                  # Shared benchmark types & utilities
    └── themes/turbollm/      # Astryx light/dark theme tokens
```

</details>

---

## Quickstart

### 1. Self-Host the Inference Engine (`turbollm serve`)

Keep ML dependencies in `.venv` separate from the Next.js frontend:

```powershell
python -m pip install -r requirements-ml.txt
python -m pip install -e .
turbollm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000
```

Or run any supported family (`Qwen/Qwen3-0.6B`, `meta-llama/Llama-3.2-1B-Instruct`, `mistralai/...`, `google/gemma-2-...`, `microsoft/Phi-3-...`) or Docker:

```bash
docker build -t turbollm .
docker run --gpus all -p 8000:8000 turbollm Qwen/Qwen2.5-0.5B-Instruct --port 8000
```

Smoke-test the live server (`/health`, non-streaming completion, and SSE streaming):

```powershell
python scripts/smoke_server.py
```

### 2. Next.js Interactive Landing Page

**Live deployment:** https://turbollm.vercel.app/

Built with **Next.js 16**, **TypeScript**, **Tailwind CSS v4**, **Astryx** (`turbollm` theme), **Motion**, and **Recharts**:

```bash
npm install
npm run dev
```

Open `http://localhost:3000` for the landing page and `http://localhost:3000/playground` for live streaming inference against your local server, and validate changes with:

```bash
npm run lint
npm run build
npx astryx doctor --built .
```

---

## API Routes

`turbo_llm.server:app` binds admission and serializes GPU execution by default to stay within 8 GB VRAM:

| Method & Path | Purpose | Notes |
|---|---|---|
| `GET /health` | Liveness & model metadata | Reports loaded model ID and `supported_model_types` |
| `GET /v1/models` | OpenAI-compatible model list | Lists active served model and supported families |
| `GET /metrics` | Request, KV & latency counters | Tracks requests, tokens, p50/p95 latency, `paged_kv_blocks_free`, and CUDA VRAM |
| `POST /v1/chat/completions` | Chat completion & SSE stream | Scheduled continuous batching with `stop`, `response_format` (`json_object`), and `tools` support |
| `POST /batch` | Static prompt batching | Equal-length static batch execution (`1–16` prompts) |

<details>
<summary><strong>Example <code>/v1/chat/completions</code> request</strong></summary>

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [{"role": "user", "content": "What does a KV cache do?"}],
    "max_tokens": 64,
    "temperature": 0.0,
    "stream": true
  }'
```

</details>

---

## Verification

Every layer and cache component is tested directly against the pinned Hugging Face reference checkpoint before performance measurement:

```powershell
python -m unittest discover -s tests -v
python scripts/verify_model.py
python scripts/verify_cache.py
```

- **Continuous Integration (`.github/workflows/ci.yml`)**: runs ESLint, Next.js production build, `npx astryx doctor --built .`, Python bytecode checks, and `unittest` on every push and PR to `main`.
- **Automated Releases & Deploy (`.github/workflows/release.yml` + Vercel)**: pushing a `v*` tag verifies CI and publishes a GitHub Release; pushing to `main` deploys the web frontend to [turbollm.vercel.app](https://turbollm.vercel.app/).

<details>
<summary><strong>Individual layer & serving verifiers</strong></summary>

```powershell
python scripts/verify_rms_norm.py    # FP32-accumulated RMSNorm vs Qwen2RMSNorm
python scripts/verify_rope.py        # Rotary query (14 heads) & key (2 heads) shapes
python scripts/verify_attention.py   # Causal GQA attention vs Hugging Face eager
python scripts/verify_swiglu.py      # SwiGLU MLP parity
python scripts/smoke_server.py       # Live /health, completion, and SSE stream check
```

</details>

---

## Local Benchmarks

Recorded on the development machine documented in [`docs/environment.md`](docs/environment.md) (`AMD Ryzen 7 5800X`, `32 GB RAM`, `NVIDIA GeForce RTX 3050 8 GB`, PyTorch `2.15.0+cu132`, CUDA FP16) from [`benchmarks/results/latest.json`](benchmarks/results/latest.json):

| Workload | Concurrency | TTFT p50 | TPOT est. p50 | E2E p50 | Output tok/s | Greedy match |
|---|---:|---:|---:|---:|---:|---:|
| `short-68-in-128-out` | `C1` | `38.9 ms` | `35.5 ms` | `4,544.3 ms` | `27.9` | `100%` |
| `short-68-in-128-out` | `C2` | `4,589.0 ms` | `36.1 ms` | `9,171.2 ms` | `27.7` | `100%` |
| `long-142-in-256-out` | `C1` | `44.3 ms` | `38.1 ms` | `9,753.9 ms` | `26.7` | `100%` |
| `long-142-in-256-out` | `C2` | `9,402.4 ms` | `36.6 ms` | `18,555.0 ms` | `27.3` | `100%` |

> [!NOTE]
> These are preliminary local samples (`3` measured requests per workload and concurrency level, `1` warmup request). TPOT is estimated from streamed output duration; host GPU utilization, memory bandwidth, MFU, and cache hit counters were not collected. See [`benchmarks/local-baseline.md`](benchmarks/local-baseline.md) for attention, Transformers reference, and continuous-batching microbenchmarks.

<details>
<summary><strong>Profiling & benchmark commands</strong></summary>

```powershell
python scripts/profile_inference.py --tokens 8
python scripts/benchmark_attention.py --runs 5 --new-tokens 24
python scripts/benchmark_reference.py --runs 5 --new-tokens 24 --dtype fp16
python scripts/benchmark_scheduler.py --dtype fp32 --runs 3
python scripts/benchmark_serving.py --workload-matrix benchmarks/workloads.json --concurrency 1,2
```

</details>

---

## Project Documentation

| Document | Contents |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | Forward pass, KV-cache tensor layouts, memory formula, and serving behavior |
| [`docs/PRD.md`](docs/PRD.md) | Project goals, scope, and engineering requirements |
| [`docs/plans.md`](docs/plans.md) | 50-phase implementation roadmap and milestone status |
| [`docs/learning.md`](docs/learning.md) | Concept-by-concept inference learning sequence |
| [`docs/environment.md`](docs/environment.md) | Development hardware, CUDA, and runtime environment |
| [`benchmarks/local-baseline.md`](benchmarks/local-baseline.md) | Eager vs SDPA, reference comparisons, and methodology rules |
| [`benchmarks/reference-run.md`](benchmarks/reference-run.md) | Baseline Hugging Face reference generation log |
| [`environment.md`](environment.md) | Local hardware and software environment baseline |
| [`interview.md`](interview.md) | Systems and inference design notes |

"""FastAPI OpenAI-compatible subset for local TurboLLM inference."""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from transformers import AutoTokenizer

from turbo_llm.cache import PagedKVCache
from turbo_llm.generation import DEFAULT_EOS_TOKEN_IDS, generate, generate_token_stream
from turbo_llm.model import MODEL_ID, MODEL_REVISION, SUPPORTED_MODEL_TYPES, CausalLMModel, QwenModel
from turbo_llm.quantize import quantize_model
from turbo_llm.scheduler import ContinuousBatchScheduler
from turbo_llm.speculative import speculative_generate
from turbo_llm.structured import (
    extract_json_object,
    inject_json_instruction,
    inject_tools_into_messages,
    parse_tool_calls,
)


@dataclass
class Engine:
    model: CausalLMModel
    tokenizer: object
    model_id: str = MODEL_ID
    draft_model: CausalLMModel | None = None
    speculative_k: int = 4
    max_concurrent: int = 1
    queue_limit: int = 16
    admission: asyncio.Semaphore = field(init=False)
    execution: asyncio.Semaphore = field(init=False)
    paged_cache: PagedKVCache | None = field(init=False, default=None)
    scheduler: ContinuousBatchScheduler | None = field(init=False, default=None)
    active: dict[str, str] = field(default_factory=dict)
    requests_total: int = 0
    errors_total: int = 0
    elapsed_total: float = 0.0
    completion_tokens_total: int = 0
    prompt_tokens_total: int = 0
    request_latency_seconds: list[float] = field(default_factory=list)

    def record_completion(self, started: float, prompt_tokens: int, completion_tokens: int) -> None:
        elapsed = time.perf_counter() - started
        self.elapsed_total += elapsed
        self.prompt_tokens_total += prompt_tokens
        self.completion_tokens_total += completion_tokens
        self.request_latency_seconds.append(elapsed)
        if len(self.request_latency_seconds) > 1000:
            del self.request_latency_seconds[:-1000]

    def __post_init__(self) -> None:
        if self.max_concurrent <= 0 or self.queue_limit < 0:
            raise ValueError("max_concurrent must be positive and queue_limit cannot be negative")
        self.admission = asyncio.Semaphore(self.max_concurrent + self.queue_limit)
        self.execution = asyncio.Semaphore(self.max_concurrent)
        if isinstance(self.model, QwenModel):
            pad_id = getattr(self.tokenizer, "pad_token_id", None) or 151643
            first_param = next(self.model.parameters())
            num_kv_heads = int(
                getattr(self.model.config, "num_key_value_heads", self.model.config.num_attention_heads)
            )
            num_blocks = int(os.getenv("TURBOLLM_KV_BLOCKS", "256"))
            block_size = int(os.getenv("TURBOLLM_KV_BLOCK_SIZE", "16"))
            prefix_cache = os.getenv("TURBOLLM_PREFIX_CACHE", "1") != "0"
            self.paged_cache = PagedKVCache(
                num_layers=int(self.model.config.num_hidden_layers),
                num_blocks=num_blocks,
                num_key_value_heads=num_kv_heads,
                block_size=block_size,
                head_dim=self.model.spec.head_dim,
                device=first_param.device,
                dtype=first_param.dtype,
                enable_prefix_cache=prefix_cache,
            )
            self.scheduler = ContinuousBatchScheduler(
                self.model,
                pad_token_id=pad_id,
                max_batch_size=max(1, min(8, self.max_concurrent + self.queue_limit)),
                queue_limit=max(1, self.max_concurrent + self.queue_limit),
                execution_semaphore=self.execution,
                paged_cache=self.paged_cache,
                compile_decode=os.getenv("TURBOLLM_COMPILE", "0") == "1",
            )


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_ID
    messages: list[ChatMessage]
    max_tokens: int = Field(default=64, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    repetition_penalty: float = Field(default=1.0, gt=0.0, le=2.0)
    seed: int | None = None
    stop: str | list[str] | None = None
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    stream: bool = False


class BatchRequest(BaseModel):
    prompts: list[str] = Field(min_length=1, max_length=16)
    max_tokens: int = Field(default=32, ge=1, le=512)


class _StreamEnd:
    pass


_STREAM_END = _StreamEnd()


def _next_stream_item(iterator):
    return next(iterator, _STREAM_END)


def _resolve_dtype(device: torch.device) -> torch.dtype:
    requested = os.getenv("TURBOLLM_DTYPE", "auto").lower()
    if requested == "float16":
        return torch.float16
    if requested == "bfloat16":
        return torch.bfloat16
    if requested == "float32":
        return torch.float32
    return torch.float16 if device.type == "cuda" else torch.float32


def create_app(engine: Engine | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.engine is None:
            model_id = os.getenv("TURBOLLM_MODEL", MODEL_ID)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            dtype = _resolve_dtype(device)
            revision = MODEL_REVISION if model_id == MODEL_ID else None
            model = await run_in_threadpool(
                QwenModel.from_pretrained,
                model_id=model_id,
                revision=revision,
                dtype=dtype,
                device=device,
                attention_backend="sdpa",
            )
            quantize_mode = os.getenv("TURBOLLM_QUANTIZE", "none").lower()
            if quantize_mode in ("int8", "int4"):
                bits = 8 if quantize_mode == "int8" else 4
                model = await run_in_threadpool(quantize_model, model, bits=bits)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            tokenizer = await run_in_threadpool(
                AutoTokenizer.from_pretrained, model_id, revision=revision
            )
            draft_model_id = os.getenv("TURBOLLM_DRAFT_MODEL", "").strip()
            draft_model = None
            if draft_model_id:
                draft_model = await run_in_threadpool(
                    QwenModel.from_pretrained,
                    model_id=draft_model_id,
                    dtype=dtype,
                    device=device,
                    attention_backend="sdpa",
                )
            app.state.engine = Engine(
                model=model,
                tokenizer=tokenizer,
                model_id=model_id,
                draft_model=draft_model,
                speculative_k=int(os.getenv("TURBOLLM_SPECULATIVE_K", "4")),
                max_concurrent=int(os.getenv("TURBOLLM_MAX_CONCURRENT", "1")),
                queue_limit=int(os.getenv("TURBOLLM_QUEUE_LIMIT", "16")),
            )
        yield

    app = FastAPI(title="TurboLLM", version="0.1.0", lifespan=lifespan)
    app.state.engine = engine

    cors_origins = [
        origin.strip()
        for origin in os.getenv("TURBOLLM_CORS_ORIGINS", "*").split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def api_key_guard(request: Request, call_next):
        expected_key = os.getenv("TURBOLLM_API_KEY", "").strip()
        if expected_key and request.url.path not in ("/health", "/docs", "/openapi.json"):
            auth = request.headers.get("authorization", "")
            if auth != f"Bearer {expected_key}":
                return JSONResponse(status_code=401, content={"detail": "Invalid or missing API key"})
        return await call_next(request)

    @app.get("/health")
    async def health():
        current = app.state.engine
        return {
            "status": "ok" if current is not None else "loading",
            "model": current.model_id if current is not None else os.getenv("TURBOLLM_MODEL", MODEL_ID),
            "quantize": os.getenv("TURBOLLM_QUANTIZE", "none"),
            "compile": os.getenv("TURBOLLM_COMPILE", "0") == "1",
            "supported_model_types": list(SUPPORTED_MODEL_TYPES),
        }

    @app.get("/metrics")
    async def metrics():
        current = app.state.engine
        if current is None:
            return {"requests_total": 0, "errors_total": 0, "active_requests": 0}
        latencies = sorted(current.request_latency_seconds)
        def percentile(p: float) -> float | None:
            if not latencies:
                return None
            position = (len(latencies) - 1) * p
            lower = int(position)
            upper = min(lower + 1, len(latencies) - 1)
            return round(latencies[lower] + (latencies[upper] - latencies[lower]) * (position - lower), 3)
        return {
            "requests_total": current.requests_total,
            "errors_total": current.errors_total,
            "active_requests": len(current.active),
            "elapsed_seconds_total": round(current.elapsed_total, 3),
            "prompt_tokens_total": current.prompt_tokens_total,
            "completion_tokens_total": current.completion_tokens_total,
            "request_latency_seconds_p50": percentile(0.5),
            "request_latency_seconds_p95": percentile(0.95),
            "paged_kv_blocks_free": current.paged_cache.free_count if current.paged_cache else None,
            "paged_kv_blocks_total": current.paged_cache.num_blocks if current.paged_cache else None,
            "cuda_memory_allocated_bytes": torch.cuda.memory_allocated() if torch.cuda.is_available() else None,
        }

    @app.get("/v1/models")
    async def list_models():
        current = app.state.engine
        active_id = current.model_id if current is not None else os.getenv("TURBOLLM_MODEL", MODEL_ID)
        return {
            "object": "list",
            "data": [
                {
                    "id": active_id,
                    "object": "model",
                    "owned_by": "turbollm",
                    "supported_model_types": list(SUPPORTED_MODEL_TYPES),
                }
            ],
        }

    @app.post("/batch")
    async def static_batch(request: BatchRequest):
        current: Engine | None = app.state.engine
        if current is None:
            raise HTTPException(status_code=503, detail="model is loading")
        encoded = [current.tokenizer(prompt, return_tensors="pt").input_ids
                   for prompt in request.prompts]
        lengths = {item.shape[1] for item in encoded}
        if len(lengths) != 1:
            raise HTTPException(status_code=400, detail="static batch prompts must have equal token lengths")
        if next(iter(lengths)) + request.max_tokens > current.model.config.max_position_embeddings:
            raise HTTPException(status_code=400, detail="prompt plus max_tokens exceeds model context length")
        if not await _admit(current):
            raise HTTPException(status_code=429, detail="request queue is full")
        await current.execution.acquire()
        request_id = f"batch-{uuid.uuid4().hex}"
        current.active[request_id] = "prefill"
        current.requests_total += len(encoded)
        started = time.perf_counter()
        try:
            batch_ids = torch.cat(encoded, dim=0).to(next(current.model.parameters()).device)
            current.active[request_id] = "decode"
            result = await run_in_threadpool(
                generate, current.model, batch_ids, max_new_tokens=request.max_tokens
            )
            current.record_completion(started, sum(item.shape[1] for item in encoded),
                                      result.generated_tokens * len(encoded))
            return {"choices": [
                {"index": index, "text": current.tokenizer.decode(
                    result.sequences[index, result.prompt_tokens:], skip_special_tokens=True
                )}
                for index in range(len(encoded))
            ]}
        except Exception as exc:
            current.errors_total += 1
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            current.active.pop(request_id, None)
            current.execution.release()
            current.admission.release()

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest):
        current: Engine | None = app.state.engine
        if current is None:
            raise HTTPException(status_code=503, detail="model is loading")
        if request.model not in (current.model_id, MODEL_ID, "turbo-llm"):
            raise HTTPException(status_code=400, detail=f"unsupported model: {request.model}")
        if not request.messages:
            raise HTTPException(status_code=400, detail="messages must not be empty")
        if not await _admit(current):
            raise HTTPException(status_code=429, detail="request queue is full")

        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        current.active[request_id] = "queued"
        current.requests_total += 1
        execution_acquired = False
        stream_handed_off = False
        try:
            raw_messages = [message.model_dump() for message in request.messages]
            raw_messages = inject_tools_into_messages(raw_messages, request.tools)
            raw_messages = inject_json_instruction(raw_messages, request.response_format)
            encoded = current.tokenizer.apply_chat_template(
                raw_messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            if not torch.is_tensor(encoded):
                encoded = encoded["input_ids"]
            if encoded.shape[1] + request.max_tokens > current.model.config.max_position_embeddings:
                raise HTTPException(status_code=400, detail="prompt plus max_tokens exceeds model context length")
            device = next(current.model.parameters()).device
            encoded = encoded.to(device)
            scheduled = current.scheduler is not None
            if not scheduled:
                await current.execution.acquire()
                execution_acquired = True
            current.active[request_id] = "prefill"
            if request.stream:
                current.active[request_id] = "decode"
                stream_handed_off = True
                return StreamingResponse(
                    _stream_response(
                        current,
                        request,
                        encoded,
                        request_id,
                        execution_acquired=execution_acquired,
                    ),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
                )
            started = time.perf_counter()
            current.active[request_id] = "decode"
            if current.draft_model is not None and not request.stream:
                spec_res = await run_in_threadpool(
                    speculative_generate,
                    current.model,
                    current.draft_model,
                    encoded,
                    max_new_tokens=request.max_tokens,
                    gamma=current.speculative_k,
                    temperature=request.temperature,
                    top_k=request.top_k,
                    top_p=request.top_p,
                    seed=request.seed,
                )
                sequences = spec_res.sequences
                prompt_tokens = spec_res.prompt_tokens
                generated_tokens = spec_res.generated_tokens
            elif scheduled:
                sequences = await current.scheduler.submit(
                    encoded,
                    max_new_tokens=request.max_tokens,
                    temperature=request.temperature,
                    top_k=request.top_k,
                    top_p=request.top_p,
                    repetition_penalty=request.repetition_penalty,
                    seed=request.seed,
                )
                prompt_tokens = encoded.shape[1]
                generated_tokens = sequences.shape[1] - prompt_tokens
            else:
                result = await run_in_threadpool(
                    generate,
                    current.model,
                    encoded,
                    max_new_tokens=request.max_tokens,
                    temperature=request.temperature,
                    top_k=request.top_k,
                    top_p=request.top_p,
                    repetition_penalty=request.repetition_penalty,
                    seed=request.seed,
                )
                sequences = result.sequences
                prompt_tokens = result.prompt_tokens
                generated_tokens = result.generated_tokens
            current.record_completion(started, prompt_tokens, generated_tokens)
            text = current.tokenizer.decode(
                sequences[0, prompt_tokens:], skip_special_tokens=True
            )
            stop_sequences = _normalize_stop_sequences(request.stop)
            text, hit_stop = _apply_stop_sequences(text, stop_sequences)
            if request.response_format and request.response_format.get("type") == "json_object":
                text = extract_json_object(text)
            cleaned_content, tool_calls = parse_tool_calls(text, request.tools)
            last_token = int(sequences[0, -1]) if generated_tokens > 0 else None
            finish_reason = (
                "tool_calls"
                if tool_calls
                else (
                    "length"
                    if (not hit_stop and generated_tokens >= request.max_tokens and last_token not in DEFAULT_EOS_TOKEN_IDS)
                    else "stop"
                )
            )
            message_payload: dict[str, Any] = {"role": "assistant", "content": cleaned_content}
            if tool_calls:
                message_payload["tool_calls"] = tool_calls
            return {
                "id": request_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": current.model_id,
                "choices": [{"index": 0, "message": message_payload,
                             "finish_reason": finish_reason}],
                "usage": {"prompt_tokens": prompt_tokens,
                          "completion_tokens": generated_tokens,
                          "total_tokens": prompt_tokens + generated_tokens},
            }
        except asyncio.CancelledError:
            current.active[request_id] = "cancelled"
            raise
        except HTTPException:
            current.active[request_id] = "failed"
            raise
        except Exception as exc:
            current.active[request_id] = "failed"
            current.errors_total += 1
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            if not stream_handed_off:
                current.active[request_id] = "completed"
                current.active.pop(request_id, None)
                if execution_acquired:
                    current.execution.release()
                current.admission.release()

    return app


def _normalize_stop_sequences(stop: str | list[str] | None) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    return [item for item in stop if item]


def _apply_stop_sequences(text: str, stop_sequences: list[str]) -> tuple[str, bool]:
    earliest: int | None = None
    for seq in stop_sequences:
        idx = text.find(seq)
        if idx != -1 and (earliest is None or idx < earliest):
            earliest = idx
    if earliest is not None:
        return text[:earliest], True
    return text, False


async def _admit(engine: Engine) -> bool:
    try:
        await asyncio.wait_for(engine.admission.acquire(), timeout=0.01)
        return True
    except TimeoutError:
        return False


async def _iter_stream_tokens(
    engine: Engine, request: ChatCompletionRequest, input_ids: torch.Tensor
):
    if engine.scheduler is not None:
        async for token_id in engine.scheduler.submit_stream(
            input_ids,
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            repetition_penalty=request.repetition_penalty,
            seed=request.seed,
        ):
            yield token_id
        return
    iterator = generate_token_stream(
        engine.model,
        input_ids,
        max_new_tokens=request.max_tokens,
        temperature=request.temperature,
        top_k=request.top_k,
        top_p=request.top_p,
        repetition_penalty=request.repetition_penalty,
        seed=request.seed,
    )
    while True:
        token = await run_in_threadpool(_next_stream_item, iterator)
        if token is _STREAM_END:
            break
        yield int(token[0, 0])


async def _stream_response(
    engine: Engine,
    request: ChatCompletionRequest,
    input_ids: torch.Tensor,
    request_id: str,
    *,
    execution_acquired: bool = True,
):
    started = time.perf_counter()
    tokenizer = engine.tokenizer
    prefix = ""
    generated_ids: list[int] = []
    stop_sequences = _normalize_stop_sequences(request.stop)
    try:
        async for token_id in _iter_stream_tokens(engine, request, input_ids):
            generated_ids.append(token_id)
            text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            trimmed, hit_stop = _apply_stop_sequences(text, stop_sequences)
            delta = trimmed[len(prefix):] if trimmed.startswith(prefix) else trimmed
            prefix = trimmed
            if delta:
                chunk = {"id": request_id, "object": "chat.completion.chunk",
                         "created": int(time.time()), "model": engine.model_id,
                         "choices": [{"index": 0, "delta": {"content": delta},
                                      "finish_reason": None}]}
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            if hit_stop:
                break
        usage = {"prompt_tokens": int(input_ids.shape[1]),
                 "completion_tokens": len(generated_ids),
                 "total_tokens": int(input_ids.shape[1]) + len(generated_ids)}
        engine.record_completion(started, usage["prompt_tokens"], usage["completion_tokens"])
        yield f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n"
        yield "data: [DONE]\n\n"
    finally:
        engine.active.pop(request_id, None)
        if execution_acquired:
            engine.execution.release()
        engine.admission.release()


app = create_app()

"""Inference runtime state, admission/execution semaphores, and model loader."""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass, field

import torch
from starlette.concurrency import run_in_threadpool
from transformers import AutoTokenizer

from turbo_llm.cache import PagedKVCache
from turbo_llm.model import MODEL_ID, MODEL_REVISION, CausalLMModel, QwenModel
from turbo_llm.quantize import quantize_model
from turbo_llm.scheduler import ContinuousBatchScheduler


@dataclass
class Engine:
    """Owns loaded weights, KV allocator, continuous scheduler, and live metrics."""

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


def resolve_dtype(device: torch.device) -> torch.dtype:
    requested = os.getenv("TURBOLLM_DTYPE", "auto").lower()
    if requested == "float16":
        return torch.float16
    if requested == "bfloat16":
        return torch.bfloat16
    if requested == "float32":
        return torch.float32
    return torch.float16 if device.type == "cuda" else torch.float32


async def load_engine_from_env() -> Engine:
    model_id = os.getenv("TURBOLLM_MODEL", MODEL_ID)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = resolve_dtype(device)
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

    return Engine(
        model=model,
        tokenizer=tokenizer,
        model_id=model_id,
        draft_model=draft_model,
        speculative_k=int(os.getenv("TURBOLLM_SPECULATIVE_K", "4")),
        max_concurrent=int(os.getenv("TURBOLLM_MAX_CONCURRENT", "1")),
        queue_limit=int(os.getenv("TURBOLLM_QUEUE_LIMIT", "16")),
    )

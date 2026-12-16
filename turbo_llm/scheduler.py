"""Continuous decode scheduler with optional paged KV cache backing."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from collections.abc import AsyncIterator, Sequence

import torch
from starlette.concurrency import run_in_threadpool

from turbo_llm.cache import PagedKVCache
from turbo_llm.model import CausalLMModel
from turbo_llm.protocols import CausalLMProtocol, KVCacheAllocator
from turbo_llm.sampling import sample_next_token
from turbo_llm.generation import DEFAULT_EOS_TOKEN_IDS


@dataclass
class _Job:
    input_ids: torch.Tensor
    max_new_tokens: int
    future: asyncio.Future
    eos_token_id: int | Sequence[int] | None
    temperature: float
    top_k: int
    top_p: float
    repetition_penalty: float
    seed: int | None
    request_id: str = field(default_factory=lambda: f"job-{uuid.uuid4().hex}")
    generated: int = 0
    generator: torch.Generator | None = None
    past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
    token_queue: asyncio.Queue[int | BaseException | None] | None = None


class ContinuousBatchScheduler:
    """Admit requests between token steps and batch active requests together."""

    def __init__(
        self,
        model: CausalLMProtocol,
        *,
        pad_token_id: int = 151643,
        max_batch_size: int = 8,
        queue_limit: int = 32,
        batch_window_seconds: float = 0.005,
        execution_semaphore: asyncio.Semaphore | None = None,
        paged_cache: KVCacheAllocator | None = None,
        compile_decode: bool = False,
    ) -> None:
        if min(max_batch_size, queue_limit) <= 0 or batch_window_seconds < 0:
            raise ValueError("batch and queue sizes must be positive; window cannot be negative")
        self.model = model
        self.pad_token_id = pad_token_id
        self.max_batch_size = max_batch_size
        self.batch_window_seconds = batch_window_seconds
        self.execution_semaphore = execution_semaphore
        self.paged_cache = paged_cache
        self.compile_decode = compile_decode
        self._forward_fn = _maybe_compile_forward(compile_decode)
        self.queue: asyncio.Queue[_Job] = asyncio.Queue(maxsize=queue_limit)
        self._worker_task: asyncio.Task | None = None
        self._worker_lock = asyncio.Lock()
        self.requests_completed = 0
        self.requests_cancelled = 0

    async def _enqueue_job(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        eos_token_id: int | Sequence[int] | None,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        seed: int | None,
        token_queue: asyncio.Queue[int | BaseException | None] | None = None,
    ) -> _Job:
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
            raise ValueError("each scheduled prompt must have shape (1, sequence)")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if input_ids.shape[1] + max_new_tokens > self.model.config.max_position_embeddings:
            raise ValueError("prompt plus generated tokens exceeds model context length")
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        job = _Job(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            future=future,
            eos_token_id=eos_token_id,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            token_queue=token_queue,
        )
        try:
            self.queue.put_nowait(job)
        except asyncio.QueueFull as exc:
            raise MemoryError("continuous-batch request queue is full") from exc
        async with self._worker_lock:
            if self._worker_task is None or self._worker_task.done():
                self._worker_task = asyncio.create_task(self._run())
        return job

    async def submit(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        eos_token_id: int | Sequence[int] | None = DEFAULT_EOS_TOKEN_IDS,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
    ) -> torch.Tensor:
        job = await self._enqueue_job(
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
        )
        try:
            return await job.future
        except asyncio.CancelledError:
            job.future.cancel()
            if self.paged_cache is not None:
                self.paged_cache.release(job.request_id)
            self.requests_cancelled += 1
            raise

    async def submit_stream(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        eos_token_id: int | Sequence[int] | None = DEFAULT_EOS_TOKEN_IDS,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
    ) -> AsyncIterator[int]:
        token_queue: asyncio.Queue[int | BaseException | None] = asyncio.Queue()
        job = await self._enqueue_job(
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            token_queue=token_queue,
        )
        try:
            while True:
                item = await token_queue.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            if not job.future.done():
                job.future.cancel()
                if self.paged_cache is not None:
                    self.paged_cache.release(job.request_id)
                self.requests_cancelled += 1

    async def _run(self) -> None:
        active: list[_Job] = []
        while True:
            previous_active = []
            for job in active:
                if job.future.cancelled():
                    if self.paged_cache is not None:
                        self.paged_cache.release(job.request_id)
                else:
                    previous_active.append(job)
            incoming: list[_Job] = []
            if not previous_active:
                try:
                    first = await asyncio.wait_for(self.queue.get(), timeout=0.1)
                    self.queue.task_done()
                    incoming.append(first)
                except TimeoutError:
                    async with self._worker_lock:
                        if self.queue.empty():
                            self._worker_task = None
                            return
                    continue
            if self.batch_window_seconds:
                await asyncio.sleep(self.batch_window_seconds)
            while len(incoming) < self.max_batch_size:
                try:
                    incoming.append(self.queue.get_nowait())
                    self.queue.task_done()
                except asyncio.QueueEmpty:
                    break
            incoming = [job for job in incoming if not job.future.cancelled()]
            if not previous_active and not incoming:
                continue
            try:
                new_active = await self._prefill(incoming) if incoming else []
                previous_active = await self._decode(previous_active) if previous_active else []
                active = previous_active + new_active
            except Exception as exc:
                for job in previous_active + incoming:
                    if not job.future.done():
                        job.future.set_exception(exc)
                    if job.token_queue is not None:
                        job.token_queue.put_nowait(exc)
                    if self.paged_cache is not None:
                        self.paged_cache.release(job.request_id)
                active = []

    async def _forward(
        self,
        input_ids,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        paged_kv=None,
    ):
        if self.execution_semaphore is None:
            return await run_in_threadpool(
                self._forward_fn, self.model, input_ids, attention_mask,
                position_ids, past_key_values, paged_kv,
            )
        async with self.execution_semaphore:
            return await run_in_threadpool(
                self._forward_fn, self.model, input_ids, attention_mask,
                position_ids, past_key_values, paged_kv,
            )

    async def _prefill(self, jobs: list[_Job]) -> list[_Job]:
        device = next(self.model.parameters()).device
        matched_lengths: list[int] = []
        prompt_lists: list[list[int]] = []
        for job in jobs:
            tokens = job.input_ids[0].tolist()
            prompt_lists.append(tokens)
            if self.paged_cache is not None:
                # Re-use full cached prefix blocks when available; only forward the uncached suffix.
                matched_lengths.append(
                    self.paged_cache.create_request_from_prefix(job.request_id, tokens)
                )
            else:
                matched_lengths.append(0)

        suffixes = [job.input_ids[:, matched:] for job, matched in zip(jobs, matched_lengths)]
        max_suffix = max(s.shape[1] for s in suffixes)
        max_prefix = max(matched_lengths)

        ids = torch.full(
            (len(jobs), max_suffix), self.pad_token_id,
            dtype=jobs[0].input_ids.dtype, device=device,
        )
        mask = torch.zeros((len(jobs), max_prefix + max_suffix), dtype=torch.bool, device=device)
        positions = torch.zeros((len(jobs), max_suffix), dtype=torch.long, device=device)

        for row, (suffix, matched) in enumerate(zip(suffixes, matched_lengths)):
            seq_len = suffix.shape[1]
            pad_suffix = max_suffix - seq_len
            ids[row, pad_suffix:] = suffix[0].to(device)
            if matched > 0:
                mask[row, max_prefix - matched : max_prefix] = True
            mask[row, max_prefix + pad_suffix :] = True
            positions[row, pad_suffix:] = torch.arange(
                matched, matched + seq_len, dtype=torch.long, device=device
            )

        batched_prefix = None
        if max_prefix > 0 and self.paged_cache is not None:
            per_job_prefix = [self.paged_cache.read(job.request_id) for job in jobs]
            num_layers = per_job_prefix[0][0].shape[0]
            batched_layers = []
            for layer_index in range(num_layers):
                k_rows, v_rows = [], []
                for idx, matched in enumerate(matched_lengths):
                    k_pref = per_job_prefix[idx][0][layer_index : layer_index + 1]
                    v_pref = per_job_prefix[idx][1][layer_index : layer_index + 1]
                    pad_pref = max_prefix - matched
                    k_rows.append(torch.nn.functional.pad(k_pref, (0, 0, pad_pref, 0)))
                    v_rows.append(torch.nn.functional.pad(v_pref, (0, 0, pad_pref, 0)))
                batched_layers.append((torch.cat(k_rows, dim=0), torch.cat(v_rows, dim=0)))
            batched_prefix = tuple(batched_layers)

        output = await self._forward(ids, mask, positions, batched_prefix)
        active = []
        for row, (job, suffix, matched, tokens) in enumerate(
            zip(jobs, suffixes, matched_lengths, prompt_lists)
        ):
            suffix_len = suffix.shape[1]
            if self.paged_cache is not None:
                k_layers = torch.stack(
                    [key[row, :, -suffix_len:, :] for key, _ in output.past_key_values], dim=0
                )
                v_layers = torch.stack(
                    [value[row, :, -suffix_len:, :] for _, value in output.past_key_values], dim=0
                )
                self.paged_cache.append_sequence(job.request_id, k_layers, v_layers)
                self.paged_cache.register_prefix_blocks(job.request_id, tokens)
            else:
                pad_count = max_suffix - suffix_len
                job.past_key_values = tuple(
                    (key[row:row + 1, :, pad_count:, :].contiguous(),
                     value[row:row + 1, :, pad_count:, :].contiguous())
                    for key, value in output.past_key_values
                )
            self._sample_and_advance(job, output.logits[row:row + 1, -1, :])
            if not self._finish_if_done(job):
                active.append(job)
        return active

    async def _decode(self, jobs: list[_Job]) -> list[_Job]:
        kept_jobs = []
        for job in jobs:
            if job.future.cancelled():
                if self.paged_cache is not None:
                    self.paged_cache.release(job.request_id)
            else:
                kept_jobs.append(job)
        jobs = kept_jobs
        if not jobs:
            return []
        device = next(self.model.parameters()).device
        if self.paged_cache is not None and isinstance(self.model, CausalLMModel):
            # Zero-gather decode: pass physical block tables directly into CausalLMModel/DecoderLayer
            # instead of gathering/padding contiguous KV tensors on every step.
            request_ids = [job.request_id for job in jobs]
            cache_lengths = [self.paged_cache.lengths[rid] for rid in request_ids]
            positions = torch.tensor(
                [[length] for length in cache_lengths], dtype=torch.long, device=device
            )
            input_ids = torch.cat([job.input_ids[:, -1:].to(device) for job in jobs], dim=0)
            output = await self._forward(
                input_ids, None, positions, None, paged_kv=(self.paged_cache, request_ids)
            )
            active = []
            for row, job in enumerate(jobs):
                k_tok = torch.stack(
                    [key[row, :, -1, :] for key, _ in output.past_key_values], dim=0
                )
                v_tok = torch.stack(
                    [value[row, :, -1, :] for _, value in output.past_key_values], dim=0
                )
                self.paged_cache.append(job.request_id, k_tok, v_tok)
                self._sample_and_advance(job, output.logits[row:row + 1, -1, :])
                if not self._finish_if_done(job):
                    active.append(job)
            return active

        if self.paged_cache is not None:
            per_job_kv = [self.paged_cache.read(job.request_id) for job in jobs]
            cache_lengths = [kv[0].shape[2] for kv in per_job_kv]
            num_layers = per_job_kv[0][0].shape[0]
        else:
            per_job_kv = None
            cache_lengths = [job.past_key_values[0][0].shape[2] for job in jobs]
            num_layers = len(jobs[0].past_key_values)
        max_cache_length = max(cache_lengths)
        batch_size = len(jobs)
        batched_cache = []
        for layer_index in range(num_layers):
            key_rows, value_rows = [], []
            for idx, (job, cache_length) in enumerate(zip(jobs, cache_lengths)):
                if per_job_kv is not None:
                    key = per_job_kv[idx][0][layer_index:layer_index + 1]
                    value = per_job_kv[idx][1][layer_index:layer_index + 1]
                else:
                    key, value = job.past_key_values[layer_index]
                pad = max_cache_length - cache_length
                key_rows.append(torch.nn.functional.pad(key, (0, 0, pad, 0)))
                value_rows.append(torch.nn.functional.pad(value, (0, 0, pad, 0)))
            batched_cache.append((torch.cat(key_rows, dim=0), torch.cat(value_rows, dim=0)))

        mask = torch.zeros((batch_size, max_cache_length + 1), dtype=torch.bool, device=device)
        positions = torch.empty((batch_size, 1), dtype=torch.long, device=device)
        for row, cache_length in enumerate(cache_lengths):
            mask[row, max_cache_length - cache_length:] = True
            positions[row, 0] = cache_length
        input_ids = torch.cat([job.input_ids[:, -1:].to(device) for job in jobs], dim=0)
        output = await self._forward(
            input_ids, mask, positions, tuple(batched_cache)
        )
        active = []
        for row, (job, cache_length) in enumerate(zip(jobs, cache_lengths)):
            if self.paged_cache is not None:
                k_tok = torch.stack(
                    [key[row, :, -1, :] for key, _ in output.past_key_values], dim=0
                )
                v_tok = torch.stack(
                    [value[row, :, -1, :] for _, value in output.past_key_values], dim=0
                )
                self.paged_cache.append(job.request_id, k_tok, v_tok)
            else:
                start = max_cache_length - cache_length
                job.past_key_values = tuple(
                    (key[row:row + 1, :, start:, :].contiguous(),
                     value[row:row + 1, :, start:, :].contiguous())
                    for key, value in output.past_key_values
                )
            self._sample_and_advance(job, output.logits[row:row + 1, -1, :])
            if not self._finish_if_done(job):
                active.append(job)
        return active

    def _sample_and_advance(self, job: _Job, logits: torch.Tensor) -> None:
        if job.generator is None and job.seed is not None:
            job.generator = torch.Generator(device=logits.device).manual_seed(job.seed)
        token = sample_next_token(
            logits,
            temperature=job.temperature,
            top_k=job.top_k,
            top_p=job.top_p,
            repetition_penalty=job.repetition_penalty,
            previous_tokens=job.input_ids,
            generator=job.generator,
        )
        job.input_ids = torch.cat((job.input_ids, token.to(job.input_ids.device)), dim=1)
        job.generated += 1
        if job.token_queue is not None and not job.future.cancelled():
            job.token_queue.put_nowait(int(token[0, 0]))

    def _finish_if_done(self, job: _Job) -> bool:
        last_token = int(job.input_ids[0, -1])
        finished = (
            job.future.cancelled()
            or job.generated >= job.max_new_tokens
            or (job.eos_token_id is not None and last_token in (
                (job.eos_token_id,) if isinstance(job.eos_token_id, int) else job.eos_token_id
            ))
        )
        if finished:
            if self.paged_cache is not None:
                self.paged_cache.release(job.request_id)
            if not job.future.done():
                job.future.set_result(job.input_ids)
            if job.token_queue is not None:
                job.token_queue.put_nowait(None)
            self.requests_completed += 1
        return finished


@torch.inference_mode()
def _model_forward(
    model, input_ids, attention_mask, position_ids, past_key_values, paged_kv=None
):
    if paged_kv is not None:
        return model(
            input_ids,
            position_ids=position_ids,
            paged_kv=paged_kv,
        )
    return model(
        input_ids,
        past_key_values=past_key_values,
        attention_mask=attention_mask,
        position_ids=position_ids,
    )


def _maybe_compile_forward(enabled: bool):
    if not enabled:
        return _model_forward
    try:
        return torch.compile(_model_forward, mode="reduce-overhead", dynamic=True)
    except Exception:
        return _model_forward

"""SOLID interfaces (ISP / DIP) decoupling TurboLLM's engine, cache, scheduler, and server."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any, Protocol, runtime_checkable

import torch


@runtime_checkable
class CausalLMProtocol(Protocol):
    """Minimal contract any model must satisfy for generation and scheduling."""

    config: Any

    def parameters(self) -> Iterator[torch.nn.Parameter]: ...

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> Any: ...


@runtime_checkable
class TokenizerProtocol(Protocol):
    """Minimal tokenizer contract required by FastAPI serving."""

    def apply_chat_template(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any: ...

    def decode(self, token_ids: Any, skip_special_tokens: bool = True) -> str: ...

    def __call__(self, text: str, return_tensors: str = "pt") -> Any: ...


@runtime_checkable
class KVCacheAllocator(Protocol):
    """Abstract KV page allocator (LSP / DIP) used by ContinuousBatchScheduler."""

    num_blocks: int

    @property
    def free_count(self) -> int: ...

    def create_request(self, request_id: str) -> None: ...

    def append(self, request_id: str, keys: torch.Tensor, values: torch.Tensor) -> None: ...

    def append_sequence(self, request_id: str, keys: torch.Tensor, values: torch.Tensor) -> None: ...

    def read(self, request_id: str) -> tuple[torch.Tensor, torch.Tensor]: ...

    def release(self, request_id: str) -> None: ...


@runtime_checkable
class SchedulerProtocol(Protocol):
    """Request scheduling contract consumed by HTTP / SSE handlers."""

    async def submit(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        eos_token_id: int | Sequence[int] | None = ...,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
    ) -> torch.Tensor: ...

    def submit_stream(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        eos_token_id: int | Sequence[int] | None = ...,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
    ) -> AsyncIterator[int]: ...

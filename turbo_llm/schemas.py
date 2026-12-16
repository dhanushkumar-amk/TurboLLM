"""OpenAI-compatible Pydantic request schemas for TurboLLM."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from turbo_llm.model import MODEL_ID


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

"""Structured JSON mode and OpenAI-compatible tool-call parsing helpers."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any


_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def inject_tools_into_messages(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Prepend OpenAI tool schemas to system context when ``tools`` are provided."""
    if not tools:
        return messages
    tool_specs = json.dumps(tools, ensure_ascii=False)
    instruction = (
        "You have access to the following tools. When calling a tool, respond with "
        "<tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>.\n"
        f"Tools: {tool_specs}"
    )
    updated = [dict(m) for m in messages]
    if updated and updated[0].get("role") == "system":
        updated[0]["content"] = f"{updated[0].get('content', '')}\n\n{instruction}".strip()
    else:
        updated.insert(0, {"role": "system", "content": instruction})
    return updated


def inject_json_instruction(
    messages: list[dict[str, Any]],
    response_format: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Enforce JSON-only instructions when ``response_format.type == 'json_object'``."""
    if not response_format or response_format.get("type") != "json_object":
        return messages
    instruction = "Respond ONLY with a valid JSON object and no surrounding markdown or prose."
    updated = [dict(m) for m in messages]
    if updated and updated[0].get("role") == "system":
        updated[0]["content"] = f"{updated[0].get('content', '')}\n\n{instruction}".strip()
    else:
        updated.insert(0, {"role": "system", "content": instruction})
    return updated


def extract_json_object(text: str) -> str:
    """Extract and normalize a valid JSON object from model output if present."""
    stripped = text.strip()
    fence = _JSON_FENCE_RE.search(stripped)
    candidate = fence.group(1).strip() if fence else stripped
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        snippet = candidate[start : end + 1]
        try:
            parsed = json.loads(snippet)
            if isinstance(parsed, dict):
                return json.dumps(parsed, ensure_ascii=False)
        except json.JSONDecodeError:
            pass
    return stripped


def parse_tool_calls(
    text: str,
    tools: list[dict[str, Any]] | None,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Parse ``<tool_call>...</tool_call>`` blocks into OpenAI ``tool_calls`` objects."""
    if not tools:
        return text, []

    allowed_names = {
        fn.get("name")
        for tool in tools
        for fn in [tool.get("function") or {}]
        if fn.get("name")
    }

    matches = _TOOL_CALL_TAG_RE.findall(text)
    if not matches:
        return text, []

    tool_calls: list[dict[str, Any]] = []
    for raw in matches:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        name = payload.get("name")
        if not name or (allowed_names and name not in allowed_names):
            continue
        arguments = payload.get("arguments", {})
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        })

    if not tool_calls:
        return text, []

    cleaned = _TOOL_CALL_TAG_RE.sub("", text).strip() or None
    return cleaned, tool_calls

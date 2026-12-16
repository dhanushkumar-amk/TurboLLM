"""Command-line interface for self-hosting TurboLLM (vLLM-style ``turbollm serve``)."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence

import uvicorn

from turbo_llm.model import MODEL_ID


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="turbollm",
        description="TurboLLM self-hosted inference CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser(
        "serve",
        help="Start the OpenAI-compatible HTTP + SSE inference server",
    )
    serve.add_argument(
        "model",
        nargs="?",
        default=MODEL_ID,
        help=f"Hugging Face model ID to serve (default: {MODEL_ID})",
    )
    serve.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    serve.add_argument(
        "--dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="auto",
        help="Model weights dtype (default: auto -> float16 on CUDA, float32 on CPU)",
    )
    serve.add_argument(
        "--max-concurrent",
        type=int,
        default=4,
        help="Maximum concurrent execution slots (default: 4)",
    )
    serve.add_argument(
        "--queue-limit",
        type=int,
        default=16,
        help="Admission queue depth before HTTP 429 (default: 16)",
    )
    serve.add_argument(
        "--quantize",
        choices=("none", "int8", "int4"),
        default="none",
        help="Weight-only quantization for decoder blocks (default: none)",
    )
    serve.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile on the scheduler forward pass",
    )
    serve.add_argument(
        "--draft-model",
        default="",
        help="Optional draft Hugging Face model ID for speculative decoding",
    )
    serve.add_argument(
        "--speculative-k",
        type=int,
        default=4,
        help="Number of draft tokens per speculative step (default: 4)",
    )
    serve.add_argument(
        "--api-key",
        default="",
        help="Optional Bearer API key required for /v1/* and /batch",
    )
    serve.add_argument(
        "--cors-origins",
        default="*",
        help="Comma-separated CORS allowed origins (default: *)",
    )
    serve.add_argument(
        "--log-level",
        default="info",
        choices=("critical", "error", "warning", "info", "debug", "trace"),
        help="Uvicorn log level (default: info)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "serve":
        os.environ["TURBOLLM_MODEL"] = args.model
        os.environ["TURBOLLM_DTYPE"] = args.dtype
        os.environ["TURBOLLM_MAX_CONCURRENT"] = str(args.max_concurrent)
        os.environ["TURBOLLM_QUEUE_LIMIT"] = str(args.queue_limit)
        os.environ["TURBOLLM_QUANTIZE"] = args.quantize
        os.environ["TURBOLLM_COMPILE"] = "1" if args.compile else "0"
        if args.draft_model:
            os.environ["TURBOLLM_DRAFT_MODEL"] = args.draft_model
        os.environ["TURBOLLM_SPECULATIVE_K"] = str(args.speculative_k)
        if args.api_key:
            os.environ["TURBOLLM_API_KEY"] = args.api_key
        os.environ["TURBOLLM_CORS_ORIGINS"] = args.cors_origins
        uvicorn.run(
            "turbo_llm.server:app",
            host=args.host,
            port=args.port,
            log_level=args.log_level,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

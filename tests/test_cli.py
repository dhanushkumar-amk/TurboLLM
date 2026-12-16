from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from turbo_llm.cli import build_parser, main


class CliTests(unittest.TestCase):
    def test_serve_parses_vllm_style_flags_and_sets_env(self):
        parser = build_parser()
        args = parser.parse_args([
            "serve",
            "Qwen/Qwen2.5-0.5B-Instruct",
            "--host",
            "127.0.0.1",
            "--port",
            "8080",
            "--dtype",
            "float16",
            "--max-concurrent",
            "8",
            "--queue-limit",
            "32",
            "--quantize",
            "int4",
            "--compile",
        ])
        self.assertEqual(args.command, "serve")
        self.assertEqual(args.model, "Qwen/Qwen2.5-0.5B-Instruct")
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 8080)
        self.assertEqual(args.dtype, "float16")
        self.assertEqual(args.max_concurrent, 8)
        self.assertEqual(args.queue_limit, 32)
        self.assertEqual(args.quantize, "int4")
        self.assertTrue(args.compile)

    def test_main_invokes_uvicorn_with_configured_env(self):
        with patch("turbo_llm.cli.uvicorn.run") as mock_run:
            rc = main([
                "serve",
                "Qwen/Qwen2.5-0.5B-Instruct",
                "--host",
                "0.0.0.0",
                "--port",
                "8000",
                "--max-concurrent",
                "4",
            ])
        self.assertEqual(rc, 0)
        mock_run.assert_called_once_with(
            "turbo_llm.server:app",
            host="0.0.0.0",
            port=8000,
            log_level="info",
        )
        self.assertEqual(os.environ.get("TURBOLLM_MODEL"), "Qwen/Qwen2.5-0.5B-Instruct")
        self.assertEqual(os.environ.get("TURBOLLM_MAX_CONCURRENT"), "4")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import asyncio
import os
import unittest
from unittest.mock import patch

import torch
from fastapi.testclient import TestClient

from turbo_llm.server import ChatCompletionRequest, ChatMessage, Engine, _stream_response, create_app


class TinyOutput:
    def __init__(self, logits):
        self.logits = logits
        self.past_key_values = ()


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.config = type("Config", (), {"max_position_embeddings": 32})()

    def forward(self, input_ids, past_key_values=None):
        logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 4)
        logits[..., 2] = 2
        return TinyOutput(logits)


class TinyTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return torch.tensor([[1, 2]])

    def decode(self, tokens, skip_special_tokens=True):
        return "tiny response"

    def __call__(self, prompt, return_tensors="pt"):
        return type("Encoded", (), {"input_ids": torch.tensor([[1, 2]])})()


class ServerTests(unittest.TestCase):
    def test_health_metrics_and_chat(self):
        engine = Engine(TinyModel(), TinyTokenizer())
        with TestClient(create_app(engine)) as client:
            self.assertEqual(client.get("/health").json()["status"], "ok")
            response = client.post("/v1/chat/completions", json={
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
            })
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["choices"][0]["message"]["content"], "tiny response")
            metrics = client.get("/metrics").json()
            self.assertEqual(metrics["requests_total"], 1)
            self.assertEqual(metrics["prompt_tokens_total"], 2)
            self.assertEqual(metrics["completion_tokens_total"], 1)
            self.assertIsNotNone(metrics["request_latency_seconds_p50"])

    def test_rejects_unknown_model(self):
        with TestClient(create_app(Engine(TinyModel(), TinyTokenizer()))) as client:
            response = client.post("/v1/chat/completions", json={
                "model": "not-supported", "messages": [{"role": "user", "content": "hi"}],
            })
            self.assertEqual(response.status_code, 400)

    def test_static_batch_and_streaming(self):
        with TestClient(create_app(Engine(TinyModel(), TinyTokenizer()))) as client:
            batch = client.post("/batch", json={"prompts": ["one", "two"], "max_tokens": 1})
            self.assertEqual(batch.status_code, 200, batch.text)
            self.assertEqual(len(batch.json()["choices"]), 2)
            stream = client.post("/v1/chat/completions", json={
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 1,
                "stream": True,
            })
            self.assertEqual(stream.status_code, 200, stream.text)
            self.assertIn("data: [DONE]", stream.text)

    def test_stream_cancellation_releases_request_slots(self):
        async def run():
            engine = Engine(TinyModel(), TinyTokenizer())
            await engine.admission.acquire()
            await engine.execution.acquire()
            engine.active["cancel-me"] = "decode"
            stream = _stream_response(
                engine,
                ChatCompletionRequest(
                    messages=[ChatMessage(role="user", content="hello")], max_tokens=4
                ),
                torch.tensor([[1, 2]]),
                "cancel-me",
            )
            first = await anext(stream)
            self.assertIn("chat.completion.chunk", first)
            await stream.aclose()
            self.assertNotIn("cancel-me", engine.active)
            self.assertTrue(engine.admission._value > 0)
            self.assertTrue(engine.execution._value > 0)

        asyncio.run(run())

    def test_finish_reason_length_and_scheduled_streaming(self):
        class FakeScheduler:
            def __init__(self):
                self.stream_calls = 0

            async def submit_stream(self, input_ids, **kwargs):
                self.stream_calls += 1
                yield 2

        engine = Engine(TinyModel(), TinyTokenizer())
        with TestClient(create_app(engine)) as client:
            response = client.post("/v1/chat/completions", json={
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
            })
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["choices"][0]["finish_reason"], "length")

            fake_scheduler = FakeScheduler()
            engine.scheduler = fake_scheduler
            stream = client.post("/v1/chat/completions", json={
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
                "stream": True,
            })
            self.assertEqual(stream.status_code, 200, stream.text)
            self.assertEqual(fake_scheduler.stream_calls, 1)
            self.assertIn("data: [DONE]", stream.text)

    def test_models_endpoint_and_stop_sequences(self):
        engine = Engine(TinyModel(), TinyTokenizer(), model_id="meta-llama/Llama-3.2-1B-Instruct")
        with TestClient(create_app(engine)) as client:
            models = client.get("/v1/models")
            self.assertEqual(models.status_code, 200)
            payload = models.json()
            self.assertEqual(payload["object"], "list")
            self.assertEqual(payload["data"][0]["id"], "meta-llama/Llama-3.2-1B-Instruct")
            self.assertIn("llama", payload["data"][0]["supported_model_types"])

            stopped = client.post("/v1/chat/completions", json={
                "model": "meta-llama/Llama-3.2-1B-Instruct",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
                "stop": [" response"],
            })
            self.assertEqual(stopped.status_code, 200, stopped.text)
            choice = stopped.json()["choices"][0]
            self.assertEqual(choice["message"]["content"], "tiny")
            self.assertEqual(choice["finish_reason"], "stop")

    def test_api_key_auth_protects_inference_routes(self):
        engine = Engine(TinyModel(), TinyTokenizer())
        with patch.dict(os.environ, {"TURBOLLM_API_KEY": "secret-token"}):
            with TestClient(create_app(engine)) as client:
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(client.get("/v1/models").status_code, 401)
                self.assertEqual(
                    client.get("/v1/models", headers={"Authorization": "Bearer secret-token"}).status_code,
                    200,
                )


if __name__ == "__main__":
    unittest.main()

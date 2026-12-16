from __future__ import annotations

import asyncio
import types
import unittest
from unittest.mock import patch

import torch
from fastapi.testclient import TestClient

from turbo_llm.cache import PagedKVCache
from turbo_llm.generation import generate
from turbo_llm.layers.attention import GroupedQueryAttention, paged_attention
from turbo_llm.layers.triton_ops import rmsnorm_forward
from turbo_llm.model import CausalLMModel
from turbo_llm.scheduler import ContinuousBatchScheduler
from turbo_llm.server import Engine, create_app
from turbo_llm.speculative import speculative_generate
from turbo_llm.structured import (
    extract_json_object,
    inject_json_instruction,
    inject_tools_into_messages,
    parse_tool_calls,
)


class V21Tests(unittest.TestCase):
    def test_zero_gather_paged_attention_matches_contiguous_gqa(self):
        torch.manual_seed(7)
        num_q_heads, num_kv_heads, head_dim = 6, 2, 16
        seq_len, block_size = 7, 3
        cache = PagedKVCache(
            num_layers=1,
            num_blocks=8,
            num_key_value_heads=num_kv_heads,
            block_size=block_size,
            head_dim=head_dim,
            device="cpu",
            dtype=torch.float32,
        )
        cache.create_request("req-1")
        k_seq = torch.randn(1, num_kv_heads, seq_len, head_dim)
        v_seq = torch.randn(1, num_kv_heads, seq_len, head_dim)
        cache.append_sequence("req-1", k_seq, v_seq)

        query = torch.randn(1, num_q_heads, 1, head_dim)
        ref_attn = GroupedQueryAttention(num_q_heads, num_kv_heads, head_dim, backend="eager")
        expected = ref_attn(query, k_seq, v_seq)

        actual = paged_attention(
            query,
            cache.storage[0, 0],
            cache.storage[0, 1],
            [cache.request_blocks["req-1"]],
            [cache.lengths["req-1"]],
        )
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_speculative_decoding_matches_greedy_and_reduces_target_calls(self):
        torch.manual_seed(42)
        cfg = types.SimpleNamespace(
            model_type="qwen2",
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=48,
            num_hidden_layers=2,
            rms_norm_eps=1e-6,
            max_position_embeddings=64,
            rope_theta=10_000.0,
            tie_word_embeddings=True,
        )
        target = CausalLMModel(cfg).float().eval()
        prompt = torch.tensor([[1, 2, 3, 4]])
        baseline = generate(target, prompt, max_new_tokens=9, eos_token_id=None)
        spec = speculative_generate(
            target, target, prompt, max_new_tokens=9, gamma=3, eos_token_id=None
        )
        self.assertTrue(torch.equal(spec.sequences, baseline.sequences))
        self.assertGreater(spec.accepted_draft_tokens, 0)
        self.assertLess(spec.target_forward_calls, spec.generated_tokens)

    def test_structured_json_and_tool_call_parsing_in_server(self):
        raw_json = "Here is the output:\n```json\n{\"status\": \"ok\", \"count\": 2}\n```"
        self.assertEqual(extract_json_object(raw_json), '{"status": "ok", "count": 2}')

        tools = [{"type": "function", "function": {"name": "get_kv_size", "parameters": {}}}]
        msgs = inject_tools_into_messages([{"role": "user", "content": "hi"}], tools)
        msgs = inject_json_instruction(msgs, {"type": "json_object"})
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("get_kv_size", msgs[0]["content"])
        self.assertIn("valid JSON object", msgs[0]["content"])

        text = '<tool_call>{"name": "get_kv_size", "arguments": {"tokens": 4096}}</tool_call>'
        content, calls = parse_tool_calls(text, tools)
        self.assertIsNone(content)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "get_kv_size")

        class ToolTinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))
                self.config = types.SimpleNamespace(max_position_embeddings=32)

            def forward(self, input_ids, past_key_values=None):
                logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 4)
                logits[..., 1] = 2.0
                return types.SimpleNamespace(logits=logits, past_key_values=())

        class ToolTokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return torch.tensor([[1, 2]])

            def decode(self, tokens, skip_special_tokens=True):
                return '<tool_call>{"name": "get_kv_size", "arguments": {"tokens": 128}}</tool_call>'

        with TestClient(create_app(Engine(ToolTinyModel(), ToolTokenizer()))) as client:
            res = client.post("/v1/chat/completions", json={
                "messages": [{"role": "user", "content": "calc"}],
                "tools": tools,
                "max_tokens": 1,
            })
            self.assertEqual(res.status_code, 200, res.text)
            choice = res.json()["choices"][0]
            self.assertEqual(choice["finish_reason"], "tool_calls")
            self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "get_kv_size")

    def test_zero_gather_scheduler_decode_with_causal_lm_and_rmsnorm(self):
        torch.manual_seed(11)
        cfg = types.SimpleNamespace(
            model_type="qwen2",
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=48,
            num_hidden_layers=2,
            rms_norm_eps=1e-6,
            max_position_embeddings=64,
            rope_theta=10_000.0,
            tie_word_embeddings=True,
        )
        model = CausalLMModel(cfg).float().eval()
        prompt = torch.tensor([[1, 2, 3, 4]])
        expected = generate(model, prompt, max_new_tokens=5, eos_token_id=None).sequences

        cache = PagedKVCache(
            num_layers=2,
            num_blocks=16,
            num_key_value_heads=2,
            block_size=2,
            head_dim=8,
            device="cpu",
            dtype=torch.float32,
            enable_prefix_cache=True,
        )
        scheduler = ContinuousBatchScheduler(
            model,
            pad_token_id=0,
            max_batch_size=4,
            queue_limit=4,
            batch_window_seconds=0.001,
            paged_cache=cache,
        )

        async def run():
            with patch.object(cache, "read", side_effect=AssertionError("decode should not call cache.read")):
                actual = await scheduler.submit(prompt, max_new_tokens=5, eos_token_id=None)
            self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(cache.free_count, 16)

        asyncio.run(run())

        x = torch.randn(2, 4, 32)
        w = torch.randn(32)
        y = rmsnorm_forward(x, w, 1e-6, unit_offset=True)
        self.assertEqual(y.shape, x.shape)


if __name__ == "__main__":
    unittest.main()

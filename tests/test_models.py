from __future__ import annotations

import math
import types
import unittest

import torch

from turbo_llm.model import (
    SUPPORTED_MODEL_TYPES,
    CausalLMModel,
    _normalize_state_dict,
)


def _make_config(
    model_type: str,
    *,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int | None = None,
    vocab_size: int = 48,
    num_hidden_layers: int = 2,
    tie_word_embeddings: bool = True,
    attention_bias: bool | None = None,
    hidden_act: str | None = None,
):
    ns = types.SimpleNamespace(
        model_type=model_type,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        vocab_size=vocab_size,
        num_hidden_layers=num_hidden_layers,
        rms_norm_eps=1e-6,
        max_position_embeddings=64,
        rope_theta=10_000.0,
        tie_word_embeddings=tie_word_embeddings,
    )
    if head_dim is not None:
        ns.head_dim = head_dim
    if attention_bias is not None:
        ns.attention_bias = attention_bias
    if hidden_act is not None:
        ns.hidden_act = hidden_act
    return ns


class MultiModelTests(unittest.TestCase):
    def test_all_seven_model_families_prefill_and_decode(self):
        configs = [
            _make_config("qwen2", attention_bias=True),
            _make_config("qwen3", hidden_size=32, num_attention_heads=4, head_dim=12, attention_bias=False),
            _make_config("llama", attention_bias=False, tie_word_embeddings=False),
            _make_config("mistral", head_dim=8, attention_bias=False, tie_word_embeddings=False),
            _make_config("gemma", head_dim=8, hidden_act="gelu_pytorch_tanh"),
            _make_config("gemma2", head_dim=12, hidden_act="gelu_pytorch_tanh"),
            _make_config("phi3", attention_bias=False, tie_word_embeddings=False),
        ]
        self.assertEqual({cfg.model_type for cfg in configs}, set(SUPPORTED_MODEL_TYPES))

        for cfg in configs:
            with self.subTest(model_type=cfg.model_type):
                model = CausalLMModel(cfg, attention_backend="sdpa").eval()
                prompt = torch.tensor([[1, 2, 3, 4]])
                prefill = model(prompt)
                self.assertEqual(prefill.logits.shape, (1, 4, cfg.vocab_size))
                self.assertEqual(len(prefill.past_key_values), cfg.num_hidden_layers)
                expected_head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
                self.assertEqual(
                    prefill.past_key_values[0][0].shape,
                    (1, cfg.num_key_value_heads, 4, expected_head_dim),
                )

                next_tok = torch.tensor([[5]])
                decode = model(next_tok, past_key_values=prefill.past_key_values)
                self.assertEqual(decode.logits.shape, (1, 1, cfg.vocab_size))
                self.assertEqual(decode.past_key_values[0][0].shape[2], 5)

    def test_qwen3_has_qk_norm_and_gemma_scales_embeddings(self):
        qwen3 = CausalLMModel(_make_config("qwen3", head_dim=12))
        self.assertTrue(qwen3.spec.qk_norm)
        self.assertIn("q_norm", qwen3.model.layers[0].self_attn)
        self.assertIn("k_norm", qwen3.model.layers[0].self_attn)

        gemma = CausalLMModel(_make_config("gemma", hidden_size=32))
        self.assertTrue(gemma.spec.norm_unit_offset)
        self.assertAlmostEqual(gemma.spec.embed_scale, math.sqrt(32))

    def test_phi3_fused_state_dict_splits_cleanly(self):
        cfg = _make_config("phi3", hidden_size=16, intermediate_size=24, num_attention_heads=4, num_key_value_heads=2)
        model = CausalLMModel(cfg)
        fused = {
            "model.layers.0.self_attn.qkv_proj.weight": torch.randn((4 + 2 + 2) * 4, 16),
            "model.layers.0.mlp.gate_up_proj.weight": torch.randn(48, 16),
        }
        split = _normalize_state_dict(fused, cfg, model.spec)
        self.assertEqual(split["model.layers.0.self_attn.q_proj.weight"].shape, (16, 16))
        self.assertEqual(split["model.layers.0.self_attn.k_proj.weight"].shape, (8, 16))
        self.assertEqual(split["model.layers.0.self_attn.v_proj.weight"].shape, (8, 16))
        self.assertEqual(split["model.layers.0.mlp.gate_proj.weight"].shape, (24, 16))
        self.assertEqual(split["model.layers.0.mlp.up_proj.weight"].shape, (24, 16))

    def test_rejects_unsupported_model_type(self):
        with self.assertRaises(ValueError):
            CausalLMModel(_make_config("unsupported_arch"))


if __name__ == "__main__":
    unittest.main()

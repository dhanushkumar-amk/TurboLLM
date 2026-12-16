from __future__ import annotations

import types
import unittest

import torch
from torch import nn

from turbo_llm.model import CausalLMModel
from turbo_llm.quantize import QuantizedLinear, quantize_model


class QuantizeTests(unittest.TestCase):
    def test_int8_linear_accuracy_and_memory(self):
        torch.manual_seed(0)
        linear = nn.Linear(64, 32, bias=True).float()
        q = QuantizedLinear.from_linear(linear, bits=8)
        x = torch.randn(2, 5, 64)
        expected = linear(x)
        actual = q(x)
        self.assertEqual(actual.shape, expected.shape)
        self.assertLess((actual - expected).abs().max().item(), 0.05)
        self.assertEqual(q.qweight.dtype, torch.int8)

    def test_int4_packed_linear_accuracy_and_memory(self):
        torch.manual_seed(1)
        linear = nn.Linear(128, 32, bias=False).float()
        q = QuantizedLinear.from_linear(linear, bits=4, group_size=64)
        x = torch.randn(2, 4, 128)
        expected = linear(x)
        actual = q(x)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(q.qweight.dtype, torch.uint8)
        self.assertEqual(q.qweight.shape, (32, 64))
        self.assertLess((actual - expected).abs().mean().item(), 0.25)

    def test_quantize_model_replaces_decoder_linears_and_runs_forward(self):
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
        for bits in (8, 4):
            with self.subTest(bits=bits):
                model = CausalLMModel(cfg).float()
                quantize_model(model, bits=bits, group_size=32)
                self.assertIsInstance(model.model.layers[0].self_attn["q_proj"], QuantizedLinear)
                self.assertIsInstance(model.model.layers[0].mlp.gate_proj, QuantizedLinear)
                self.assertIsInstance(model.lm_head, nn.Linear)
                out = model(torch.tensor([[1, 2, 3]]))
                self.assertEqual(out.logits.shape, (1, 3, 48))


if __name__ == "__main__":
    unittest.main()

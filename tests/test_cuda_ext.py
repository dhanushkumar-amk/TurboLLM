from __future__ import annotations

import unittest
from pathlib import Path

import torch

from turbo_llm.cuda_ext import cuda_ext_available, load_cuda_extension
from turbo_llm.layers.triton_ops import rmsnorm_forward


class CudaExtTests(unittest.TestCase):
    def test_cuda_sources_exist_and_define_kernels(self):
        csrc = Path(__file__).resolve().parents[1] / "turbo_llm" / "csrc"
        cu_text = (csrc / "kernels.cu").read_text(encoding="utf-8")
        cpp_text = (csrc / "ops.cpp").read_text(encoding="utf-8")
        self.assertIn("rms_norm_fp16_kernel", cu_text)
        self.assertIn("int4_gemv_fp16_kernel", cu_text)
        self.assertIn("rope_fp16_kernel", cu_text)
        self.assertIn("paged_attention_fp16_kernel", cu_text)
        self.assertIn("rms_norm", cpp_text)
        self.assertIn("int4_gemv", cpp_text)
        self.assertIn("rope", cpp_text)
        self.assertIn("paged_attention", cpp_text)

    def test_loader_gracefully_returns_none_or_extension(self):
        ext = load_cuda_extension()
        self.assertEqual(cuda_ext_available(), ext is not None)
        x = torch.randn(2, 8)
        w = torch.ones(8)
        out = rmsnorm_forward(x, w, 1e-6)
        self.assertEqual(out.shape, x.shape)


if __name__ == "__main__":
    unittest.main()

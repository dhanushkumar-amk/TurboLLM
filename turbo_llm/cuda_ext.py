"""JIT loader for TurboLLM's custom CUDA C++ kernels with automatic PyTorch fallback."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import CUDA_HOME

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"


@lru_cache(maxsize=1)
def load_cuda_extension():
    """Compile and cache ``turbollm_cuda`` when ``nvcc`` / ``CUDA_HOME`` is available."""
    if not torch.cuda.is_available() or CUDA_HOME is None:
        return None
    try:
        from torch.utils.cpp_extension import load

        return load(
            name="turbollm_cuda",
            sources=[str(_CSRC_DIR / "ops.cpp"), str(_CSRC_DIR / "kernels.cu")],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    except Exception:
        return None


def cuda_ext_available() -> bool:
    return load_cuda_extension() is not None

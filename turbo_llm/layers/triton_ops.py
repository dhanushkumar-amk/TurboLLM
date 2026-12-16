"""Optional fused Triton RMSNorm kernel with automatic PyTorch fallback."""

from __future__ import annotations

import torch

from turbo_llm.cuda_ext import load_cuda_extension

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _rmsnorm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_row,
        N,
        eps,
        unit_offset: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(X_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if unit_offset:
            w = w + 1.0
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = tl.rsqrt(mean_sq + eps)
        y = x * rstd * w
        tl.store(Y_ptr + row * stride_row + cols, y, mask=mask)


def triton_available() -> bool:
    return TRITON_AVAILABLE and torch.cuda.is_available()


def rmsnorm_forward(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    unit_offset: bool = False,
) -> torch.Tensor:
    """Use fused Triton RMSNorm on CUDA when Triton is installed, else PyTorch."""
    if hidden_states.is_cuda and hidden_states.dtype == torch.float16:
        ext = load_cuda_extension()
        if ext is not None:
            return ext.rms_norm(hidden_states, weight, eps, unit_offset)
    if triton_available() and hidden_states.is_cuda and hidden_states.shape[-1] <= 8192:
        orig_shape = hidden_states.shape
        x_2d = hidden_states.contiguous().view(-1, orig_shape[-1])
        y_2d = torch.empty_like(x_2d)
        n_cols = orig_shape[-1]
        block_size = triton.next_power_of_2(n_cols)
        _rmsnorm_fwd_kernel[(x_2d.shape[0],)](
            x_2d,
            weight,
            y_2d,
            x_2d.stride(0),
            n_cols,
            eps,
            unit_offset=unit_offset,
            BLOCK_SIZE=block_size,
        )
        return y_2d.view(orig_shape)

    input_dtype = hidden_states.dtype
    values = hidden_states.float()
    mean_square = values.square().mean(dim=-1, keepdim=True)
    normalized = values * torch.rsqrt(mean_square + eps)
    scale = 1.0 + weight.float() if unit_offset else weight.float()
    return (normalized * scale).to(input_dtype)

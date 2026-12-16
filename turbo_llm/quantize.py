"""Weight-only INT8 and packed INT4 linear quantization for local VRAM savings."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from turbo_llm.cuda_ext import load_cuda_extension


class QuantizedLinear(nn.Module):
    """Linear layer storing weights in INT8 or packed 4-bit uint8 nibbles."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bits: int = 8,
        group_size: int = 128,
        has_bias: bool = False,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        if bits == 4 and in_features % 2 != 0:
            raise ValueError("in_features must be even for packed INT4")
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = min(group_size, in_features) if bits == 4 else in_features
        self.compute_dtype = dtype

        if bits == 8:
            self.register_buffer(
                "qweight",
                torch.empty((out_features, in_features), dtype=torch.int8),
            )
            self.register_buffer(
                "scales",
                torch.empty((out_features, 1), dtype=dtype),
            )
        else:
            if in_features % self.group_size != 0:
                self.group_size = in_features
            num_groups = in_features // self.group_size
            self.register_buffer(
                "qweight",
                torch.empty((out_features, in_features // 2), dtype=torch.uint8),
            )
            self.register_buffer(
                "scales",
                torch.empty((out_features, num_groups, 1), dtype=dtype),
            )

        if has_bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=dtype))
        else:
            self.bias = None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        bits: int = 8,
        group_size: int = 128,
    ) -> "QuantizedLinear":
        weight = linear.weight.detach()
        q = cls(
            linear.in_features,
            linear.out_features,
            bits=bits,
            group_size=group_size,
            has_bias=linear.bias is not None,
            dtype=weight.dtype if weight.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16,
        ).to(weight.device)

        if bits == 8:
            max_abs = weight.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
            scales = max_abs / 127.0
            q.qweight.copy_(torch.clamp(torch.round(weight.float() / scales), -127, 127).to(torch.int8))
            q.scales.copy_(scales.to(q.scales.dtype))
        else:
            grouped = weight.float().view(linear.out_features, -1, q.group_size)
            max_abs = grouped.abs().amax(dim=2, keepdim=True).clamp_min(1e-8)
            scales = max_abs / 7.0
            quantized = torch.clamp(torch.round(grouped / scales), -8, 7).to(torch.int8)
            unsigned = (quantized + 8).to(torch.uint8).view(linear.out_features, linear.in_features)
            packed = (unsigned[:, 0::2] & 0x0F) | ((unsigned[:, 1::2] & 0x0F) << 4)
            q.qweight.copy_(packed)
            q.scales.copy_(scales.to(q.scales.dtype))

        if linear.bias is not None and q.bias is not None:
            q.bias.copy_(linear.bias.detach().to(q.bias.dtype))
        return q

    def dequantize_weight(self, target_dtype: torch.dtype) -> torch.Tensor:
        if self.bits == 8:
            return self.qweight.to(target_dtype) * self.scales.to(target_dtype)
        unpacked = torch.empty(
            (self.out_features, self.in_features // 2, 2),
            device=self.qweight.device,
            dtype=target_dtype,
        )
        unpacked[..., 0] = (self.qweight & 0x0F).to(target_dtype) - 8.0
        unpacked[..., 1] = (self.qweight >> 4).to(target_dtype) - 8.0
        return (
            unpacked.view(self.out_features, -1, self.group_size)
            * self.scales.to(target_dtype)
        ).view(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self.bits == 4
            and x.is_cuda
            and x.dtype == torch.float16
            and x.numel() == self.in_features
        ):
            ext = load_cuda_extension()
            if ext is not None:
                return ext.int4_gemv(x, self.qweight, self.scales, self.bias, self.group_size)
        weight = self.dequantize_weight(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, weight, bias)


def quantize_model(model: nn.Module, *, bits: int = 8, group_size: int = 128) -> nn.Module:
    """Replace decoder block nn.Linear layers with INT8 or packed INT4 QuantizedLinear."""
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise ValueError("model must expose model.layers for decoder quantization")

    def _replace(module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                setattr(module, name, QuantizedLinear.from_linear(child, bits=bits, group_size=group_size))
            else:
                _replace(child)

    for layer in layers:
        _replace(layer)
    return model

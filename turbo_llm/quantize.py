"""Weight-only quantization using OCP Strategy/Registry pattern (INT8 & packed INT4)."""

from __future__ import annotations

from typing import Protocol

import torch
from torch import nn
from torch.nn import functional as F

from turbo_llm.cuda_ext import load_cuda_extension


class QuantizationStrategy(Protocol):
    """Strategy interface for packing and dequantizing linear layer weights."""

    bits: int

    def pack(
        self, weight: torch.Tensor, group_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, int]: ...

    def dequantize(
        self, qweight: torch.Tensor, scales: torch.Tensor, out_features: int, in_features: int, group_size: int, target_dtype: torch.dtype
    ) -> torch.Tensor: ...


class Int8Strategy:
    bits = 8

    def pack(
        self, weight: torch.Tensor, group_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        max_abs = weight.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
        scales = max_abs / 127.0
        qweight = torch.clamp(torch.round(weight.float() / scales), -127, 127).to(torch.int8)
        return qweight, scales.to(weight.dtype), weight.shape[1]

    def dequantize(
        self, qweight: torch.Tensor, scales: torch.Tensor, out_features: int, in_features: int, group_size: int, target_dtype: torch.dtype
    ) -> torch.Tensor:
        return qweight.to(target_dtype) * scales.to(target_dtype)


class Int4PackedStrategy:
    bits = 4

    def pack(
        self, weight: torch.Tensor, group_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        out_features, in_features = weight.shape
        if in_features % 2 != 0:
            raise ValueError("in_features must be even for packed INT4")
        resolved_group = min(group_size, in_features)
        if in_features % resolved_group != 0:
            resolved_group = in_features
        grouped = weight.float().view(out_features, -1, resolved_group)
        max_abs = grouped.abs().amax(dim=2, keepdim=True).clamp_min(1e-8)
        scales = max_abs / 7.0
        quantized = torch.clamp(torch.round(grouped / scales), -8, 7).to(torch.int8)
        unsigned = (quantized + 8).to(torch.uint8).view(out_features, in_features)
        packed = (unsigned[:, 0::2] & 0x0F) | ((unsigned[:, 1::2] & 0x0F) << 4)
        return packed, scales.to(weight.dtype), resolved_group

    def dequantize(
        self, qweight: torch.Tensor, scales: torch.Tensor, out_features: int, in_features: int, group_size: int, target_dtype: torch.dtype
    ) -> torch.Tensor:
        unpacked = torch.empty(
            (out_features, in_features // 2, 2),
            device=qweight.device,
            dtype=target_dtype,
        )
        unpacked[..., 0] = (qweight & 0x0F).to(target_dtype) - 8.0
        unpacked[..., 1] = (qweight >> 4).to(target_dtype) - 8.0
        return (
            unpacked.view(out_features, -1, group_size) * scales.to(target_dtype)
        ).view(out_features, in_features)


QUANTIZER_REGISTRY: dict[int, QuantizationStrategy] = {
    8: Int8Strategy(),
    4: Int4PackedStrategy(),
}


class QuantizedLinear(nn.Module):
    """Drop-in ``nn.Linear`` replacement backed by a ``QuantizationStrategy``."""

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
        if bits not in QUANTIZER_REGISTRY:
            raise ValueError(f"unsupported quantization bits '{bits}'; supported: {tuple(QUANTIZER_REGISTRY)}")
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.strategy = QUANTIZER_REGISTRY[bits]
        self.group_size = min(group_size, in_features) if bits == 4 else in_features
        if bits == 4 and in_features % self.group_size != 0:
            self.group_size = in_features
        self.compute_dtype = dtype

        if bits == 8:
            self.register_buffer("qweight", torch.empty((out_features, in_features), dtype=torch.int8))
            self.register_buffer("scales", torch.empty((out_features, 1), dtype=dtype))
        else:
            if in_features % 2 != 0:
                raise ValueError("in_features must be even for packed INT4")
            num_groups = in_features // self.group_size
            self.register_buffer("qweight", torch.empty((out_features, in_features // 2), dtype=torch.uint8))
            self.register_buffer("scales", torch.empty((out_features, num_groups, 1), dtype=dtype))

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
        if bits not in QUANTIZER_REGISTRY:
            raise ValueError(f"unsupported quantization bits '{bits}'")
        weight = linear.weight.detach()
        dtype = weight.dtype if weight.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16
        qweight, scales, resolved_group = QUANTIZER_REGISTRY[bits].pack(weight.to(dtype), group_size)
        layer = cls(
            linear.in_features,
            linear.out_features,
            bits=bits,
            group_size=resolved_group,
            has_bias=linear.bias is not None,
            dtype=dtype,
        ).to(weight.device)
        layer.qweight.copy_(qweight)
        layer.scales.copy_(scales)
        if linear.bias is not None and layer.bias is not None:
            layer.bias.copy_(linear.bias.detach().to(layer.bias.dtype))
        return layer

    def dequantize_weight(self, target_dtype: torch.dtype) -> torch.Tensor:
        return self.strategy.dequantize(
            self.qweight,
            self.scales,
            self.out_features,
            self.in_features,
            self.group_size,
            target_dtype,
        )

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
    """Replace decoder block nn.Linear layers with QuantizedLinear."""
    if bits not in QUANTIZER_REGISTRY:
        raise ValueError(f"unsupported quantization bits '{bits}'")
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

"""Gated feed-forward network with OCP activation registry (SwiGLU / GeGLU)."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F

ACTIVATION_REGISTRY: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "silu": F.silu,
    "gelu_pytorch_tanh": lambda x: F.gelu(x, approximate="tanh"),
    "gelu": F.gelu,
}


class SwiGLU(nn.Module):
    """Two-branch gated MLP: down_proj(act(gate_proj(x)) * up_proj(x))."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        bias: bool = False,
        hidden_act: str = "silu",
    ) -> None:
        super().__init__()
        if hidden_act not in ACTIVATION_REGISTRY:
            raise ValueError(
                f"unsupported hidden_act '{hidden_act}'; supported: {', '.join(ACTIVATION_REGISTRY)}"
            )
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)
        self.hidden_act = hidden_act
        self._act_fn = ACTIVATION_REGISTRY[hidden_act]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self._act_fn(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))

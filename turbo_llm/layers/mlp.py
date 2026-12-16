"""SwiGLU feed-forward network used by Qwen2."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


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
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)
        self.hidden_act = hidden_act

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gated = self.gate_proj(hidden_states)
        if self.hidden_act == "gelu_pytorch_tanh":
            activated = F.gelu(gated, approximate="tanh")
        elif self.hidden_act == "gelu":
            activated = F.gelu(gated)
        else:
            activated = F.silu(gated)
        return self.down_proj(activated * self.up_proj(hidden_states))

"""Grouped-query causal self-attention for Qwen-shaped head tensors."""

from __future__ import annotations

import torch
from torch import nn

from turbo_llm.cuda_ext import load_cuda_extension


def repeat_kv(hidden_states: torch.Tensor, repeats: int) -> torch.Tensor:
    """Repeat KV heads into query-head groups: (B, Hkv, S, D) -> (B, Hq, S, D)."""
    if hidden_states.ndim != 4:
        raise ValueError("KV tensor must have shape (batch, heads, sequence, head_dim)")
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    if repeats == 1:
        return hidden_states
    batch, kv_heads, sequence, head_dim = hidden_states.shape
    expanded = hidden_states[:, :, None, :, :].expand(
        batch, kv_heads, repeats, sequence, head_dim
    )
    return expanded.reshape(batch, kv_heads * repeats, sequence, head_dim)


class GroupedQueryAttention(nn.Module):
    """Causal attention over projected Q/K/V tensors.

    Inputs use ``(batch, heads, sequence, head_dim)``. Query heads are
    grouped evenly over key/value heads, as in grouped-query attention.
    """

    def __init__(
        self,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        *,
        dropout: float = 0.0,
        backend: str = "eager",
    ) -> None:
        super().__init__()
        if min(num_attention_heads, num_key_value_heads, head_dim) <= 0:
            raise ValueError("head counts and head_dim must be positive")
        if num_attention_heads % num_key_value_heads:
            raise ValueError("query head count must be divisible by KV head count")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if backend not in {"eager", "sdpa"}:
            raise ValueError("backend must be 'eager' or 'sdpa'")
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.num_key_value_groups = num_attention_heads // num_key_value_heads
        self.dropout = dropout
        self.backend = backend

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
            raise ValueError("Q, K, and V must each have shape (batch, heads, sequence, head_dim)")
        batch, query_heads, query_length, dim = query.shape
        key_batch, kv_heads, key_length, key_dim = key.shape
        if (key_batch, kv_heads, key_dim) != (
            batch, self.num_key_value_heads, self.head_dim
        ):
            raise ValueError("K shape does not match configured batch, KV heads, or head_dim")
        if value.shape != key.shape:
            raise ValueError("K and V must have the same shape")
        if (query_heads, dim) != (self.num_attention_heads, self.head_dim):
            raise ValueError("Q shape does not match configured query heads or head_dim")
        if query_length > key_length:
            raise ValueError("query length cannot exceed key/value length")

        # Supports a full prompt (Q and K same length) and incremental decoding
        # where Q is the final token and K/V contain the complete cache.
        query_positions = torch.arange(
            key_length - query_length, key_length, device=query.device
        )
        key_positions = torch.arange(key_length, device=query.device)
        causal_mask = key_positions[None, :] <= query_positions[:, None]
        causal_mask = causal_mask[None, None, :, :]
        if attention_mask is not None and attention_mask.ndim == 2:
            if attention_mask.shape != (batch, key_length):
                raise ValueError("2D attention_mask must have shape (batch, key_length)")
            key_is_valid = attention_mask[:, None, None, :].bool()
            query_positions = torch.arange(
                key_length - query_length, key_length, device=query.device
            )
            self_positions = key_positions[None, :] == query_positions[:, None]
            # Padding-query rows still need one finite softmax entry. Their
            # outputs are ignored by later valid queries through key_is_valid.
            causal_mask = causal_mask & (key_is_valid | self_positions[None, None, :, :])
            attention_mask = None

        if self.backend == "sdpa":
            sdpa_mask: torch.Tensor = causal_mask
            if attention_mask is not None:
                additive_causal = torch.zeros_like(causal_mask, dtype=query.dtype)
                additive_causal = additive_causal.masked_fill(~causal_mask, float("-inf"))
                sdpa_mask = additive_causal + attention_mask
            output = torch.nn.functional.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=sdpa_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
                enable_gqa=True,
            )
            return output.transpose(1, 2).contiguous()

        key = repeat_kv(key, self.num_key_value_groups)
        value = repeat_kv(value, self.num_key_value_groups)
        scores = torch.matmul(query, key.transpose(-2, -1)) / (self.head_dim**0.5)
        scores = scores.masked_fill(~causal_mask, float("-inf"))
        if attention_mask is not None:
            scores = scores + attention_mask

        probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        probabilities = nn.functional.dropout(
            probabilities, p=self.dropout, training=self.training
        )
        return torch.matmul(probabilities, value).transpose(1, 2).contiguous()


def paged_attention(
    query: torch.Tensor,
    key_blocks: torch.Tensor,
    value_blocks: torch.Tensor,
    block_table: list[list[int]],
    seq_lengths: list[int],
    current_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Zero-gather online-softmax attention directly over non-contiguous KV pages.

    ``query`` has shape ``(batch, Hq, 1, D)``; ``key_blocks`` and ``value_blocks``
    have shape ``(num_blocks, Hkv, block_size, D)``. Optional ``current_kv`` holds
    the uncached current decode token ``(batch, Hkv, 1, D)``. Returns ``(batch, 1, Hq, D)``.
    """
    if query.ndim != 4 or query.shape[2] != 1:
        raise ValueError("query must have shape (batch, Hq, 1, D)")
    if query.is_cuda and query.dtype == torch.float16 and block_table:
        ext = load_cuda_extension()
        if ext is not None:
            max_blocks = max(len(row) for row in block_table)
            padded_table = [row + [0] * (max_blocks - len(row)) for row in block_table]
            table_t = torch.tensor(padded_table, dtype=torch.int32, device=query.device)
            lengths_t = torch.tensor(seq_lengths, dtype=torch.int32, device=query.device)
            ck = current_kv[0] if current_kv is not None else None
            cv = current_kv[1] if current_kv is not None else None
            return ext.paged_attention(
                query, key_blocks, value_blocks, table_t, lengths_t, ck, cv
            )

    batch, num_q_heads, _, head_dim = query.shape
    num_kv_heads = key_blocks.shape[1]
    block_size = key_blocks.shape[2]
    if num_q_heads % num_kv_heads:
        raise ValueError("query head count must be divisible by KV head count")
    groups = num_q_heads // num_kv_heads
    scale = head_dim ** -0.5

    outputs = []
    for b in range(batch):
        q_b = query[b : b + 1].float()
        total = seq_lengths[b]
        running_max = torch.full((1, num_q_heads, 1, 1), float("-inf"), device=query.device, dtype=torch.float32)
        running_sum = torch.zeros((1, num_q_heads, 1, 1), device=query.device, dtype=torch.float32)
        acc = torch.zeros((1, num_q_heads, 1, head_dim), device=query.device, dtype=torch.float32)

        def _accumulate(k_chunk: torch.Tensor, v_chunk: torch.Tensor) -> None:
            nonlocal running_max, running_sum, acc
            k_rep = repeat_kv(k_chunk, groups).float()
            v_rep = repeat_kv(v_chunk, groups).float()
            scores = torch.matmul(q_b, k_rep.transpose(-2, -1)) * scale
            block_max = scores.amax(dim=-1, keepdim=True)
            new_max = torch.maximum(running_max, block_max)
            exp_prev = torch.exp(running_max - new_max)
            exp_cur = torch.exp(scores - new_max)
            running_sum = running_sum * exp_prev + exp_cur.sum(dim=-1, keepdim=True)
            acc = acc * exp_prev + torch.matmul(exp_cur, v_rep)
            running_max = new_max

        for block_idx, phys_block in enumerate(block_table[b]):
            remaining = total - block_idx * block_size
            if remaining <= 0:
                break
            valid = min(block_size, remaining)
            _accumulate(
                key_blocks[phys_block : phys_block + 1, :, :valid, :],
                value_blocks[phys_block : phys_block + 1, :, :valid, :],
            )

        if current_kv is not None:
            _accumulate(current_kv[0][b : b + 1], current_kv[1][b : b + 1])

        outputs.append((acc / running_sum.clamp_min(1e-12)).to(query.dtype).transpose(1, 2))

    return torch.cat(outputs, dim=0).contiguous()

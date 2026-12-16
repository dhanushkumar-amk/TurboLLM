"""KV cache utilities: estimates and a safe paged block allocator."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


def estimate_kv_cache_bytes(
    *,
    num_layers: int,
    batch_size: int,
    num_key_value_heads: int,
    sequence_length: int,
    head_dim: int,
    dtype: torch.dtype,
) -> int:
    """Estimate K+V storage; excludes allocator and tensor metadata overhead."""
    dimensions = (num_layers, batch_size, num_key_value_heads, sequence_length, head_dim)
    if any(size <= 0 for size in dimensions):
        raise ValueError("all cache dimensions must be positive")
    element_size = torch.empty((), dtype=dtype).element_size()
    return 2 * num_layers * batch_size * num_key_value_heads * sequence_length * head_dim * element_size


@dataclass
class MemoryBudget:
    """Track cache reservations against a configured byte limit."""

    max_bytes: int
    reservations: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.max_bytes <= 0:
            raise ValueError("max_bytes must be positive")

    @property
    def used_bytes(self) -> int:
        return sum(self.reservations.values())

    @property
    def available_bytes(self) -> int:
        return self.max_bytes - self.used_bytes

    def reserve(self, request_id: str, size_bytes: int) -> None:
        if request_id in self.reservations:
            raise ValueError(f"reservation already exists: {request_id}")
        if size_bytes <= 0:
            raise ValueError("size_bytes must be positive")
        if size_bytes > self.available_bytes:
            raise MemoryError("KV cache memory budget exceeded")
        self.reservations[request_id] = size_bytes

    def release(self, request_id: str) -> None:
        self.reservations.pop(request_id, None)


@dataclass
class PagedKVCache:
    """Fixed-size KV pages with per-request block tables and explicit release.

    Tensor layout is ``(layers, K_or_V, blocks, kv_heads, block_size, head_dim)``.
    This simple educational implementation gathers a request's pages to a
    contiguous sequence when read; production engines use fused paged kernels.
    """

    num_layers: int
    num_blocks: int
    num_key_value_heads: int
    block_size: int
    head_dim: int
    device: torch.device | str = "cpu"
    dtype: torch.dtype = torch.float16
    enable_prefix_cache: bool = False
    free_blocks: list[int] = field(init=False)
    request_blocks: dict[str, list[int]] = field(init=False, default_factory=dict)
    lengths: dict[str, int] = field(init=False, default_factory=dict)
    block_refcounts: dict[int, int] = field(init=False, default_factory=dict)
    prefix_index: dict[tuple[int, tuple[int, ...]], int] = field(init=False, default_factory=dict)
    block_to_prefix_key: dict[int, tuple[int, tuple[int, ...]]] = field(init=False, default_factory=dict)
    evictable_blocks: list[int] = field(init=False, default_factory=list)
    storage: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        if min(self.num_layers, self.num_blocks, self.num_key_value_heads,
               self.block_size, self.head_dim) <= 0:
            raise ValueError("cache dimensions must be positive")
        self.storage = torch.empty(
            self.num_layers, 2, self.num_blocks, self.num_key_value_heads,
            self.block_size, self.head_dim, device=self.device, dtype=self.dtype,
        )
        self.free_blocks = list(range(self.num_blocks - 1, -1, -1))

    @property
    def free_count(self) -> int:
        return len(self.free_blocks) + len(self.evictable_blocks)

    def _allocate_block(self) -> int:
        if self.free_blocks:
            block = self.free_blocks.pop()
        elif self.evictable_blocks:
            block = self.evictable_blocks.pop(0)
            old_key = self.block_to_prefix_key.pop(block, None)
            if old_key is not None:
                self.prefix_index.pop(old_key, None)
        else:
            raise MemoryError("paged KV cache is full")
        self.block_refcounts[block] = 1
        return block

    def create_request(self, request_id: str) -> None:
        if request_id in self.request_blocks:
            raise ValueError(f"request already exists: {request_id}")
        self.request_blocks[request_id] = []
        self.lengths[request_id] = 0

    def create_request_from_prefix(self, request_id: str, token_ids: list[int]) -> int:
        """Reuse full cached prefix blocks for ``token_ids``; leaves >=1 suffix token."""
        self.create_request(request_id)
        if not self.enable_prefix_cache or len(token_ids) <= self.block_size:
            return 0
        # Leave at least one suffix token so prefill still computes next-token logits.
        max_match_tokens = len(token_ids) - 1
        num_full_blocks = max_match_tokens // self.block_size
        prev_block = -1
        matched = 0
        for idx in range(num_full_blocks):
            start = idx * self.block_size
            chunk = tuple(token_ids[start : start + self.block_size])
            key = (prev_block, chunk)
            block = self.prefix_index.get(key)
            if block is None:
                break
            if block in self.evictable_blocks:
                self.evictable_blocks.remove(block)
            self.block_refcounts[block] = self.block_refcounts.get(block, 0) + 1
            self.request_blocks[request_id].append(block)
            prev_block = block
            matched += self.block_size
        self.lengths[request_id] = matched
        return matched

    def register_prefix_blocks(self, request_id: str, token_ids: list[int]) -> None:
        """Index any newly completed full blocks of ``request_id`` into the prefix cache."""
        if not self.enable_prefix_cache or request_id not in self.request_blocks:
            return
        blocks = self.request_blocks[request_id]
        usable_blocks = min(len(blocks), len(token_ids) // self.block_size)
        prev_block = -1
        for idx in range(usable_blocks):
            block = blocks[idx]
            start = idx * self.block_size
            chunk = tuple(token_ids[start : start + self.block_size])
            key = (prev_block, chunk)
            if key not in self.prefix_index and block not in self.block_to_prefix_key:
                self.prefix_index[key] = block
                self.block_to_prefix_key[block] = key
            prev_block = block

    def append(self, request_id: str, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Append one token across all layers; K/V shape is (L, Hkv, D)."""
        if request_id not in self.request_blocks:
            raise KeyError(f"unknown request: {request_id}")
        expected = (self.num_layers, self.num_key_value_heads, self.head_dim)
        if keys.shape != expected or values.shape != expected:
            raise ValueError(f"each token's K/V must have shape {expected}")
        offset = self.lengths[request_id]
        page_offset = offset % self.block_size
        if page_offset == 0:
            block = self._allocate_block()
            self.request_blocks[request_id].append(block)
        block = self.request_blocks[request_id][-1]
        self.storage[:, 0, block, :, page_offset, :].copy_(keys)
        self.storage[:, 1, block, :, page_offset, :].copy_(values)
        self.lengths[request_id] = offset + 1

    def append_sequence(self, request_id: str, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Append a sequence of tokens across all layers; K/V shape is (L, Hkv, S, D)."""
        if keys.ndim != 4 or values.shape != keys.shape:
            raise ValueError("sequence K/V must have shape (L, Hkv, S, D)")
        for pos in range(keys.shape[2]):
            self.append(request_id, keys[:, :, pos, :], values[:, :, pos, :])

    def read(self, request_id: str) -> tuple[torch.Tensor, torch.Tensor]:
        if request_id not in self.request_blocks:
            raise KeyError(f"unknown request: {request_id}")
        length = self.lengths[request_id]
        if not length:
            empty = self.storage.new_empty(self.num_layers, self.num_key_value_heads, 0, self.head_dim)
            return empty, empty.clone()
        blocks = self.request_blocks[request_id]
        k = self.storage[:, 0, blocks].permute(0, 2, 1, 3, 4).reshape(
            self.num_layers, self.num_key_value_heads, -1, self.head_dim
        )[:, :, :length]
        v = self.storage[:, 1, blocks].permute(0, 2, 1, 3, 4).reshape(
            self.num_layers, self.num_key_value_heads, -1, self.head_dim
        )[:, :, :length]
        return k, v

    def release(self, request_id: str) -> None:
        if request_id not in self.request_blocks:
            return
        blocks = self.request_blocks.pop(request_id)
        del self.lengths[request_id]
        for block in blocks:
            refs = self.block_refcounts.get(block, 1) - 1
            if refs > 0:
                self.block_refcounts[block] = refs
            else:
                self.block_refcounts.pop(block, None)
                # Keep unreferenced prefix blocks in LRU evictable_blocks so future prompts can reuse them.
                if self.enable_prefix_cache and block in self.block_to_prefix_key:
                    self.evictable_blocks.append(block)
                else:
                    self.free_blocks.append(block)

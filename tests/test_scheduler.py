from __future__ import annotations

import asyncio
import time
import unittest

import torch

from turbo_llm.cache import PagedKVCache
from turbo_llm.scheduler import ContinuousBatchScheduler


class SlowTinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.config = type("Config", (), {"max_position_embeddings": 32})()
        self.max_batch_seen = 0

    def forward(self, input_ids, past_key_values=None, attention_mask=None, position_ids=None):
        self.max_batch_seen = max(self.max_batch_seen, input_ids.shape[0])
        time.sleep(0.04)
        logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 5)
        logits[..., 2] = 1
        current = input_ids.float().unsqueeze(1).unsqueeze(-1)
        if past_key_values is not None:
            current = torch.cat((past_key_values[0][0], current), dim=2)
        return type("Output", (), {
            "logits": logits,
            "past_key_values": ((current, current.clone()),),
        })()


class SchedulerTests(unittest.TestCase):
    def test_new_request_joins_live_decode_batch(self):
        async def run():
            model = SlowTinyModel()
            scheduler = ContinuousBatchScheduler(
                model, max_batch_size=4, queue_limit=4, batch_window_seconds=0.001
            )
            first = asyncio.create_task(scheduler.submit(
                torch.tensor([[1, 2]]), max_new_tokens=3, eos_token_id=None
            ))
            await asyncio.sleep(0.015)
            second = asyncio.create_task(scheduler.submit(
                torch.tensor([[1, 2, 3]]), max_new_tokens=3, eos_token_id=None
            ))
            result_a, result_b = await asyncio.gather(first, second)
            self.assertEqual(result_a.shape[1], 5)
            self.assertEqual(result_b.shape[1], 6)
            self.assertEqual(model.max_batch_seen, 2)
            self.assertEqual(scheduler.requests_completed, 2)

        asyncio.run(run())

    def test_streaming_requests_share_live_decode_batch(self):
        async def collect(stream):
            tokens = []
            async for token_id in stream:
                tokens.append(token_id)
            return tokens

        async def run():
            model = SlowTinyModel()
            scheduler = ContinuousBatchScheduler(
                model, max_batch_size=4, queue_limit=4, batch_window_seconds=0.001
            )
            first = asyncio.create_task(collect(scheduler.submit_stream(
                torch.tensor([[1, 2]]), max_new_tokens=3, eos_token_id=None
            )))
            await asyncio.sleep(0.015)
            second = asyncio.create_task(collect(scheduler.submit_stream(
                torch.tensor([[1, 2, 3]]), max_new_tokens=3, eos_token_id=None
            )))
            tokens_a, tokens_b = await asyncio.gather(first, second)
            self.assertEqual(tokens_a, [2, 2, 2])
            self.assertEqual(tokens_b, [2, 2, 2])
            self.assertEqual(model.max_batch_seen, 2)
            self.assertEqual(scheduler.requests_completed, 2)

        asyncio.run(run())

    def test_stream_cancellation_stops_scheduler_job(self):
        async def run():
            model = SlowTinyModel()
            scheduler = ContinuousBatchScheduler(
                model, max_batch_size=4, queue_limit=4, batch_window_seconds=0.001
            )
            stream = scheduler.submit_stream(
                torch.tensor([[1, 2]]), max_new_tokens=6, eos_token_id=None
            )
            first_token = await anext(stream)
            self.assertEqual(first_token, 2)
            await stream.aclose()
            self.assertEqual(scheduler.requests_cancelled, 1)

        asyncio.run(run())

    def test_paged_kv_cache_allocates_and_releases_blocks(self):
        async def run():
            model = SlowTinyModel()
            cache = PagedKVCache(
                num_layers=1,
                num_blocks=16,
                num_key_value_heads=1,
                block_size=2,
                head_dim=1,
                device="cpu",
                dtype=torch.float32,
            )
            scheduler = ContinuousBatchScheduler(
                model,
                max_batch_size=4,
                queue_limit=4,
                batch_window_seconds=0.001,
                paged_cache=cache,
            )
            a = asyncio.create_task(scheduler.submit(
                torch.tensor([[1, 2, 3]]), max_new_tokens=3, eos_token_id=None
            ))
            b = asyncio.create_task(scheduler.submit(
                torch.tensor([[1, 2]]), max_new_tokens=3, eos_token_id=None
            ))
            res_a, res_b = await asyncio.gather(a, b)
            self.assertEqual(res_a.shape[1], 6)
            self.assertEqual(res_b.shape[1], 5)
            self.assertEqual(cache.free_count, 16)
            self.assertEqual(cache.request_blocks, {})

            stream = scheduler.submit_stream(
                torch.tensor([[1, 2, 3]]), max_new_tokens=5, eos_token_id=None
            )
            _ = await anext(stream)
            self.assertLess(cache.free_count, 16)
            await stream.aclose()
            self.assertEqual(cache.free_count, 16)

        asyncio.run(run())

    def test_prefix_kv_cache_skips_shared_prompt_prefill(self):
        class TrackingTinyModel(SlowTinyModel):
            def __init__(self):
                super().__init__()
                self.forward_seq_lengths = []

            def forward(self, input_ids, past_key_values=None, attention_mask=None, position_ids=None):
                self.forward_seq_lengths.append(input_ids.shape[1])
                return super().forward(input_ids, past_key_values, attention_mask, position_ids)

        async def run():
            model = TrackingTinyModel()
            cache = PagedKVCache(
                num_layers=1,
                num_blocks=8,
                num_key_value_heads=1,
                block_size=2,
                head_dim=1,
                device="cpu",
                dtype=torch.float32,
                enable_prefix_cache=True,
            )
            scheduler = ContinuousBatchScheduler(
                model,
                max_batch_size=4,
                queue_limit=4,
                batch_window_seconds=0.001,
                paged_cache=cache,
            )
            res_a = await scheduler.submit(
                torch.tensor([[10, 20, 30, 40, 50]]), max_new_tokens=2, eos_token_id=None
            )
            self.assertEqual(res_a.shape[1], 7)
            self.assertEqual(model.forward_seq_lengths[0], 5)

            model.forward_seq_lengths.clear()
            res_b = await scheduler.submit(
                torch.tensor([[10, 20, 30, 40, 99]]), max_new_tokens=2, eos_token_id=None
            )
            self.assertEqual(res_b.shape[1], 7)
            # 4 prefix tokens reused from PagedKVCache; only 1 suffix token prefilled!
            self.assertEqual(model.forward_seq_lengths, [1, 1])
            self.assertEqual(cache.free_count, 8)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()

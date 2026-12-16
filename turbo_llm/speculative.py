"""Lossless speculative decoding pairing a fast draft model with a target model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from turbo_llm.generation import DEFAULT_EOS_TOKEN_IDS
from turbo_llm.sampling import sample_next_token


@dataclass
class SpeculativeResult:
    sequences: torch.Tensor
    prompt_tokens: int
    generated_tokens: int
    accepted_draft_tokens: int
    total_draft_tokens: int
    target_forward_calls: int


def _trim_cache(
    past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    keep_len: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    return tuple(
        (k[:, :, :keep_len, :].contiguous(), v[:, :, :keep_len, :].contiguous())
        for k, v in past_key_values
    )


def _is_eos(token_id: int, eos_token_id: int | Sequence[int] | None) -> bool:
    if eos_token_id is None:
        return False
    eos_set = (eos_token_id,) if isinstance(eos_token_id, int) else tuple(eos_token_id)
    return token_id in eos_set


@torch.inference_mode()
def speculative_generate(
    target_model,
    draft_model,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    gamma: int = 4,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    eos_token_id: int | Sequence[int] | None = DEFAULT_EOS_TOKEN_IDS,
    seed: int | None = None,
) -> SpeculativeResult:
    """Draft ``gamma`` tokens and verify them in one batched target forward pass."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must have shape (1, sequence)")
    if max_new_tokens <= 0 or gamma <= 0:
        raise ValueError("max_new_tokens and gamma must be positive")

    generator = torch.Generator(device=input_ids.device).manual_seed(seed) if seed is not None else None
    sequence = input_ids
    prompt_tokens = int(input_ids.shape[1])
    accepted_draft = 0
    total_draft = 0
    target_calls = 0

    target_out = target_model(sequence)
    target_calls += 1
    target_cache = target_out.past_key_values
    draft_out = draft_model(sequence)
    draft_cache = draft_out.past_key_values

    next_tok = sample_next_token(
        target_out.logits[:, -1, :],
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        generator=generator,
    )
    sequence = torch.cat((sequence, next_tok), dim=1)
    if _is_eos(int(next_tok[0, 0]), eos_token_id) or (sequence.shape[1] - prompt_tokens) >= max_new_tokens:
        return SpeculativeResult(
            sequences=sequence,
            prompt_tokens=prompt_tokens,
            generated_tokens=int(sequence.shape[1] - prompt_tokens),
            accepted_draft_tokens=accepted_draft,
            total_draft_tokens=total_draft,
            target_forward_calls=target_calls,
        )

    while (sequence.shape[1] - prompt_tokens) < max_new_tokens:
        remaining = max_new_tokens - (sequence.shape[1] - prompt_tokens)
        k = min(gamma, remaining)

        # Draft k candidate tokens autoregressively using the draft model's KV cache.
        draft_tokens: list[torch.Tensor] = []
        draft_probs: list[torch.Tensor] = []
        draft_input = sequence[:, -1:]
        cur_draft_cache = draft_cache
        for _ in range(k):
            d_out = draft_model(draft_input, past_key_values=cur_draft_cache)
            cur_draft_cache = d_out.past_key_values
            logits = d_out.logits[:, -1, :]
            if temperature <= 0.0:
                tok = logits.argmax(dim=-1, keepdim=True)
                probs = torch.zeros_like(logits).scatter_(1, tok, 1.0)
            else:
                scaled = logits.float() / temperature
                probs = torch.softmax(scaled, dim=-1)
                tok = torch.multinomial(probs, num_samples=1, generator=generator)
            draft_tokens.append(tok)
            draft_probs.append(probs)
            draft_input = tok

        total_draft += k
        draft_seq = torch.cat(draft_tokens, dim=1)
        # Verify all k draft tokens + the last accepted token in ONE target pass.
        verify_input = torch.cat((sequence[:, -1:], draft_seq), dim=1)
        t_out = target_model(verify_input, past_key_values=target_cache)
        target_calls += 1

        n_accepted = 0
        bonus_token: torch.Tensor | None = None
        hit_eos = False

        for i in range(k):
            t_logits = t_out.logits[:, i, :]
            cand = draft_tokens[i]
            cand_id = int(cand[0, 0])

            if temperature <= 0.0:
                target_tok = t_logits.argmax(dim=-1, keepdim=True)
                if int(target_tok[0, 0]) == cand_id:
                    n_accepted += 1
                    accepted_draft += 1
                    if _is_eos(cand_id, eos_token_id):
                        hit_eos = True
                        break
                else:
                    bonus_token = target_tok
                    break
            else:
                p_target = torch.softmax(t_logits.float() / temperature, dim=-1)
                p_draft = draft_probs[i].float()
                ratio = (p_target[0, cand_id] / p_draft[0, cand_id].clamp_min(1e-12)).clamp_max(1.0)
                u = torch.rand((), device=input_ids.device, generator=generator)
                if u <= ratio:
                    n_accepted += 1
                    accepted_draft += 1
                    if _is_eos(cand_id, eos_token_id):
                        hit_eos = True
                        break
                else:
                    residual = (p_target - p_draft).clamp_min(0.0)
                    residual_sum = residual.sum(dim=-1, keepdim=True)
                    dist = residual / residual_sum if residual_sum.item() > 0 else p_target
                    bonus_token = torch.multinomial(dist, num_samples=1, generator=generator)
                    break

        if n_accepted > 0:
            sequence = torch.cat((sequence, draft_seq[:, :n_accepted]), dim=1)

        if not hit_eos and (sequence.shape[1] - prompt_tokens) < max_new_tokens:
            if bonus_token is None and n_accepted == k:
                bonus_logits = t_out.logits[:, k, :]
                bonus_token = sample_next_token(
                    bonus_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    generator=generator,
                )
            if bonus_token is not None:
                sequence = torch.cat((sequence, bonus_token), dim=1)
                if _is_eos(int(bonus_token[0, 0]), eos_token_id):
                    hit_eos = True

        # Keep KV caches aligned to (sequence.shape[1] - 1) so next iteration feeds sequence[:, -1:].
        valid_kv_len = sequence.shape[1] - 1
        target_cache = _trim_cache(t_out.past_key_values, valid_kv_len)
        draft_cache = _trim_cache(cur_draft_cache, min(valid_kv_len, cur_draft_cache[0][0].shape[2]))
        if draft_cache[0][0].shape[2] < valid_kv_len:
            # Synchronize draft cache with the bonus token before the next draft round.
            sync_out = draft_model(sequence[:, -2:-1], past_key_values=draft_cache)
            draft_cache = sync_out.past_key_values

        if hit_eos:
            break

    return SpeculativeResult(
        sequences=sequence,
        prompt_tokens=prompt_tokens,
        generated_tokens=int(sequence.shape[1] - prompt_tokens),
        accepted_draft_tokens=accepted_draft,
        total_draft_tokens=total_draft,
        target_forward_calls=target_calls,
    )

"""Unified causal LM implementation supporting Qwen2/2.5, Qwen3, Llama, Mistral, Gemma/Gemma2, and Phi-3."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from turbo_llm.layers.decoder import DecoderLayer
from turbo_llm.layers.rms_norm import RMSNorm


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"

SUPPORTED_MODEL_TYPES = (
    "qwen2",
    "qwen3",
    "llama",
    "mistral",
    "gemma",
    "gemma2",
    "phi3",
)


@dataclass(frozen=True)
class ArchSpec:
    model_type: str
    head_dim: int
    rope_theta: float
    attention_bias: bool
    mlp_bias: bool
    hidden_act: str
    qk_norm: bool
    norm_unit_offset: bool
    embed_scale: float | None


def _extract_rope_theta(config) -> float:
    rope_params = getattr(config, "rope_parameters", None)
    if isinstance(rope_params, dict) and "rope_theta" in rope_params:
        return float(rope_params["rope_theta"])
    return float(getattr(config, "rope_theta", 10_000.0))


def _resolve_arch_spec(config) -> ArchSpec:
    model_type = str(getattr(config, "model_type", "qwen2")).lower()
    if model_type not in SUPPORTED_MODEL_TYPES:
        supported = ", ".join(SUPPORTED_MODEL_TYPES)
        raise ValueError(f"unsupported model_type '{model_type}'; supported: {supported}")

    hidden_size = int(config.hidden_size)
    num_heads = int(config.num_attention_heads)
    head_dim = int(getattr(config, "head_dim", hidden_size // num_heads))
    rope_theta = _extract_rope_theta(config)
    mlp_bias = bool(getattr(config, "mlp_bias", False))

    if model_type == "qwen2":
        return ArchSpec(
            model_type=model_type,
            head_dim=head_dim,
            rope_theta=rope_theta,
            attention_bias=bool(getattr(config, "attention_bias", True)),
            mlp_bias=mlp_bias,
            hidden_act=str(getattr(config, "hidden_act", "silu")),
            qk_norm=False,
            norm_unit_offset=False,
            embed_scale=None,
        )
    if model_type == "qwen3":
        return ArchSpec(
            model_type=model_type,
            head_dim=head_dim,
            rope_theta=rope_theta,
            attention_bias=bool(getattr(config, "attention_bias", False)),
            mlp_bias=mlp_bias,
            hidden_act=str(getattr(config, "hidden_act", "silu")),
            qk_norm=True,
            norm_unit_offset=False,
            embed_scale=None,
        )
    if model_type in ("gemma", "gemma2"):
        return ArchSpec(
            model_type=model_type,
            head_dim=head_dim,
            rope_theta=rope_theta,
            attention_bias=bool(getattr(config, "attention_bias", False)),
            mlp_bias=mlp_bias,
            hidden_act=str(getattr(config, "hidden_act", "gelu_pytorch_tanh")),
            qk_norm=False,
            norm_unit_offset=True,
            embed_scale=math.sqrt(hidden_size),
        )
    return ArchSpec(
        model_type=model_type,
        head_dim=head_dim,
        rope_theta=rope_theta,
        attention_bias=bool(getattr(config, "attention_bias", False)),
        mlp_bias=mlp_bias,
        hidden_act=str(getattr(config, "hidden_act", "silu")),
        qk_norm=False,
        norm_unit_offset=False,
        embed_scale=None,
    )


def _normalize_state_dict(
    state_dict: dict[str, torch.Tensor], config, spec: ArchSpec
) -> dict[str, torch.Tensor]:
    """Split fused projections (e.g. Phi-3 qkv_proj / gate_up_proj) into TurboLLM keys."""
    if spec.model_type != "phi3":
        return state_dict

    q_size = int(config.num_attention_heads) * spec.head_dim
    kv_heads = int(getattr(config, "num_key_value_heads", config.num_attention_heads))
    kv_size = kv_heads * spec.head_dim
    intermediate_size = int(config.intermediate_size)

    normalized: dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        if key.endswith(".self_attn.qkv_proj.weight"):
            prefix = key[: -len("qkv_proj.weight")]
            q, k, v = torch.split(tensor, [q_size, kv_size, kv_size], dim=0)
            normalized[f"{prefix}q_proj.weight"] = q
            normalized[f"{prefix}k_proj.weight"] = k
            normalized[f"{prefix}v_proj.weight"] = v
        elif key.endswith(".mlp.gate_up_proj.weight"):
            prefix = key[: -len("gate_up_proj.weight")]
            gate, up = torch.split(tensor, [intermediate_size, intermediate_size], dim=0)
            normalized[f"{prefix}gate_proj.weight"] = gate
            normalized[f"{prefix}up_proj.weight"] = up
        else:
            normalized[key] = tensor
    return normalized


@dataclass
class ModelOutput:
    logits: torch.Tensor
    past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...]


class CausalLMModel(nn.Module):
    """Generalized causal LM forward pass supporting Qwen2/2.5, Qwen3, Llama, Mistral, Gemma/Gemma2, and Phi-3."""

    def __init__(self, config, attention_backend: str = "eager") -> None:
        super().__init__()
        self.config = config
        self.spec = _resolve_arch_spec(config)
        num_kv_heads = int(getattr(config, "num_key_value_heads", config.num_attention_heads))
        rms_eps = float(getattr(config, "rms_norm_eps", 1e-6))

        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.model.layers = nn.ModuleList([
            DecoderLayer(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                num_attention_heads=config.num_attention_heads,
                num_key_value_heads=num_kv_heads,
                eps=rms_eps,
                rope_theta=self.spec.rope_theta,
                attention_bias=self.spec.attention_bias,
                attention_backend=attention_backend,
                head_dim=self.spec.head_dim,
                mlp_bias=self.spec.mlp_bias,
                hidden_act=self.spec.hidden_act,
                qk_norm=self.spec.qk_norm,
                norm_unit_offset=self.spec.norm_unit_offset,
            )
            for _ in range(config.num_hidden_layers)
        ])
        self.model.norm = RMSNorm(
            config.hidden_size, rms_eps, unit_offset=self.spec.norm_unit_offset
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        paged_kv: tuple[object, list[str]] | None = None,
    ) -> ModelOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence)")
        if paged_kv is not None and input_ids.shape[1] == 1:
            cache, request_ids = paged_kv
            block_table = [cache.request_blocks[rid] for rid in request_ids]
            seq_lengths = [cache.lengths[rid] for rid in request_ids]
            if position_ids is None:
                position_ids = torch.tensor(
                    [[length] for length in seq_lengths],
                    dtype=torch.long,
                    device=input_ids.device,
                )
            hidden_states = self.model.embed_tokens(input_ids)
            if self.spec.embed_scale is not None:
                hidden_states = hidden_states * self.spec.embed_scale
            next_cache = []
            for index, layer in enumerate(self.model.layers):
                layer_paged = (
                    cache.storage[index, 0],
                    cache.storage[index, 1],
                    block_table,
                    seq_lengths,
                )
                hidden_states, layer_cache = layer(
                    hidden_states, position_ids, None, None, paged_kv=layer_paged
                )
                next_cache.append(layer_cache)
            hidden_states = self.model.norm(hidden_states)
            logits = self.lm_head(hidden_states)
            return ModelOutput(logits=logits, past_key_values=tuple(next_cache))

        past_length = 0 if past_key_values is None else past_key_values[0][0].shape[2]
        if attention_mask is not None and attention_mask.shape != (
            input_ids.shape[0], past_length + input_ids.shape[1]
        ):
            raise ValueError("attention_mask must cover cached and current sequence positions")
        if position_ids is None:
            if attention_mask is not None and past_length == 0:
                position_ids = attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
            else:
                position_ids = torch.arange(
                    past_length, past_length + input_ids.shape[1], device=input_ids.device
                ).expand(input_ids.shape[0], -1)
        elif position_ids.shape != input_ids.shape:
            raise ValueError("position_ids must have the same shape as input_ids")
        hidden_states = self.model.embed_tokens(input_ids)
        if self.spec.embed_scale is not None:
            hidden_states = hidden_states * self.spec.embed_scale
        next_cache = []
        for index, layer in enumerate(self.model.layers):
            past = None if past_key_values is None else past_key_values[index]
            hidden_states, layer_cache = layer(
                hidden_states, position_ids, attention_mask, past
            )
            next_cache.append(layer_cache)
        hidden_states = self.model.norm(hidden_states)
        logits = self.lm_head(hidden_states)
        return ModelOutput(logits=logits, past_key_values=tuple(next_cache))

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = MODEL_ID,
        revision: str | None = None,
        *,
        dtype: torch.dtype = torch.float16,
        device: str | torch.device = "cuda",
        attention_backend: str = "eager",
    ) -> "CausalLMModel":
        from transformers import AutoConfig, AutoModelForCausalLM

        resolved_revision = revision if revision is not None else (
            MODEL_REVISION if model_id == MODEL_ID else None
        )
        config = AutoConfig.from_pretrained(model_id, revision=resolved_revision)
        reference = AutoModelForCausalLM.from_pretrained(
            model_id, revision=resolved_revision, dtype=dtype, low_cpu_mem_usage=True
        )
        model = cls(config, attention_backend=attention_backend).to(dtype=dtype)
        weights = _normalize_state_dict(reference.state_dict(), config, model.spec)
        incompatible = model.load_state_dict(weights, strict=False)
        unexpected = [key for key in incompatible.unexpected_keys if key != "lm_head.weight"]
        missing = [key for key in incompatible.missing_keys if key != "lm_head.weight"]
        if missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch; missing={missing}, unexpected={unexpected}")
        del reference
        return model.to(device).eval()


# Backwards-compatible alias for existing scripts and tests.
QwenModel = CausalLMModel

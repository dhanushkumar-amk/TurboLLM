"""Compare TurboLLM full-sequence logits with a Hugging Face reference checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from turbo_llm.model import MODEL_ID, MODEL_REVISION, CausalLMModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify TurboLLM logits against Hugging Face")
    parser.add_argument(
        "--model",
        default=MODEL_ID,
        help=f"Hugging Face model ID to verify (default: {MODEL_ID})",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # FP32 isolates implementation correctness from FP16 accumulation/order noise.
    dtype = torch.float32
    revision = MODEL_REVISION if args.model == MODEL_ID else None
    reference = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=revision,
        dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    ).to(device).eval()
    custom = CausalLMModel.from_pretrained(
        args.model, revision=revision, dtype=dtype, device=device
    )
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], device=device)
    with torch.inference_mode():
        expected = reference(input_ids).logits
        actual = custom(input_ids).logits
        pad_id = 0
        padded_ids = torch.cat((torch.full_like(input_ids[:, :1], pad_id), input_ids), dim=1)
        padded_mask = torch.cat((torch.zeros_like(input_ids[:, :1]), torch.ones_like(input_ids)), dim=1)
        padded_positions = padded_mask.long().cumsum(-1).sub(1).clamp_min(0)
        padded_actual = custom(
            padded_ids, attention_mask=padded_mask, position_ids=padded_positions
        ).logits[:, -input_ids.shape[1]:]
    difference = (actual.float() - expected.float()).abs()
    print(f"Model: {args.model} ({custom.spec.model_type})")
    print(f"Device: {device}; dtype: {dtype}")
    print(f"Logits shape: {tuple(actual.shape)}")
    print(f"Max absolute error: {difference.max().item():.8g}")
    print(f"Mean absolute error: {difference.mean().item():.8g}")
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(padded_actual, actual, rtol=2e-4, atol=2e-4)
    print("Full model logits match the Hugging Face reference within tolerance.")


if __name__ == "__main__":
    main()

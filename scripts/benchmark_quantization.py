"""Compare FP16, INT8, and packed INT4 weight VRAM and decode throughput on CUDA."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from turbo_llm.generation import generate
from turbo_llm.model import MODEL_ID, CausalLMModel
from turbo_llm.quantize import quantize_model


def measure_mode(model_id: str, mode: str, tokens: int, device: torch.device) -> dict:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = CausalLMModel.from_pretrained(model_id, dtype=dtype, device=device, attention_backend="sdpa")
    if mode in ("int8", "int4"):
        quantize_model(model, bits=8 if mode == "int8" else 4)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    model_mib = (param_bytes + buffer_bytes) / (1024 * 1024)

    prompt = torch.tensor([[151644, 872, 198, 3838, 374, 264, 5488, 13]], device=device)
    _ = generate(model, prompt, max_new_tokens=4, eos_token_id=None)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    res = generate(model, prompt, max_new_tokens=tokens, eos_token_id=None)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak_mib = (
        torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        if device.type == "cuda"
        else model_mib
    )
    del model
    return {
        "mode": mode,
        "model_mib": round(model_mib, 1),
        "peak_vram_mib": round(peak_mib, 1),
        "tok_per_sec": round(res.generated_tokens / elapsed, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FP16 vs INT8 vs INT4")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--tokens", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    for mode in ("fp16", "int8", "int4"):
        row = measure_mode(args.model, mode, args.tokens, device)
        print(
            f"{row['mode']:>4} | weights+buf={row['model_mib']:>6.1f} MiB | "
            f"peak_vram={row['peak_vram_mib']:>6.1f} MiB | {row['tok_per_sec']:>5.2f} tok/s"
        )


if __name__ == "__main__":
    main()

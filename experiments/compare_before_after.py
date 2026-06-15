# compare_before_after.py
#
# Run this AFTER you have produced a sliced model with run_slicegpt_qwen.py.
# It loads both the original and the sliced model and prints a side-by-side
# comparison of:
#   - Parameter count
#   - Hidden size
#   - Memory footprint (estimated from parameter count × dtype bytes)
#   - WikiText-2 perplexity
#   - A short generation sample so you can judge quality with your own eyes
#
# Usage:
#   python compare_before_after.py \
#       --original  Qwen/Qwen2.5-1.5B-Instruct \
#       --sliced    ./sliced_qwen2.5_1.5b \
#       --sparsity  0.25 \
#       --device    cuda:0
#
# Requirements:  same environment as run_slicegpt_qwen.py

import argparse
import logging
import math
import os
import sys

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, Qwen2ForCausalLM

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from qwen2_adapter import Qwen2ModelAdapter  # noqa: F401
from slicegpt import hf_utils, utils
from slicegpt.config import config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def estimate_memory_mb(model: torch.nn.Module, dtype: torch.dtype) -> float:
    bytes_per_param = {
        torch.float32: 4,
        torch.float16: 2,
        torch.bfloat16: 2,
    }.get(dtype, 2)
    return count_params(model) * bytes_per_param / 1024 / 1024


@torch.no_grad()
def compute_perplexity(model, tokenizer, device, n_samples=64, seq_len=512) -> float:
    """
    Quick WikiText-2 perplexity.  Uses a small subset for speed.
    """
    logging.info("Computing perplexity on WikiText-2 test split …")
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(dataset["text"])
    encodings = tokenizer(text, return_tensors="pt")

    model.eval()
    model.to(device)

    nlls = []
    total_tokens = 0
    stride = seq_len

    input_ids = encodings.input_ids[0]
    max_start = min(n_samples * stride, len(input_ids) - seq_len)

    for begin in range(0, max_start, stride):
        end = begin + seq_len
        chunk = input_ids[begin:end].unsqueeze(0).to(device)
        with torch.no_grad():
            loss = model(chunk, labels=chunk).loss
        nlls.append(loss.item() * chunk.numel())
        total_tokens += chunk.numel()

    ppl = math.exp(sum(nlls) / total_tokens)
    model.cpu()
    torch.cuda.empty_cache()
    return ppl


@torch.no_grad()
def generate_sample(model, tokenizer, device, prompt: str, max_new_tokens: int = 80) -> str:
    model.eval()
    model.to(device)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=1.0,
    )
    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    model.cpu()
    torch.cuda.empty_cache()
    return text


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=str, required=True,
                        help="HF model name of the original model, e.g. Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--sliced", type=str, required=True,
                        help="Path to the directory produced by run_slicegpt_qwen.py")
    parser.add_argument("--sparsity", type=float, default=0.25,
                        help="Sparsity used when slicing (needed to find the .pt file)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-ppl", action="store_true",
                        help="Skip perplexity evaluation (saves time)")
    parser.add_argument("--prompt", type=str,
                        default="Explain the theory of relativity in simple terms:")
    args = parser.parse_args()

    utils.configure_logging(log_to_console=True, log_to_file=False, level=logging.INFO)
    device = torch.device(args.device)
    config.device = device

    sep = "=" * 60

    # ── Load ORIGINAL model ───────────────────────────────────────────────
    logging.info(f"\n{sep}\nLoading ORIGINAL model: {args.original}\n{sep}")
    tokenizer = AutoTokenizer.from_pretrained(args.original, use_fast=True)
    orig_model = Qwen2ForCausalLM.from_pretrained(args.original, torch_dtype=torch.float16)

    orig_params      = count_params(orig_model)
    orig_hidden_size = orig_model.config.hidden_size
    orig_mem_mb      = estimate_memory_mb(orig_model, torch.float16)
    orig_num_layers  = orig_model.config.num_hidden_layers

    logging.info(
        f"Original — params: {orig_params:,}  |  hidden_size: {orig_hidden_size}"
        f"  |  layers: {orig_num_layers}  |  est. memory: {orig_mem_mb:.0f} MB"
    )

    if not args.no_ppl:
        orig_ppl = compute_perplexity(orig_model, tokenizer, device)
        logging.info(f"Original perplexity (WikiText-2): {orig_ppl:.4f}")
    else:
        orig_ppl = None

    orig_generation = generate_sample(orig_model, tokenizer, device, args.prompt)

    del orig_model
    torch.cuda.empty_cache()

    # ── Load SLICED model ─────────────────────────────────────────────────
    logging.info(f"\n{sep}\nLoading SLICED model from: {args.sliced}\n{sep}")

    sliced_adapter, sliced_tokenizer = hf_utils.load_sliced_model(
        args.original,
        args.sliced,
        sparsity=args.sparsity,
        round_interval=8,
    )
    sliced_model = sliced_adapter.model

    sliced_params      = count_params(sliced_model)
    sliced_hidden_size = sliced_model.config.hidden_size
    sliced_mem_mb      = estimate_memory_mb(sliced_model, torch.float16)
    sliced_num_layers  = sliced_model.config.num_hidden_layers

    logging.info(
        f"Sliced   — params: {sliced_params:,}  |  hidden_size: {sliced_hidden_size}"
        f"  |  layers: {sliced_num_layers}  |  est. memory: {sliced_mem_mb:.0f} MB"
    )

    if not args.no_ppl:
        sliced_ppl = compute_perplexity(sliced_model, sliced_tokenizer, device)
        logging.info(f"Sliced perplexity (WikiText-2): {sliced_ppl:.4f}")
    else:
        sliced_ppl = None

    sliced_generation = generate_sample(sliced_model, sliced_tokenizer, device, args.prompt)

    # ── Print comparison table ────────────────────────────────────────────
    param_reduction  = 100 * (1 - sliced_params / orig_params)
    mem_reduction    = 100 * (1 - sliced_mem_mb / orig_mem_mb)
    hidden_reduction = 100 * (1 - sliced_hidden_size / orig_hidden_size)

    print(f"\n{'=' * 60}")
    print("BEFORE vs AFTER SliceGPT")
    print(f"{'=' * 60}")
    print(f"{'Metric':<30} {'Original':>14} {'Sliced':>14} {'Change':>14}")
    print("-" * 60)
    print(f"{'Parameters':<30} {orig_params:>14,} {sliced_params:>14,} {f'-{param_reduction:.1f}%':>14}")
    print(f"{'Hidden size':<30} {orig_hidden_size:>14} {sliced_hidden_size:>14} {f'-{hidden_reduction:.1f}%':>14}")
    print(f"{'Est. memory (MB)':<30} {orig_mem_mb:>14.0f} {sliced_mem_mb:>14.0f} {f'-{mem_reduction:.1f}%':>14}")
    if orig_ppl and sliced_ppl:
        ppl_change = 100 * (sliced_ppl - orig_ppl) / orig_ppl
        print(f"{'WikiText-2 PPL':<30} {orig_ppl:>14.4f} {sliced_ppl:>14.4f} {f'+{ppl_change:.1f}%':>14}")
    print(f"{'=' * 60}")

    print(f"\nPrompt: {args.prompt}\n")
    print(f"[ORIGINAL OUTPUT]\n{orig_generation}\n")
    print(f"[SLICED OUTPUT]\n{sliced_generation}\n")


if __name__ == "__main__":
    main()

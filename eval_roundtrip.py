#!/usr/bin/env python3
"""
eval_roundtrip.py — Inference-level equivalence test for HF ↔ Megatron round-trip conversions.

Loads two HuggingFace model directories (original and after Megatron round-trip), runs the
same prompts through both, and compares logits. Catches weight errors that survive structural
checks but break generation (e.g. wrong QKV ordering, transposed projections, broken layernorm).

Usage:
    python eval_roundtrip.py --original /path/to/original --converted /path/to/converted
    python eval_roundtrip.py \\
        --original  /path/to/orig \\
        --converted /path/to/conv \\
        --prompts "Hello world" "The capital of France" \\
        --max-new-tokens 20 \\
        --atol 1e-2
"""

import argparse
import sys
import torch
from pathlib import Path

DEFAULT_PROMPTS = [
    "The quick brown fox jumps over the lazy dog.",
    "In the beginning was the word, and the word was",
    "Once upon a time in a land far away,",
    "The Pythagorean theorem states that",
    "def fibonacci(n):\n    ",
]


def load_model_and_tokenizer(model_dir: str, dtype=torch.float32):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"  Loading tokenizer from {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"  Loading model from {model_dir}")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=dtype,
        device_map="cpu",
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


@torch.no_grad()
def get_logits(model, tokenizer, prompts: list[str]) -> list[torch.Tensor]:
    """Return last-token logits for each prompt."""
    logits_list = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt")
        out = model(**inputs)
        logits_list.append(out.logits[0, -1, :].float())
    return logits_list


@torch.no_grad()
def get_generated_tokens(model, tokenizer, prompts: list[str], max_new_tokens: int) -> list[str]:
    results = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt")
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
        )
        generated = out[0, inputs["input_ids"].shape[1]:]
        results.append(tokenizer.decode(generated, skip_special_tokens=True))
    return results


def compare_logits(
    orig_logits: list[torch.Tensor],
    conv_logits: list[torch.Tensor],
    atol: float,
    prompts: list[str],
    vocab_trim: bool,
) -> tuple[bool, list[dict]]:
    all_pass = True
    stats = []
    for i, (o, c) in enumerate(zip(orig_logits, conv_logits)):
        if vocab_trim and c.shape[0] > o.shape[0]:
            c = c[: o.shape[0]]

        if o.shape != c.shape:
            stats.append({
                "prompt": prompts[i],
                "pass": False,
                "reason": f"shape mismatch {o.shape} vs {c.shape}",
            })
            all_pass = False
            continue

        diff = (o - c).abs()
        max_d = diff.max().item()
        mean_d = diff.mean().item()
        passed = max_d <= atol

        orig_top5 = o.topk(5).indices.tolist()
        conv_top5 = c.topk(5).indices.tolist()

        stats.append({
            "prompt": prompts[i],
            "pass": passed,
            "max_diff": max_d,
            "mean_diff": mean_d,
            "orig_top5": orig_top5,
            "conv_top5": conv_top5,
            "top1_match": orig_top5[0] == conv_top5[0],
        })
        if not passed:
            all_pass = False

    return all_pass, stats


def run_eval(
    original_dir: str,
    converted_dir: str,
    prompts: list[str],
    atol: float,
    max_new_tokens: int,
    vocab_trim: bool,
    dtype_str: str,
) -> bool:
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype_str]

    print("\n=== Loading original model ===")
    orig_model, orig_tok = load_model_and_tokenizer(original_dir, dtype)

    print("\n=== Loading converted model ===")
    conv_model, conv_tok = load_model_and_tokenizer(converted_dir, dtype)

    orig_vocab = orig_tok.vocab_size
    conv_vocab = conv_tok.vocab_size
    if orig_vocab != conv_vocab:
        print(f"\n[WARN] Tokenizer vocab size mismatch: original={orig_vocab}, converted={conv_vocab}")
    else:
        print(f"\n[OK] Tokenizer vocab size: {orig_vocab}")

    print(f"\n=== Running inference on {len(prompts)} prompts ===")
    orig_logits = get_logits(orig_model, orig_tok, prompts)
    conv_logits = get_logits(conv_model, conv_tok, prompts)

    logit_pass, stats = compare_logits(orig_logits, conv_logits, atol, prompts, vocab_trim)

    print(f"\n--- Logit comparison (atol={atol}) ---")
    for s in stats:
        status = "PASS" if s["pass"] else "FAIL"
        prompt_short = s["prompt"][:50].replace("\n", "\\n")
        if "reason" in s:
            print(f"  [{status}] '{prompt_short}' — {s['reason']}")
        else:
            top1 = "top1_match" if s["top1_match"] else "top1_DIFFER"
            print(
                f"  [{status}] '{prompt_short}' "
                f"max_diff={s['max_diff']:.3e}  mean_diff={s['mean_diff']:.3e}  {top1}"
            )
            if not s["top1_match"] or not s["pass"]:
                print(f"         orig top5={s['orig_top5']}  conv top5={s['conv_top5']}")

    gen_pass = True
    if max_new_tokens > 0:
        print(f"\n--- Generation comparison ({max_new_tokens} new tokens) ---")
        orig_gen = get_generated_tokens(orig_model, orig_tok, prompts, max_new_tokens)
        conv_gen = get_generated_tokens(conv_model, conv_tok, prompts, max_new_tokens)
        for prompt, og, cg in zip(prompts, orig_gen, conv_gen):
            match = og == cg
            status = "PASS" if match else "FAIL"
            prompt_short = prompt[:40].replace("\n", "\\n")
            print(f"  [{status}] '{prompt_short}'")
            if not match:
                gen_pass = False
                print(f"    orig: {repr(og[:120])}")
                print(f"    conv: {repr(cg[:120])}")

    overall = logit_pass and gen_pass
    print(f"\n{'='*50}")
    print(f"OVERALL: {'PASS' if overall else 'FAIL'}")
    print(f"  Logit comparison: {'PASS' if logit_pass else 'FAIL'}")
    if max_new_tokens > 0:
        print(f"  Generation comparison: {'PASS' if gen_pass else 'FAIL'}")
    print(f"{'='*50}\n")

    return overall


def main():
    parser = argparse.ArgumentParser(
        description="Inference-level equivalence test for HF model round-trip conversion.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--original",  required=True, help="Original HF model directory")
    parser.add_argument("--converted", required=True, help="Round-tripped HF model directory")
    parser.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPTS,
                        help="Test prompts (default: built-in set)")
    parser.add_argument("--atol",  type=float, default=1e-2,
                        help="Absolute tolerance for logit comparison (default: 1e-2)")
    parser.add_argument("--max-new-tokens", type=int, default=20,
                        help="Tokens to generate for text comparison (0 to skip, default: 20)")
    parser.add_argument("--vocab-trim", action="store_true",
                        help="Trim padded vocab dimension in logits before comparison")
    parser.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="fp32",
                        help="Dtype to load models in (default: fp32 for numeric precision)")
    args = parser.parse_args()

    ok = run_eval(
        args.original, args.converted, args.prompts,
        args.atol, args.max_new_tokens, args.vocab_trim, args.dtype,
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

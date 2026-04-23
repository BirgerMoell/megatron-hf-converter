#!/usr/bin/env python3
"""
compare_weights.py — Weight-level comparison between two HuggingFace model directories.

Handles safetensors and pytorch_model.bin (including sharded variants). Reports shape
mismatches, dtype differences, and numerical distance per tensor. Useful for validating
Megatron round-trip conversions.

Usage:
    python compare_weights.py --original /path/to/original --converted /path/to/converted
    python compare_weights.py --original /path/to/original --converted /path/to/converted --atol 1e-3
    python compare_weights.py --original /path/to/original --converted /path/to/converted --vocab-trim
"""

import argparse
import sys
from pathlib import Path


def load_state_dict(model_dir: Path) -> dict:
    """Load state dict from safetensors or pytorch_model.bin, merging shards."""
    import torch

    model_dir = Path(model_dir)

    # Prefer safetensors
    shards = sorted(model_dir.glob("*.safetensors"))
    if shards:
        from safetensors.torch import load_file
        state = {}
        for shard in shards:
            state.update(load_file(shard))
        return state

    # Fall back to sharded pytorch_model.bin, then single file
    shards = sorted(model_dir.glob("pytorch_model-*.bin"))
    if shards:
        state = {}
        for shard in shards:
            state.update(torch.load(shard, map_location="cpu"))
        return state

    single = model_dir / "pytorch_model.bin"
    if single.exists():
        return torch.load(single, map_location="cpu")

    raise FileNotFoundError(
        f"No model weights found in {model_dir}. "
        "Expected *.safetensors or pytorch_model*.bin files."
    )


def compare(original_dir: str, converted_dir: str, atol: float, rtol: float,
            vocab_trim: bool, verbose: bool) -> bool:
    import torch

    print(f"Loading original:  {original_dir}")
    orig = load_state_dict(Path(original_dir))
    print(f"Loading converted: {converted_dir}")
    conv = load_state_dict(Path(converted_dir))

    orig_keys = set(orig.keys())
    conv_keys = set(conv.keys())

    missing_in_conv = orig_keys - conv_keys
    extra_in_conv = conv_keys - orig_keys

    if missing_in_conv:
        print(f"\n[WARN] Keys in original but missing in converted ({len(missing_in_conv)}):")
        for k in sorted(missing_in_conv):
            print(f"  - {k}")

    if extra_in_conv:
        print(f"\n[WARN] Extra keys in converted not in original ({len(extra_in_conv)}):")
        for k in sorted(extra_in_conv):
            print(f"  + {k}")

    common_keys = orig_keys & conv_keys
    print(f"\nComparing {len(common_keys)} common tensors "
          f"(atol={atol}, rtol={rtol}, vocab_trim={vocab_trim})\n")

    failures = []
    warnings = []
    max_diffs = {}

    for key in sorted(common_keys):
        o = orig[key].float()
        c = conv[key].float()

        # Megatron pads vocab to a multiple of TP*8; trim before comparison.
        if vocab_trim and o.shape != c.shape:
            is_vocab = "embed_tokens" in key or "lm_head" in key
            if is_vocab and c.shape[0] > o.shape[0] and c.shape[1:] == o.shape[1:]:
                c = c[: o.shape[0]]
            elif is_vocab and c.shape[-1] > o.shape[-1] and c.shape[:-1] == o.shape[:-1]:
                c = c[..., : o.shape[-1]]

        if o.shape != c.shape:
            failures.append(f"SHAPE    {key}: {tuple(o.shape)} vs {tuple(c.shape)}")
            continue

        if orig[key].dtype != conv[key].dtype:
            warnings.append(
                f"DTYPE    {key}: {orig[key].dtype} vs {conv[key].dtype} (compared as fp32)"
            )

        diff = (o - c).abs()
        max_d = diff.max().item()
        mean_d = diff.mean().item()
        max_diffs[key] = max_d

        passed = torch.allclose(o, c, atol=atol, rtol=rtol)
        if not passed:
            failures.append(
                f"MISMATCH {key}: max_diff={max_d:.3e}  mean_diff={mean_d:.3e}  "
                f"shape={tuple(o.shape)}"
            )
        elif verbose:
            print(f"  OK  {key}  max_diff={max_d:.3e}")

    if warnings:
        print("Dtype warnings:")
        for w in warnings:
            print(f"  {w}")
        print()

    if failures:
        print(f"FAILED — {len(failures)} tensor(s) did not match:\n")
        for f in failures:
            print(f"  {f}")
    else:
        print(f"PASSED — all {len(common_keys)} common tensors match within tolerance.")

    if max_diffs:
        worst = sorted(max_diffs.items(), key=lambda x: -x[1])[:10]
        print(f"\nTop-10 max absolute differences:")
        for name, d in worst:
            print(f"  {d:.3e}  {name}")

    return len(failures) == 0 and not missing_in_conv and not extra_in_conv


def main():
    parser = argparse.ArgumentParser(
        description="Compare two HF model weight directories.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--original",  required=True, help="Path to original HF model directory")
    parser.add_argument("--converted", required=True, help="Path to round-tripped HF model directory")
    parser.add_argument("--atol",  type=float, default=1e-3,
                        help="Absolute tolerance for allclose (default: 1e-3)")
    parser.add_argument("--rtol",  type=float, default=1e-3,
                        help="Relative tolerance for allclose (default: 1e-3)")
    parser.add_argument("--vocab-trim", action="store_true",
                        help="Trim padded vocab dimension in embed_tokens/lm_head before comparison")
    parser.add_argument("--verbose", action="store_true",
                        help="Print OK lines for matching tensors too")
    args = parser.parse_args()

    ok = compare(args.original, args.converted, args.atol, args.rtol, args.vocab_trim, args.verbose)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

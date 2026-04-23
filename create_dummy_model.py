#!/usr/bin/env python3
"""
create_dummy_model.py — Create a random-weight HF model from a config and tokenizer.

Megatron-Bridge's export_ckpt() requires a full initialized model (not just a config)
as the architecture reference. This script creates one from a local config directory
and tokenizer, avoiding the need for internet access or downloading the full model.

Usage:
    python create_dummy_model.py <config_dir> <tokenizer_dir> <output_dir>

Arguments:
    config_dir    - Directory with config.json (and optionally generation_config.json)
    tokenizer_dir - HF tokenizer ID or local directory with tokenizer files
    output_dir    - Output directory (must not exist or must be empty)

Example:
    python create_dummy_model.py \\
        /configs/Qwen3-0.6B \\
        /tokenizers/Qwen3-0.6B \\
        /tmp/dummy-model
"""

import argparse
import sys
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a random-weight HF model for use as a Bridge architecture reference.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("config",    help="Config directory or HF model ID")
    parser.add_argument("tokenizer", help="Tokenizer directory or HF model ID")
    parser.add_argument("outdir",    help="Output directory (must not exist or be empty)")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    if outdir.exists() and any(outdir.iterdir()):
        print(f"ERROR: {outdir} is not empty, refusing to overwrite", file=sys.stderr)
        return 1

    print(f"Loading config from:    {args.config}")
    c = AutoConfig.from_pretrained(args.config)

    print(f"Loading tokenizer from: {args.tokenizer}")
    try:
        t = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    except Exception:
        try:
            t = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=False)
        except Exception as exc:
            print(
                f"ERROR: Could not load tokenizer from {args.tokenizer}.\n"
                f"  If it's a SentencePiece tokenizer, install: pip install sentencepiece\n"
                f"  Details: {exc}",
                file=sys.stderr,
            )
            return 1

    print(f"Creating dummy model ({c.model_type}, {c.num_hidden_layers} layers) ...")
    m = AutoModelForCausalLM.from_config(c)

    print(f"Saving to: {outdir}")
    m.save_pretrained(outdir)
    c.save_pretrained(outdir)
    t.save_pretrained(outdir)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

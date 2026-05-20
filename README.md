# megatron-hf-converter

Convert LLMs between **HuggingFace** and **Megatron-LM** checkpoint formats, and validate
that conversions are numerically correct.

```
HuggingFace  ──────────────────►  Megatron-LM
             ◄──────────────────
```

---

## Contents

- [When to use which script](#when-to-use-which-script)
- [Prerequisites](#prerequisites)
- [HF → Megatron](#hf--megatron)
- [Megatron → HF](#megatron--hf)
- [Validating a conversion](#validating-a-conversion)
- [Full round-trip test](#full-round-trip-test)
- [Utilities](#utilities)
- [Architecture savers](#architecture-savers)
- [Running tests](#running-tests)
- [Troubleshooting](#troubleshooting)
- [LUMI supercomputer](#lumi-supercomputer)

---

## When to use which script

| What you want | Script |
|---|---|
| Convert HF model → Megatron checkpoint | `hf_to_megatron.sh` |
| Convert Megatron checkpoint → HF model | `megatron_to_hf.sh` |
| Convert Megatron → HF **without** Megatron-Bridge (Llama/Mistral) | `megatron_to_hf_no_bridge.sh` |
| Run HF → Meg → HF and verify correctness | `roundtrip_test.sh` |
| Compare two HF model directories at tensor level | `compare_weights.py` |
| Compare two HF models by running inference | `eval_roundtrip.py` |
| Replace tokenizer in an exported HF model | `patch_tokenizer.py` |
| Create a dummy HF model from a config (for Bridge export) | `create_dummy_model.py` |

| Convert MCore checkpoint → HF on LUMI (TP>1, PP>1, PyTorch 2.6) | `lumi/convert_mcore_to_hf.sbatch` + `lumi/patch_loader_mcore.py` |

The **Bridge path** (`hf_to_megatron.sh`, `megatron_to_hf.sh`) handles more architectures
and parallelism configurations. The **no-Bridge path** (`megatron_to_hf_no_bridge.sh`)
uses Megatron-LM's native converter with pluggable architecture savers — useful when
Megatron-Bridge is unavailable or when you want fine-grained control over the weight mapping.
The **LUMI path** (`lumi/`) is the no-Bridge path hardened for the LUMI ROCm container,
which requires three patches to `loader_mcore.py` to handle TP>1/PP>1 checkpoints and
PyTorch 2.6's stricter pickle behaviour.

---

## Prerequisites

### Python packages

```bash
pip install -r requirements.txt
# torch>=2.0.0  transformers>=4.40.0  safetensors>=0.4.0
```

### Megatron-Bridge (required for hf_to_megatron.sh and megatron_to_hf.sh)

Clone [Megatron-Bridge](https://github.com/TurkuNLP/Megatron-Bridge) into this directory
(or point `--bridge-root` at it):

```bash
git clone https://github.com/TurkuNLP/Megatron-Bridge
```

The scripts default to looking for it at `./Megatron-Bridge` relative to the tool directory.
You can also set the `BRIDGE_ROOT` environment variable instead of passing `--bridge-root`
every time:

```bash
export BRIDGE_ROOT=/path/to/Megatron-Bridge
```

### Megatron-LM (required only for megatron_to_hf_no_bridge.sh)

Clone [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) or set `MEGATRON_LM`:

```bash
git clone https://github.com/NVIDIA/Megatron-LM
# or
export MEGATRON_LM=/path/to/Megatron-LM
```

---

## HF → Megatron

Converts a HuggingFace model to Megatron-LM checkpoint format via Megatron-Bridge.

```bash
bash hf_to_megatron.sh \
    --hf-model      meta-llama/Llama-3.1-8B \
    --megatron-path /checkpoints/llama3-meg
```

Use a local model directory instead of a Hub ID:

```bash
bash hf_to_megatron.sh \
    --hf-model      /data/models/my-finetuned-llm \
    --megatron-path /checkpoints/my-llm-meg \
    --bridge-root   /tools/Megatron-Bridge
```

**Flags:**

| Flag | Required | Description |
|------|----------|-------------|
| `--hf-model` | Yes | HF model ID or local path |
| `--megatron-path` | Yes | Output directory for the Megatron checkpoint |
| `--bridge-root` | No | Path to Megatron-Bridge repo (default: `./Megatron-Bridge`) |

---

## Megatron → HF

### Via Megatron-Bridge (recommended)

The `--hf-model` argument provides the architecture reference (config + tokenizer).
If the checkpoint was trained with a different tokenizer, pass it separately.

```bash
# Standard: same tokenizer as the architecture reference model
bash megatron_to_hf.sh \
    --megatron-path /checkpoints/llama3-meg \
    --hf-out        /models/llama3-hf \
    --hf-model      meta-llama/Llama-3.1-8B
```

```bash
# With a custom tokenizer (model architecture from --hf-model, tokenizer from --tokenizer)
bash megatron_to_hf.sh \
    --megatron-path /checkpoints/my-model-meg \
    --hf-out        /models/my-model-hf \
    --hf-model      meta-llama/Llama-3.1-8B \
    --tokenizer     /path/to/custom-tokenizer
```

**Flags:**

| Flag | Required | Description |
|------|----------|-------------|
| `--megatron-path` | Yes | Megatron checkpoint directory |
| `--hf-out` | Yes | Output directory (must not exist) |
| `--hf-model` | Yes | HF model ID or path — used for architecture config |
| `--tokenizer` | No | Custom tokenizer ID or path (default: same as `--hf-model`) |
| `--bridge-root` | No | Path to Megatron-Bridge repo (default: `./Megatron-Bridge`) |

> **Note:** `--hf-out` must not already exist. If it does, the script exits with an error
> rather than overwriting.

### Via Megatron-LM native converter (no Bridge needed)

Uses architecture-specific savers in `savers/`. Currently supports Llama 2/3/3.1/3.2 and
Mistral (`llama_mistral` saver).

```bash
bash megatron_to_hf_no_bridge.sh \
    --megatron-path /checkpoints/llama3-meg \
    --hf-out        /models/llama3-hf \
    --tokenizer     meta-llama/Llama-3.1-8B \
    --arch          llama_mistral \
    --save-dtype    bf16
```

**Flags:**

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--megatron-path` | Yes | — | Megatron checkpoint directory |
| `--hf-out` | Yes | — | Output directory |
| `--tokenizer` | Yes | — | HF tokenizer ID or local path |
| `--arch` | No | `llama_mistral` | Architecture saver to use |
| `--megatron-lm` | No | `./Megatron-LM` | Path to Megatron-LM repo |
| `--save-dtype` | No | `bf16` | Output dtype: `fp32`, `bf16`, `fp16` |
| `--check-hf` | No | — | Reference HF model for post-save weight verification |
| `--tp-size` | No | `1` | Tensor parallel size of the source checkpoint |
| `--pp-size` | No | `1` | Pipeline parallel size of the source checkpoint |

---

## Validating a conversion

Run these after any conversion to catch weight mapping errors.

### Weight comparison (tensor-level)

Loads both model directories and compares every tensor:

```bash
python compare_weights.py \
    --original  /models/llama3-original \
    --converted /models/llama3-converted
```

If Megatron padded the vocabulary (it rounds up to a multiple of `TP * 8`), add
`--vocab-trim` to ignore the extra rows in `embed_tokens` and `lm_head`:

```bash
python compare_weights.py \
    --original  /models/llama3-original \
    --converted /models/llama3-converted \
    --vocab-trim
```

Stricter tolerance (default `atol=1e-3`):

```bash
python compare_weights.py \
    --original  /models/llama3-original \
    --converted /models/llama3-converted \
    --atol 1e-5 --rtol 1e-5
```

**What to expect:** A clean fp32 round-trip should give `max_diff=0.000e+00`. A bf16
round-trip will show `max_diff` in the `1e-4` range — still a PASS at the default tolerance.

### Inference comparison (logit-level)

Runs both models on a set of prompts and compares the output logits. This catches errors
that survive weight comparison (e.g. wrong QKV ordering, broken positional encoding):

```bash
python eval_roundtrip.py \
    --original  /models/llama3-original \
    --converted /models/llama3-converted
```

Custom prompts, no generation comparison:

```bash
python eval_roundtrip.py \
    --original        /models/llama3-original \
    --converted       /models/llama3-converted \
    --prompts         "Hello world" "Translate to French: cat" \
    --max-new-tokens  0
```

**Flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--atol` | `1e-2` | Max allowed logit difference per token |
| `--max-new-tokens` | `20` | Tokens to generate for text comparison (`0` to skip) |
| `--vocab-trim` | off | Trim padded vocab dimension before comparison |
| `--dtype` | `fp32` | Load models in this dtype (`fp32`, `bf16`, `fp16`) |

---

## Full round-trip test

Runs all four steps in one command: HF → Megatron → HF → weight comparison → inference comparison.

```bash
bash roundtrip_test.sh \
    --hf-model      meta-llama/Llama-3.1-8B \
    --megatron-path /tmp/llama3-meg \
    --hf-out        /tmp/llama3-roundtrip
```

If you've already done the conversion and just want to re-run validation:

```bash
bash roundtrip_test.sh \
    --hf-model      meta-llama/Llama-3.1-8B \
    --megatron-path /tmp/llama3-meg \
    --hf-out        /tmp/llama3-roundtrip \
    --skip-convert
```

**All flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--hf-model` | required | Original HF model (used as both source and reference) |
| `--megatron-path` | required | Megatron checkpoint directory |
| `--hf-out` | required | HF output directory after round-trip |
| `--tokenizer` | `--hf-model` | Custom tokenizer (if different from architecture) |
| `--bridge-root` | `./Megatron-Bridge` | Path to Megatron-Bridge repo |
| `--atol` | `1e-2` | Tolerance for both comparison steps |
| `--vocab-trim` | off | Enable vocab trimming in comparisons |
| `--skip-convert` | off | Skip conversion, only run evaluation |

---

## Utilities

### patch_tokenizer.py

Replace the tokenizer in an exported HF model and update `config.json` to match.
Useful when the architecture reference model has a different tokenizer from the one
the checkpoint was actually trained with.

```bash
python patch_tokenizer.py \
    --hf-path        /models/my-export \
    --tokenizer-path /path/to/correct-tokenizer
```

### create_dummy_model.py

Megatron-Bridge's export path requires an initialized HF model (not just a config file)
as the architecture reference. If you don't want to download the full model, create a
random-weight stand-in from a local config + tokenizer directory:

```bash
python create_dummy_model.py \
    /path/to/config-dir \
    /path/to/tokenizer-dir \
    /tmp/dummy-model
```

The output can then be passed as `--hf-model` to `megatron_to_hf.sh`.

---

## Architecture savers

The `savers/` directory contains pluggable architecture modules for the no-Bridge
conversion path. Each saver implements two functions that Megatron-LM's
`tools/checkpoint/convert.py` calls:

- `add_arguments(parser)` — register any saver-specific CLI flags
- `save_checkpoint(queue, args)` — consume tensors from the Megatron loader and
  write them to `args.save_dir` in HF format

**Available savers:**

| File | Architectures |
|------|---------------|
| `savers/llama_mistral.py` | LLaMA 2, LLaMA 3 / 3.1 / 3.2 (all sizes), Mistral 7B |

### Adding a new architecture

1. Copy `savers/llama_mistral.py` as a starting point
2. Update the weight name mapping to match the new architecture's HF format
3. Adjust the `LlamaConfig` → new architecture config construction
4. Pass `--arch your_saver_name` to `megatron_to_hf_no_bridge.sh`

---

## Running tests

The test suite exercises all Python utilities with small in-process models (no downloads,
no GPUs needed). Requires the Python environment and the local Qwen3-0.6B tokenizer from
Megatron-Bridge-utils (path is auto-detected relative to this repo).

```bash
bash test.sh
```

Expected output:

```
Results: 18 passed, 0 failed
```

To use a different Python or tokenizer:

```bash
bash test.sh --python /path/to/venv/bin/python3
bash test.sh --tokenizer /path/to/tokenizer
```

---

## Troubleshooting

**"Megatron-Bridge conversion script not found"**

```
ERROR: Megatron-Bridge conversion script not found: ./Megatron-Bridge/examples/conversion/convert_checkpoints.py
```

Clone Megatron-Bridge into this directory, or set `BRIDGE_ROOT`:

```bash
git clone https://github.com/TurkuNLP/Megatron-Bridge
# or
export BRIDGE_ROOT=/path/to/Megatron-Bridge
```

---

**"Output path already exists"**

```
ERROR: Output path already exists: /models/my-model-hf
```

The `megatron_to_hf.sh` script refuses to overwrite an existing directory. Remove it or
choose a new `--hf-out` path:

```bash
rm -rf /models/my-model-hf
bash megatron_to_hf.sh --hf-out /models/my-model-hf ...
```

---

**Shape mismatch on embed_tokens / lm_head**

```
SHAPE  model.embed_tokens.weight: (32000, 4096) vs (32256, 4096)
```

Megatron pads the vocabulary size to a multiple of `TP * 8`. Pass `--vocab-trim` to
both comparison scripts:

```bash
python compare_weights.py --vocab-trim ...
python eval_roundtrip.py  --vocab-trim ...
```

---

**Large logit differences (max_diff > 0.1) despite correct shapes**

Check dtype consistency. If the checkpoint was saved in bf16, load both models in bf16 for
comparison:

```bash
python eval_roundtrip.py --dtype bf16 ...
```

For round-trips that pass through bf16 training, `max_diff ≈ 1e-3` in fp32 comparison is
normal. Use `--atol 1e-2` (the default) for this case.

---

**"Cannot instantiate this tokenizer from a slow version"**

The tokenizer requires `sentencepiece`:

```bash
pip install sentencepiece
```

---

**Logits match but generated text differs**

This usually means a non-determinism source (e.g. different sampling seeds, attention
mask handling). Run with `--max-new-tokens 0` to isolate logit comparison from generation.
If logits match exactly (max_diff=0), the model weights are correct and the generation
difference is downstream of the conversion.

---

## Environment variables

Setting these avoids having to pass `--bridge-root` / `--megatron-lm` on every call:

```bash
export BRIDGE_ROOT=/path/to/Megatron-Bridge
export MEGATRON_LM=/path/to/Megatron-LM
```

---

## LUMI supercomputer

Converting MCore checkpoints trained with TP>1/PP>1 on LUMI requires three patches to
`loader_mcore.py` that are not needed on standard setups. See **[lumi/LUMI.md](lumi/LUMI.md)**
for the full guide.

**Quick start:**

```bash
# 1. Apply patches to your Megatron-LM checkout (one-time, idempotent)
python3 lumi/patch_loader_mcore.py /path/to/Megatron-LM

# 2. Edit paths in the SLURM script and submit
cp lumi/convert_mcore_to_hf.sbatch my_job.sbatch
# edit MEGATRON_DIR, CKPT_DIR, TOKENIZER_DIR, OUTPUT_DIR, ITER_NUM
sbatch my_job.sbatch
```

The three patches fix:
1. **PP>1 path construction** — `loader_mcore.py` doesn't read `pipeline_model_parallel_size`
   from the checkpoint without `--use-mp-args-from-checkpoint-args`, causing it to look for
   `mp_rank_00/` instead of `mp_rank_00_000/`
2. **TransformerEngine EOFError** — non-FP8 training saves a zero-byte `extra_state` that
   `pickle.loads` rejects; the patch skips empty blobs
3. **final_layernorm key mismatch** — `strict=False` lets the last PP stage load despite
   an unexpected `_extra_state` key on the final layer norm

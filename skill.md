# megatron-hf-converter — Claude Code skill guide

This file describes how to use the megatron-hf-converter tool. When a user asks
to convert between HuggingFace and Megatron-LM formats, follow this guide.

## Repository layout

```
megatron-hf-converter/
├── hf_to_megatron.sh             HF → Megatron (via Megatron-Bridge)
├── megatron_to_hf.sh             Megatron → HF (via Megatron-Bridge)
├── megatron_to_hf_no_bridge.sh   Megatron → HF (no Bridge, uses savers/)
├── roundtrip_test.sh             Full HF → Meg → HF + validation
├── compare_weights.py            Tensor-level weight comparison
├── eval_roundtrip.py             Inference-level equivalence test
├── patch_tokenizer.py            Patch tokenizer in an HF export
├── create_dummy_model.py         Create random-weight HF model for Bridge
├── requirements.txt              Python dependencies
└── savers/
    └── llama_mistral.py          Llama/Mistral architecture saver plugin
```

## Dependency check

Before running any conversion, verify dependencies are present:

```bash
# Check if Megatron-Bridge is available
ls Megatron-Bridge/examples/conversion/convert_checkpoints.py

# Check if Megatron-LM is available (only needed for no_bridge path)
ls Megatron-LM/tools/checkpoint/convert.py

# Install Python dependencies
pip install -r requirements.txt
```

## Decision tree: which script to use?

```
User wants to convert a model
│
├── HF → Megatron?
│   └── bash hf_to_megatron.sh --hf-model <model> --megatron-path <out>
│
└── Megatron → HF?
    ├── Megatron-Bridge available?
    │   ├── Same tokenizer as architecture model?
    │   │   └── bash megatron_to_hf.sh --megatron-path <meg> --hf-out <out> --hf-model <arch>
    │   └── Custom tokenizer (different from architecture)?
    │       └── bash megatron_to_hf.sh ... --tokenizer <custom-tok>
    └── No Megatron-Bridge?
        ├── Llama / Mistral architecture?
        │   └── bash megatron_to_hf_no_bridge.sh --arch llama_mistral ...
        └── Other architecture?
            └── Write a new saver in savers/ following the pattern in llama_mistral.py
```

## Common conversions

### Convert a local HF model to Megatron

```bash
bash hf_to_megatron.sh \
    --hf-model      /path/to/hf/model \
    --megatron-path /path/to/output/checkpoint
```

### Convert a Megatron checkpoint to HF

```bash
bash megatron_to_hf.sh \
    --megatron-path /path/to/checkpoint \
    --hf-out        /path/to/hf/output \
    --hf-model      meta-llama/Llama-3.1-8B
```

### Same but with a custom tokenizer

```bash
bash megatron_to_hf.sh \
    --megatron-path /path/to/checkpoint \
    --hf-out        /path/to/hf/output \
    --hf-model      meta-llama/Llama-3.1-8B \
    --tokenizer     /path/to/custom/tokenizer
```

### Convert Llama checkpoint without Megatron-Bridge

```bash
bash megatron_to_hf_no_bridge.sh \
    --megatron-path /path/to/checkpoint \
    --hf-out        /path/to/hf/output \
    --tokenizer     meta-llama/Llama-3.1-8B \
    --arch          llama_mistral \
    --save-dtype    bf16 \
    --megatron-lm   /path/to/Megatron-LM
```

### Validate a conversion (weights only)

```bash
python compare_weights.py \
    --original  /path/to/original/hf/model \
    --converted /path/to/converted/hf/model \
    --vocab-trim   # add if Megatron padded the vocab
```

### Validate a conversion (inference)

```bash
python eval_roundtrip.py \
    --original  /path/to/original/hf/model \
    --converted /path/to/converted/hf/model
```

### Full round-trip test

```bash
bash roundtrip_test.sh \
    --hf-model      /path/to/hf/model \
    --megatron-path /tmp/meg-checkpoint \
    --hf-out        /tmp/hf-roundtrip
```

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `BRIDGE_ROOT` | `./Megatron-Bridge` | Overrides `--bridge-root` for all scripts |
| `MEGATRON_LM` | `./Megatron-LM` | Overrides `--megatron-lm` for no_bridge script |

## Troubleshooting

**"Megatron-Bridge conversion script not found"**
→ Clone Megatron-Bridge into this directory, or pass `--bridge-root /path/to/repo`.

**"Megatron-LM checkpoint converter not found"**
→ Clone Megatron-LM into this directory, or pass `--megatron-lm /path/to/repo`.

**Weight comparison fails with shape mismatch on embed_tokens / lm_head**
→ Add `--vocab-trim` — Megatron pads the vocabulary to a multiple of `TP * 8`.

**Logit comparison fails (large max_diff) but shapes match**
→ Check dtype: if the checkpoint was saved in bf16 but compared in fp32, use
  `eval_roundtrip.py --dtype bf16`. For round-trips through bf16 training, use
  `--atol 1e-2` (the default).

**"Output path already exists"**
→ Remove the existing output directory or choose a different `--hf-out` path.

**Tokenizer in exported model is wrong**
→ Run `python patch_tokenizer.py --hf-path <output> --tokenizer-path <correct-tok>`
  after export.

## Adding a new architecture saver

1. Create `savers/<arch_name>.py`
2. Implement two functions:
   - `add_arguments(parser)` — add any saver-specific CLI flags
   - `save_checkpoint(queue, args)` — consume tensors from the Megatron loader queue
     and write them to `args.save_dir` in HF format
3. Use `savers/llama_mistral.py` as the reference implementation
4. Test with `megatron_to_hf_no_bridge.sh --arch <arch_name>`

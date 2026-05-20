# Converting Megatron-LM MCore checkpoints on LUMI

This guide covers converting **Megatron-LM MCore checkpoints** (TP>1, PP>1) to HuggingFace
format on the LUMI supercomputer using the ROCm/PyTorch 2.6 Singularity container.

## When to use this guide

Use this instead of the generic `megatron_to_hf_no_bridge.sh` when:

- You are on **LUMI** (or another system using the same `lumi-pytorch-rocm-6.2.4` container)
- Your checkpoint was saved with **`--loader mcore`** (MCore format, not legacy Megatron)
- Your checkpoint uses **TP > 1 or PP > 1** (e.g. TP=2, PP=4)
- You trained **without FP8** (the standard BF16 mixed-precision setup)

## Quick start

### 1. Patch loader_mcore.py (one-time)

Three bugs in `loader_mcore.py` affect TP>1/PP>1 checkpoints under PyTorch 2.6 + TransformerEngine.
Apply all three patches with the bundled script:

```bash
# Run on the login node (no GPU needed)
python3 lumi/patch_loader_mcore.py /path/to/your/Megatron-LM
```

Expected output:
```
✓ Patch 1 applied: --use-mp-args-from-checkpoint-args added to sys.argv
✓ Patch 2 applied: TE set_extra_state monkey-patch inserted
✓ Patch 3 applied: strict=False added to load_checkpoint call
```

The script is idempotent — running it twice is safe.

### 2. Edit and submit the SLURM job

```bash
cp lumi/convert_mcore_to_hf.sbatch my_conversion.sbatch
# Edit the paths at the top of the file:
#   MEGATRON_DIR, CKPT_DIR, TOKENIZER_DIR, OUTPUT_DIR, ITER_NUM
sbatch my_conversion.sbatch
```

The job uses `dev-g` (3-hour limit, 1 GPU). A 9B parameter model with 32 layers converts
in under 5 minutes once the job starts.

### 3. Patch config.json for YaRN (if applicable)

If the checkpoint was trained with YaRN context extension, add the `rope_scaling` block:

```python
import json
path = "output_hf/config.json"
cfg = json.load(open(path))
cfg["rope_scaling"] = {
    "factor": 16.0,
    "original_max_position_embeddings": 2048,
    "type": "yarn",
    "mscale": 1.277          # = 0.1 * ln(factor) + 1.0
}
json.dump(cfg, open(path, "w"), indent=2)
```

---

## The three patches explained

### Patch 1 — `--use-mp-args-from-checkpoint-args`

`loader_mcore.py` builds a synthetic `sys.argv` and calls Megatron's `parse_args()`.
Without `--use-mp-args-from-checkpoint-args`, `load_args_from_checkpoint()` skips copying
`pipeline_model_parallel_size` from the checkpoint. The value stays at 1 (the default),
so `get_checkpoint_name()` constructs paths like:

```
iter_0001000/mp_rank_00/model_optim_rng.pt        ← wrong for PP>1
```

instead of the correct:

```
iter_0001000/mp_rank_00_000/model_optim_rng.pt    ← TP rank 0, PP rank 0
iter_0001000/mp_rank_01_003/model_optim_rng.pt    ← TP rank 1, PP rank 3
```

With the flag, `world_size` is also set correctly to `TP × PP` before `validate_args()`.

**Symptom without patch:**
```
could not load the checkpoint
[Errno 2] No such file or directory: '.../iter_0001000/mp_rank_00/model_optim_rng.pt'
```

### Patch 2 — TransformerEngine `set_extra_state` monkey-patch

When a model is trained without FP8, TransformerEngine writes a zero-byte tensor into each
layer's `_extra_state` slot. At load time, `set_extra_state()` calls:

```python
pickle.loads(state.detach().cpu().numpy().tobytes())
```

`tobytes()` on a zero-element tensor returns `b""`, and `pickle.loads(b"")` raises
`EOFError`. The patch skips the call when `state.numel() == 0`.

**Symptom without patch:**
```
EOFError: Ran out of input
  File ".../transformer_engine/pytorch/module/base.py", line 563, in set_extra_state
    state = pickle.loads(state.detach().cpu().numpy().tobytes())
```

### Patch 3 — `strict=False` in `load_checkpoint()`

The last pipeline-parallel stage (PP rank N-1) includes `decoder.final_layernorm` in its
state dict. Depending on the installed Megatron / TE versions, the model instantiated by
the loader may not have an `_extra_state` slot for that layer norm, causing PyTorch's
`load_state_dict(strict=True)` to reject the checkpoint with an "unexpected keys" error.

Using `strict=False` lets all the actual weight tensors load correctly while silently
ignoring the extra key (the `_extra_state` for final_layernorm is TE bookkeeping and
is not needed for inference or further training).

**Symptom without patch:**
```
RuntimeError: Error(s) in loading state_dict for GPTModel:
    Unexpected key(s) in state_dict: "decoder.final_layernorm._extra_state".
```

---

## Which Megatron-LM to use

The NVIDIA `main` branch of Megatron-LM (**not** recommended for conversion on LUMI)
requires a full distributed process group even when running `convert.py` as a single
process. This causes:

```
AssertionError: Intra partial data parallel group is not initialized
```

Use an **older branch** that has `loader_mcore.py` (not `loader_core.py` + `loader_base.py`).
A known-good version is the one used at `vitiugin/megatron-workdir-lumi` on the LUMI
scratch filesystem. Any Megatron-LM version that:

- Has `tools/checkpoint/loader_mcore.py` (not `loader_core.py`)
- Has `weights_only=False` in its checkpoint loading code (required for PyTorch 2.6)

will work after the three patches above.

---

## Resource requirements

| Parameter | Value |
|-----------|-------|
| Partition | `dev-g` (or `small-g` for longer jobs) |
| Nodes | 1 |
| GPUs | 1 |
| CPUs | 8 |
| RAM | 256 GB |
| Time | ~5 min for a 9B model (32 layers) |

The conversion is single-process and CPU-bound. The GPU is needed only to satisfy
container requirements; actual tensor operations run on CPU (`--use-cpu-initialization`).

---

## Troubleshooting

**`world_size: 1` in the args dump**
Patch 1 was not applied. Run `patch_loader_mcore.py` again and check for the `✓` message.

**`EOFError: Ran out of input`**
Patch 2 was not applied, or the TE import path changed. Verify that the container has
`transformer_engine` installed (`python3 -c "import transformer_engine"`).

**`Unexpected key(s) in state_dict: "decoder.final_layernorm._extra_state"`**
Patch 3 was not applied.

**`AssertionError: (RMSNorm) is not supported in FusedLayerNorm`**
Do not pass `--loader-transformer-impl local`. The `local` spec uses `FusedLayerNorm`
which only supports `LayerNorm`. Leave `--loader-transformer-impl` at the default
(`transformer_engine`), which handles RMSNorm correctly.

**`assert os.path.exists(args.tokenizer_dir)`**
The tokenizer path does not exist. On LUMI, the HF-format tokenizer for OELLM models
is typically at:
```
/flash/project_462000963/jouni/checkpoints/converted-checkpoints/<model-name>/
```
not the raw Megatron tokenizer path.

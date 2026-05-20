#!/usr/bin/env python3
"""
Apply three patches to Megatron-LM's tools/checkpoint/loader_mcore.py that are required
to convert checkpoints trained with TP>1 / PP>1 under PyTorch 2.6 + TransformerEngine
on LUMI (or any system using the LUMI ROCm container).

Run once, then re-run convert.py normally:

    python patch_loader_mcore.py /path/to/Megatron-LM
    # then submit convert_mcore_to_hf.sbatch

Patches applied
---------------
1. --use-mp-args-from-checkpoint-args
   loader_mcore.py builds a synthetic sys.argv before calling parse_args().
   Without this flag, load_args_from_checkpoint() does NOT copy
   pipeline_model_parallel_size from the checkpoint, so it stays at the default
   of 1. get_checkpoint_name() then uses the no-PP suffix format
   (mp_rank_XX/model_optim_rng.pt) instead of the correct
   mp_rank_XX_YYY/model_optim_rng.pt format for PP>1 checkpoints.

2. TransformerEngine set_extra_state monkey-patch
   When a checkpoint is trained without FP8, TransformerEngine still writes an
   extra_state key containing a zero-byte tensor. At load time,
   set_extra_state() calls pickle.loads(tensor.tobytes()) which raises
   EOFError on an empty bytes object. The patch skips the call when the tensor
   is empty, matching the behaviour of TE versions that guard against this.

3. strict=False in load_checkpoint()
   The final pipeline-parallel stage stores decoder.final_layernorm._extra_state
   in the checkpoint, but the model built by the loader may not expose that key
   (depending on the installed Megatron / TE version). strict=False lets the
   weights load successfully while silently ignoring the extra key.
"""

import sys
import pathlib
import re

def patch(megatron_root: str) -> None:
    path = pathlib.Path(megatron_root) / "tools" / "checkpoint" / "loader_mcore.py"
    if not path.exists():
        sys.exit(f"ERROR: {path} not found")

    src = path.read_text()
    original = src

    # ── Patch 1: --use-mp-args-from-checkpoint-args ──────────────────────────
    OLD1 = "                '--no-one-logger',\n                ]"
    NEW1 = "                '--no-one-logger',\n                '--use-mp-args-from-checkpoint-args',\n                ]"
    if OLD1 in src:
        src = src.replace(OLD1, NEW1)
        print("✓ Patch 1 applied: --use-mp-args-from-checkpoint-args added to sys.argv")
    elif "'--use-mp-args-from-checkpoint-args'" in src:
        print("· Patch 1 already present, skipping")
    else:
        print("✗ Patch 1 FAILED: could not find insertion point — check loader_mcore.py version")

    # ── Patch 2: TE set_extra_state monkey-patch ─────────────────────────────
    ANCHOR2 = "    fused_kernels.load(margs)\n\n    # Get true (non-padded) vocab size"
    INSERT2 = """\
    fused_kernels.load(margs)

    # Patch TransformerEngine set_extra_state to skip empty blobs (training without FP8
    # saves a zero-byte extra state that pickle.loads rejects with EOFError).
    try:
        import transformer_engine.pytorch.module.base as _te_base
        _orig_ses = _te_base.TransformerEngineBaseModule.set_extra_state
        def _patched_ses(self, state):
            if state is not None and state.numel() > 0:
                _orig_ses(self, state)
        _te_base.TransformerEngineBaseModule.set_extra_state = _patched_ses
    except Exception:
        pass

    # Get true (non-padded) vocab size"""
    if ANCHOR2 in src:
        src = src.replace(ANCHOR2, INSERT2)
        print("✓ Patch 2 applied: TE set_extra_state monkey-patch inserted")
    elif "_patched_ses" in src:
        print("· Patch 2 already present, skipping")
    else:
        print("✗ Patch 2 FAILED: could not find anchor after fused_kernels.load()")

    # ── Patch 3: strict=False in load_checkpoint ─────────────────────────────
    OLD3 = "            load_checkpoint(model_, None, None)\n"
    NEW3 = "            load_checkpoint(model_, None, None, strict=False)\n"
    if OLD3 in src:
        src = src.replace(OLD3, NEW3)
        print("✓ Patch 3 applied: strict=False added to load_checkpoint call")
    elif "load_checkpoint(model_, None, None, strict=False)" in src:
        print("· Patch 3 already present, skipping")
    else:
        print("✗ Patch 3 FAILED: could not find load_checkpoint(model_, None, None)")

    if src == original:
        print("\nNo changes made — all patches already applied or all failed.")
        return

    path.write_text(src)
    print(f"\nWrote patched file: {path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(f"Usage: {sys.argv[0]} /path/to/Megatron-LM")
    patch(sys.argv[1])

#!/bin/bash
#SBATCH --job-name=conv-mcore-hf
#SBATCH --cpus-per-task=8
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --mem=256G
#SBATCH --partition=dev-g
#SBATCH --time=00:30:00
#SBATCH --gpus-per-node=1
#SBATCH --account=YOUR_PROJECT_ID
#SBATCH -o /scratch/YOUR_PROJECT_ID/YOUR_USER/conv-mcore-hf-%j.out
#SBATCH -e /scratch/YOUR_PROJECT_ID/YOUR_USER/conv-mcore-hf-%j.err

# Convert a Megatron-LM MCore checkpoint (any TP/PP) to HuggingFace format on LUMI.
#
# Tested with:
#   - lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.6.0.sif
#   - Megatron-LM from vitiugin/megatron-workdir-lumi (has weights_only=False and loader_mcore)
#   - Checkpoints trained with TP=2, PP=4, CP=4 (256 GPUs)
#
# Three patches are applied to Megatron-LM's loader_mcore.py at runtime (see LUMI.md):
#   1. --use-mp-args-from-checkpoint-args  — reads TP/PP from checkpoint so path construction
#                                            uses mp_rank_XX_YYY/ (PP>1) not mp_rank_XX/
#   2. TE extra_state monkey-patch         — skips empty FP8 state blobs (EOFError when
#                                            pickle.loads gets a zero-byte tensor from a
#                                            checkpoint trained without FP8)
#   3. strict=False in load_checkpoint     — ignores unexpected _extra_state keys on
#                                            final_layernorm in the last PP stage

set -euo pipefail

# ── Edit these paths ──────────────────────────────────────────────────────────
CONTAINER=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.6.0.sif
MEGATRON_DIR=/scratch/YOUR_PROJECT_ID/users/vitiugin/conversion/megatron-workdir-lumi/Megatron-LM
CKPT_DIR=/path/to/your/megatron/checkpoints/iter_XXXXXXX
TOKENIZER_DIR=/path/to/hf-format/tokenizer          # must contain tokenizer.json / tokenizer.model
OUTPUT_DIR=/path/to/output/hf
ITER_NUM=1000                                        # numeric iteration (no leading zeros)
# ─────────────────────────────────────────────────────────────────────────────

export SINGULARITY_BIND=/pfs,/scratch,/projappl,/project,/flash,/appl,/usr/lib64/libjansson.so.4,/usr/lib64/libcxi.so.1,/opt/cray,/var/spool/slurmd

ITER_LABEL="iter_$(printf '%07d' "$ITER_NUM")"
UUID=$(cat /proc/sys/kernel/random/uuid)
TMP_DIR="/tmp/megatron_conv_${UUID}"
mkdir -p "$TMP_DIR"
ln -s "$(readlink -f "$CKPT_DIR")" "$TMP_DIR/$ITER_LABEL"
echo "$ITER_NUM" > "$TMP_DIR/latest_checkpointed_iteration.txt"

cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT

mkdir -p "$OUTPUT_DIR"

echo "=== Megatron MCore → HF ==="
echo "  Source checkpoint : $CKPT_DIR"
echo "  Output HF dir     : $OUTPUT_DIR"
echo "  Iteration         : $ITER_NUM"
echo "  START             : $(date)"

singularity exec "$CONTAINER" \
  python3 "$MEGATRON_DIR/tools/checkpoint/convert.py" \
    --model-type GPT \
    --loader mcore \
    --saver llama_mistral \
    --load-dir "$TMP_DIR" \
    --save-dir "$OUTPUT_DIR" \
    --tokenizer-dir "$TOKENIZER_DIR"

echo "=== Conversion done: $(date) ==="
ls -lh "$OUTPUT_DIR"

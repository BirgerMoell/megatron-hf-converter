#!/usr/bin/env bash
# megatron_to_hf_no_bridge.sh — Convert Megatron-LM checkpoint to HF without Megatron-Bridge.
#
# Uses the architecture-specific savers in savers/ directly with Megatron-LM's own
# checkpoint conversion infrastructure (tools/checkpoint/convert.py). Useful when
# Megatron-Bridge is not available or when you need fine-grained control.
#
# Supported architectures:
#   llama_mistral  — LlamaForCausalLM / MistralForCausalLM (any Llama-style model)
#
# Usage:
#   bash megatron_to_hf_no_bridge.sh \
#       --megatron-path <checkpoint dir> \
#       --hf-out        <output dir> \
#       --tokenizer     <HF tokenizer ID or local path> \
#       --arch          llama_mistral \
#      [--megatron-lm  <path to Megatron-LM repo>] \
#      [--save-dtype   fp32|bf16|fp16] \
#      [--check-hf     <reference HF model for weight verification>] \
#      [--tp-size      <tensor parallel size, default 1>] \
#      [--pp-size      <pipeline parallel size, default 1>]
#
# Examples:
#   bash megatron_to_hf_no_bridge.sh \
#       --megatron-path /checkpoints/llama3-meg \
#       --hf-out        /models/llama3-hf \
#       --tokenizer     meta-llama/Llama-3.1-8B \
#       --arch          llama_mistral \
#       --megatron-lm   /tools/Megatron-LM

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------- defaults ----------
MEGATRON_PATH=""
HF_OUT=""
TOKENIZER=""
ARCH="llama_mistral"
MEGATRON_LM="${MEGATRON_LM:-$SCRIPT_DIR/Megatron-LM}"
SAVE_DTYPE="bf16"
CHECK_HF=""
TP_SIZE=1
PP_SIZE=1

# ---------- parse args ----------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --megatron-path) MEGATRON_PATH="$2"; shift 2 ;;
        --hf-out)        HF_OUT="$2";        shift 2 ;;
        --tokenizer)     TOKENIZER="$2";     shift 2 ;;
        --arch)          ARCH="$2";          shift 2 ;;
        --megatron-lm)   MEGATRON_LM="$2";   shift 2 ;;
        --save-dtype)    SAVE_DTYPE="$2";    shift 2 ;;
        --check-hf)      CHECK_HF="$2";      shift 2 ;;
        --tp-size)       TP_SIZE="$2";       shift 2 ;;
        --pp-size)       PP_SIZE="$2";       shift 2 ;;
        -h|--help)
            sed -n '2,/^set -euo pipefail/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

# ---------- validate ----------
[[ -z "$MEGATRON_PATH" ]] && { echo "ERROR: --megatron-path is required" >&2; exit 1; }
[[ -z "$HF_OUT"        ]] && { echo "ERROR: --hf-out is required" >&2;        exit 1; }
[[ -z "$TOKENIZER"     ]] && { echo "ERROR: --tokenizer is required" >&2;     exit 1; }

SAVER_SCRIPT="$SCRIPT_DIR/savers/${ARCH}.py"
if [[ ! -f "$SAVER_SCRIPT" ]]; then
    echo "ERROR: No saver found for architecture '$ARCH'" >&2
    echo "       Available savers:" >&2
    ls "$SCRIPT_DIR/savers/"*.py 2>/dev/null | xargs -I{} basename {} .py | sed 's/^/         /' >&2
    exit 1
fi

CONVERT_SCRIPT="$MEGATRON_LM/tools/checkpoint/convert.py"
if [[ ! -f "$CONVERT_SCRIPT" ]]; then
    echo "ERROR: Megatron-LM checkpoint converter not found: $CONVERT_SCRIPT" >&2
    echo "       Set --megatron-lm or MEGATRON_LM to the Megatron-LM repo root." >&2
    exit 1
fi

export PYTHONPATH="$MEGATRON_LM:${PYTHONPATH:-}"

CHECK_HF_ARG=""
[[ -n "$CHECK_HF" ]] && CHECK_HF_ARG="--check-hf $CHECK_HF"

echo "========================================"
echo " Megatron → HF conversion (no Bridge)"
echo "  Megatron path: $MEGATRON_PATH"
echo "  Architecture : $ARCH"
echo "  Tokenizer    : $TOKENIZER"
echo "  Save dtype   : $SAVE_DTYPE"
echo "  TP size      : $TP_SIZE"
echo "  PP size      : $PP_SIZE"
echo "  Output       : $HF_OUT"
echo "========================================"

python "$CONVERT_SCRIPT" \
    --model-type    GPT \
    --loader        megatron \
    --saver         "$SAVER_SCRIPT" \
    --load-dir      "$MEGATRON_PATH" \
    --save-dir      "$HF_OUT" \
    --tokenizer-dir "$TOKENIZER" \
    --save-dtype    "$SAVE_DTYPE" \
    --megatron-path "$MEGATRON_LM" \
    --target-tensor-parallel-size  "$TP_SIZE" \
    --target-pipeline-parallel-size "$PP_SIZE" \
    $CHECK_HF_ARG

echo ""
echo "Done. HF model written to: $HF_OUT"

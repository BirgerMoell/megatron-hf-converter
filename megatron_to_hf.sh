#!/usr/bin/env bash
# megatron_to_hf.sh — Convert a Megatron-LM checkpoint to HuggingFace format.
#
# Uses Megatron-Bridge's convert_checkpoints.py export. The --hf-model argument
# is used for architecture reference (config + tokenizer). To use a different
# tokenizer from the architecture model, pass --tokenizer separately.
#
# Usage:
#   bash megatron_to_hf.sh --megatron-path <checkpoint dir> \
#                          --hf-out        <output dir> \
#                          --hf-model      <HF model ID or path> \
#                         [--tokenizer     <HF tokenizer ID or path>] \
#                         [--bridge-root   <path to Megatron-Bridge>]
#
# Examples:
#   # Standard export (model architecture == tokenizer source)
#   bash megatron_to_hf.sh \
#       --megatron-path /checkpoints/llama3-meg \
#       --hf-out        /models/llama3-hf \
#       --hf-model      meta-llama/Llama-3.1-8B
#
#   # Export with a custom tokenizer
#   bash megatron_to_hf.sh \
#       --megatron-path /checkpoints/my-model-meg \
#       --hf-out        /models/my-model-hf \
#       --hf-model      meta-llama/Llama-3.1-8B \
#       --tokenizer     openai/gpt-oss-120b

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------- defaults ----------
MEGATRON_PATH=""
HF_OUT=""
HF_MODEL=""
TOKENIZER=""
BRIDGE_ROOT="${BRIDGE_ROOT:-$SCRIPT_DIR/Megatron-Bridge}"

# ---------- parse args ----------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --megatron-path) MEGATRON_PATH="$2"; shift 2 ;;
        --hf-out)        HF_OUT="$2";        shift 2 ;;
        --hf-model)      HF_MODEL="$2";      shift 2 ;;
        --tokenizer)     TOKENIZER="$2";     shift 2 ;;
        --bridge-root)   BRIDGE_ROOT="$2";   shift 2 ;;
        -h|--help)
            sed -n '2,/^set -euo pipefail/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

# ---------- validate ----------
[[ -z "$MEGATRON_PATH" ]] && { echo "ERROR: --megatron-path is required" >&2; exit 1; }
[[ -z "$HF_OUT"        ]] && { echo "ERROR: --hf-out is required" >&2;        exit 1; }
[[ -z "$HF_MODEL"      ]] && { echo "ERROR: --hf-model is required" >&2;      exit 1; }

CONVERT_SCRIPT="$BRIDGE_ROOT/examples/conversion/convert_checkpoints.py"

if [[ ! -f "$CONVERT_SCRIPT" ]]; then
    echo "ERROR: Megatron-Bridge conversion script not found: $CONVERT_SCRIPT" >&2
    echo "       Set --bridge-root to the Megatron-Bridge repo root, or set BRIDGE_ROOT." >&2
    exit 1
fi

if [[ -e "$HF_OUT" ]]; then
    echo "ERROR: Output path already exists: $HF_OUT" >&2
    echo "       Remove it or choose a different --hf-out path." >&2
    exit 1
fi

TOKENIZER="${TOKENIZER:-$HF_MODEL}"

export PYTHONPATH="$BRIDGE_ROOT/python-packages:$BRIDGE_ROOT/3rdparty/Megatron-LM:$BRIDGE_ROOT/src:${PYTHONPATH:-}"

echo "========================================"
echo " Megatron → HF conversion"
echo "  Megatron path: $MEGATRON_PATH"
echo "  HF model ref : $HF_MODEL"
echo "  Tokenizer    : $TOKENIZER"
echo "  Output       : $HF_OUT"
echo "  Bridge root  : $BRIDGE_ROOT"
echo "========================================"

python "$CONVERT_SCRIPT" export \
    --megatron-path "$MEGATRON_PATH" \
    --hf-model      "$HF_MODEL" \
    --hf-path       "$HF_OUT"

# Patch tokenizer if it differs from the architecture reference model
if [[ "$TOKENIZER" != "$HF_MODEL" ]]; then
    echo ""
    echo "========================================"
    echo " Patching tokenizer"
    echo "  tokenizer: $TOKENIZER"
    echo "  output   : $HF_OUT"
    echo "========================================"
    python "$SCRIPT_DIR/patch_tokenizer.py" \
        --hf-path       "$HF_OUT" \
        --tokenizer-path "$TOKENIZER"
fi

echo ""
echo "Done. HF model written to: $HF_OUT"

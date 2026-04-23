#!/usr/bin/env bash
# hf_to_megatron.sh — Convert a HuggingFace model to Megatron-LM checkpoint format.
#
# Wraps Megatron-Bridge's convert_checkpoints.py import command.
#
# Usage:
#   bash hf_to_megatron.sh --hf-model <HF model ID or path> \
#                          --megatron-path <output directory> \
#                         [--bridge-root <path to Megatron-Bridge>]
#
# Examples:
#   bash hf_to_megatron.sh \
#       --hf-model meta-llama/Llama-3.1-8B \
#       --megatron-path /checkpoints/llama3-meg
#
#   bash hf_to_megatron.sh \
#       --hf-model /local/path/to/model \
#       --megatron-path /checkpoints/my-model-meg \
#       --bridge-root /tools/Megatron-Bridge

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------- defaults ----------
HF_MODEL=""
MEGATRON_PATH=""
BRIDGE_ROOT="${BRIDGE_ROOT:-$SCRIPT_DIR/Megatron-Bridge}"

# ---------- parse args ----------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --hf-model)     HF_MODEL="$2";      shift 2 ;;
        --megatron-path) MEGATRON_PATH="$2"; shift 2 ;;
        --bridge-root)  BRIDGE_ROOT="$2";   shift 2 ;;
        -h|--help)
            sed -n '2,/^set -euo pipefail/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

# ---------- validate ----------
[[ -z "$HF_MODEL"      ]] && { echo "ERROR: --hf-model is required" >&2;      exit 1; }
[[ -z "$MEGATRON_PATH" ]] && { echo "ERROR: --megatron-path is required" >&2; exit 1; }

CONVERT_SCRIPT="$BRIDGE_ROOT/examples/conversion/convert_checkpoints.py"

if [[ ! -f "$CONVERT_SCRIPT" ]]; then
    echo "ERROR: Megatron-Bridge conversion script not found: $CONVERT_SCRIPT" >&2
    echo "       Set --bridge-root to the Megatron-Bridge repo root, or set BRIDGE_ROOT." >&2
    exit 1
fi

export PYTHONPATH="$BRIDGE_ROOT/python-packages:$BRIDGE_ROOT/3rdparty/Megatron-LM:$BRIDGE_ROOT/src:${PYTHONPATH:-}"

echo "========================================"
echo " HF → Megatron conversion"
echo "  HF model     : $HF_MODEL"
echo "  Megatron path: $MEGATRON_PATH"
echo "  Bridge root  : $BRIDGE_ROOT"
echo "========================================"

python "$CONVERT_SCRIPT" import \
    --hf-model "$HF_MODEL" \
    --megatron-path "$MEGATRON_PATH"

echo ""
echo "Done. Checkpoint written to: $MEGATRON_PATH"

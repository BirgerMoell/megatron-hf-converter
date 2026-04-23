#!/usr/bin/env bash
# roundtrip_test.sh — Full HF → Megatron → HF round-trip test with validation.
#
# Converts a HF model to Megatron format and back, then runs weight-level and
# inference-level comparison to verify the round trip is lossless.
#
# Usage:
#   bash roundtrip_test.sh \
#       --hf-model    <HF model ID or local path> \
#       --megatron-path <Megatron checkpoint directory> \
#       --hf-out      <HF output directory after round-trip> \
#      [--tokenizer   <HF tokenizer ID or path (default: --hf-model)>] \
#      [--bridge-root <path to Megatron-Bridge>] \
#      [--atol        <tolerance for comparison (default: 1e-2)>] \
#      [--vocab-trim] \
#      [--skip-convert]  (skip conversion, only run eval on existing paths)
#
# Examples:
#   bash roundtrip_test.sh \
#       --hf-model      meta-llama/Llama-3.1-8B \
#       --megatron-path /tmp/llama3-meg \
#       --hf-out        /tmp/llama3-hf-roundtrip

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------- defaults ----------
HF_MODEL=""
MEGATRON_PATH=""
HF_OUT=""
TOKENIZER=""
BRIDGE_ROOT="${BRIDGE_ROOT:-$SCRIPT_DIR/Megatron-Bridge}"
ATOL="1e-2"
VOCAB_TRIM=""
SKIP_CONVERT=0

# ---------- parse args ----------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --hf-model)      HF_MODEL="$2";      shift 2 ;;
        --megatron-path) MEGATRON_PATH="$2"; shift 2 ;;
        --hf-out)        HF_OUT="$2";        shift 2 ;;
        --tokenizer)     TOKENIZER="$2";     shift 2 ;;
        --bridge-root)   BRIDGE_ROOT="$2";   shift 2 ;;
        --atol)          ATOL="$2";          shift 2 ;;
        --vocab-trim)    VOCAB_TRIM="--vocab-trim"; shift ;;
        --skip-convert)  SKIP_CONVERT=1;     shift ;;
        -h|--help)
            sed -n '2,/^set -euo pipefail/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

# ---------- validate ----------
[[ -z "$HF_MODEL"      ]] && { echo "ERROR: --hf-model is required" >&2;      exit 1; }
[[ -z "$MEGATRON_PATH" ]] && { echo "ERROR: --megatron-path is required" >&2; exit 1; }
[[ -z "$HF_OUT"        ]] && { echo "ERROR: --hf-out is required" >&2;        exit 1; }

TOKENIZER="${TOKENIZER:-$HF_MODEL}"

echo "============================================"
echo " Round-trip test configuration"
echo "  HF model     : $HF_MODEL"
echo "  Megatron path: $MEGATRON_PATH"
echo "  HF output    : $HF_OUT"
echo "  Tokenizer    : $TOKENIZER"
echo "  Bridge root  : $BRIDGE_ROOT"
echo "  Tolerance    : $ATOL"
echo "============================================"

# ---------- step 1: HF → Megatron ----------
if [[ $SKIP_CONVERT -eq 0 ]]; then
    echo ""
    echo "=== Step 1/4: HF → Megatron ==="
    bash "$SCRIPT_DIR/hf_to_megatron.sh" \
        --hf-model      "$HF_MODEL" \
        --megatron-path "$MEGATRON_PATH" \
        --bridge-root   "$BRIDGE_ROOT"
    echo "HF → Megatron done."

    # ---------- step 2: Megatron → HF ----------
    echo ""
    echo "=== Step 2/4: Megatron → HF ==="
    bash "$SCRIPT_DIR/megatron_to_hf.sh" \
        --megatron-path "$MEGATRON_PATH" \
        --hf-out        "$HF_OUT" \
        --hf-model      "$HF_MODEL" \
        --tokenizer     "$TOKENIZER" \
        --bridge-root   "$BRIDGE_ROOT"
    echo "Megatron → HF done."
else
    echo ""
    echo "=== Skipping conversion (--skip-convert) ==="
fi

# ---------- step 3: weight comparison ----------
echo ""
echo "=== Step 3/4: Weight comparison ==="
python3 "$SCRIPT_DIR/compare_weights.py" \
    --original  "$HF_MODEL" \
    --converted "$HF_OUT" \
    --atol      "$ATOL" \
    $VOCAB_TRIM \
    && WEIGHT_OK=1 || WEIGHT_OK=0

# ---------- step 4: inference comparison ----------
echo ""
echo "=== Step 4/4: Inference comparison ==="
python3 "$SCRIPT_DIR/eval_roundtrip.py" \
    --original  "$HF_MODEL" \
    --converted "$HF_OUT" \
    --atol      "$ATOL" \
    $VOCAB_TRIM \
    && INFER_OK=1 || INFER_OK=0

# ---------- summary ----------
echo ""
echo "============================================"
echo " Round-trip test summary"
echo "  Weight comparison : $([ $WEIGHT_OK -eq 1 ] && echo PASS || echo FAIL)"
echo "  Inference test    : $([ $INFER_OK  -eq 1 ] && echo PASS || echo FAIL)"
echo "============================================"

[[ $WEIGHT_OK -eq 1 && $INFER_OK -eq 1 ]] && exit 0 || exit 1

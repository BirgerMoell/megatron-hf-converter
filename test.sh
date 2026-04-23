#!/usr/bin/env bash
# test.sh — Smoke-test all Python utilities in megatron-hf-converter.
#
# Creates tiny LlamaForCausalLM models in-process (no downloads). Covers:
#   1. compare_weights.py  — PASS (identical) and FAIL (perturbed weights)
#   2. patch_tokenizer.py  — replace tokenizer, verify config.json updated
#   3. eval_roundtrip.py   — PASS (identical) and FAIL (perturbed weights)
#   4. Shell script arg validation — each script exits 1 on missing required args
#
# Usage:
#   bash test.sh [--python /path/to/python]
#
# Default:
#   --python  ../megatron_hf_conversion/.venv/bin/python3

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-$SCRIPT_DIR/../megatron_hf_conversion/.venv/bin/python3}"
TOKENIZER="${TOKENIZER:-$SCRIPT_DIR/../Megatron-Bridge-utils/tokenizers/Qwen/Qwen3-0.6B}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --python)    PYTHON="$2";    shift 2 ;;
        --tokenizer) TOKENIZER="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

PASS=0; FAIL=0

check() {
    local label="$1"; shift
    if "$@"; then
        echo "  [PASS] $label"
        PASS=$((PASS + 1))
    else
        echo "  [FAIL] $label"
        FAIL=$((FAIL + 1))
    fi
}

check_fail() {
    local label="$1"; shift
    if ! "$@" 2>/dev/null; then
        echo "  [PASS] $label (correctly rejected)"
        PASS=$((PASS + 1))
    else
        echo "  [FAIL] $label (should have failed but did not)"
        FAIL=$((FAIL + 1))
    fi
}

TMPDIR="$(mktemp -d)"
trap "rm -rf $TMPDIR" EXIT

MODEL_A="$TMPDIR/model_a"
MODEL_B="$TMPDIR/model_b"
MODEL_COPY="$TMPDIR/model_a_copy"
MODEL_PATCHED="$TMPDIR/model_patched"

# ── Build two tiny models in-process ─────────────────────────────────────────
echo "========================================"
echo " megatron-hf-converter smoke tests"
echo "  python    : $PYTHON"
echo "  tokenizer : $TOKENIZER"
echo "  tmp dir   : $TMPDIR"
echo "========================================"
echo ""
echo "=== Setup: creating tiny Llama models ==="

"$PYTHON" - <<PYEOF
import torch, pathlib, shutil
from transformers import LlamaConfig, LlamaForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("$TOKENIZER", trust_remote_code=True)
VOCAB = len(tok)

def tiny_llama():
    cfg = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
    )
    return LlamaForCausalLM(cfg)

print("  Creating model A (random weights) ...")
m = tiny_llama()
m.save_pretrained("$MODEL_A")

print("  Copying model A → model_copy ...")
shutil.copytree("$MODEL_A", "$MODEL_COPY")

print("  Creating model B (different random weights) ...")
tiny_llama().save_pretrained("$MODEL_B")

print("  Saving tokenizer to model dirs ...")
tok = AutoTokenizer.from_pretrained("$TOKENIZER", trust_remote_code=True)
tok.save_pretrained("$MODEL_A")
tok.save_pretrained("$MODEL_B")
tok.save_pretrained("$MODEL_COPY")

# Patch test target: model dir with wrong vocab_size so patch_tokenizer.py has
# something meaningful to update (1000 → actual tokenizer vocab size).
import json
pathlib.Path("$MODEL_PATCHED").mkdir()
wrong_cfg = {
    "model_type": "llama", "vocab_size": 1000,
    "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": None,
}
(pathlib.Path("$MODEL_PATCHED") / "config.json").write_text(json.dumps(wrong_cfg, indent=2))

print("  Setup done.")
PYEOF

echo ""

# ── 1. compare_weights.py ────────────────────────────────────────────────────
echo "=== 1. compare_weights.py ==="

check "identical models → PASS" \
    "$PYTHON" "$SCRIPT_DIR/compare_weights.py" \
        --original  "$MODEL_A" \
        --converted "$MODEL_COPY"

check_fail "different random models → FAIL (mismatch detected)" \
    "$PYTHON" "$SCRIPT_DIR/compare_weights.py" \
        --original  "$MODEL_A" \
        --converted "$MODEL_B"

check_fail "missing --original → exits 1" \
    "$PYTHON" "$SCRIPT_DIR/compare_weights.py" --converted "$MODEL_B"

check "--verbose flag accepted" \
    "$PYTHON" "$SCRIPT_DIR/compare_weights.py" \
        --original  "$MODEL_A" \
        --converted "$MODEL_COPY" \
        --verbose

echo ""

# ── 2. patch_tokenizer.py ────────────────────────────────────────────────────
echo "=== 2. patch_tokenizer.py ==="

ORIG_VOCAB=$("$PYTHON" -c "import json; print(json.load(open('$MODEL_PATCHED/config.json'))['vocab_size'])")

check "patch tokenizer succeeds" \
    "$PYTHON" "$SCRIPT_DIR/patch_tokenizer.py" \
        --hf-path        "$MODEL_PATCHED" \
        --tokenizer-path "$TOKENIZER"

NEW_VOCAB=$("$PYTHON" -c "import json; print(json.load(open('$MODEL_PATCHED/config.json'))['vocab_size'])")

check "config.json vocab_size updated (was $ORIG_VOCAB, now $NEW_VOCAB)" \
    test "$ORIG_VOCAB" != "$NEW_VOCAB"

check "tokenizer.json written" \
    test -f "$MODEL_PATCHED/tokenizer.json"

check_fail "nonexistent --hf-path → exit 1" \
    "$PYTHON" "$SCRIPT_DIR/patch_tokenizer.py" \
        --hf-path /nonexistent/path \
        --tokenizer-path "$TOKENIZER"

echo ""

# ── 3. eval_roundtrip.py ─────────────────────────────────────────────────────
echo "=== 3. eval_roundtrip.py ==="

check "identical models → PASS (logits match)" \
    "$PYTHON" "$SCRIPT_DIR/eval_roundtrip.py" \
        --original       "$MODEL_A" \
        --converted      "$MODEL_COPY" \
        --max-new-tokens 5 \
        --dtype          fp32

check_fail "different models → FAIL (logits differ)" \
    "$PYTHON" "$SCRIPT_DIR/eval_roundtrip.py" \
        --original       "$MODEL_A" \
        --converted      "$MODEL_B" \
        --max-new-tokens 0 \
        --dtype          fp32

check "--max-new-tokens 0 skips generation (no crash)" \
    "$PYTHON" "$SCRIPT_DIR/eval_roundtrip.py" \
        --original       "$MODEL_A" \
        --converted      "$MODEL_COPY" \
        --max-new-tokens 0

echo ""

# ── 4. Shell script argument validation ──────────────────────────────────────
echo "=== 4. Shell script argument validation ==="

check_fail "hf_to_megatron.sh: missing --hf-model → exit 1" \
    bash "$SCRIPT_DIR/hf_to_megatron.sh" --megatron-path /tmp/x

check_fail "hf_to_megatron.sh: missing --megatron-path → exit 1" \
    bash "$SCRIPT_DIR/hf_to_megatron.sh" --hf-model mymodel

check_fail "megatron_to_hf.sh: missing --hf-model → exit 1" \
    bash "$SCRIPT_DIR/megatron_to_hf.sh" --megatron-path /tmp/x --hf-out /tmp/y

check_fail "megatron_to_hf.sh: existing --hf-out → exit 1" \
    bash "$SCRIPT_DIR/megatron_to_hf.sh" \
        --megatron-path /tmp/x \
        --hf-out        "$MODEL_A" \
        --hf-model      mymodel

check_fail "megatron_to_hf_no_bridge.sh: missing --tokenizer → exit 1" \
    bash "$SCRIPT_DIR/megatron_to_hf_no_bridge.sh" \
        --megatron-path /tmp/x \
        --hf-out /tmp/y

check_fail "roundtrip_test.sh: missing --hf-out → exit 1" \
    bash "$SCRIPT_DIR/roundtrip_test.sh" \
        --hf-model      mymodel \
        --megatron-path /tmp/x

check "--help for all scripts exits 0" \
    bash -c "
        bash '$SCRIPT_DIR/hf_to_megatron.sh' --help &&
        bash '$SCRIPT_DIR/megatron_to_hf.sh' --help &&
        bash '$SCRIPT_DIR/megatron_to_hf_no_bridge.sh' --help &&
        bash '$SCRIPT_DIR/roundtrip_test.sh' --help
    "

echo ""

# ── Summary ──────────────────────────────────────────────────────────────────
echo "========================================"
echo " Results: $PASS passed, $FAIL failed"
echo "========================================"
[[ $FAIL -eq 0 ]] && exit 0 || exit 1

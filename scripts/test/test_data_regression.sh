#!/bin/bash
#
# Regression test for data preprocessing scripts.
#
# Modes:
#   generate <output_root>  — run all bank-generating scripts, save to <output_root>/
#   diff <before> <after>   — diff all JSONL files between two directories
#
# Usage:
#   # Before refactoring (from the original repo):
#   bash scripts/test/test_data_regression.sh generate dataset/verification/before
#
#   # After refactoring (from the worktree):
#   bash scripts/test/test_data_regression.sh generate dataset/verification/after
#
#   # Compare:
#   bash scripts/test/test_data_regression.sh diff dataset/verification/before dataset/verification/after

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON="$HOME/miniconda3/envs/event/bin/python"
GEN_FAILURES=0

NEOQA_DATA="$PROJECT_ROOT/dataset/neoqa_context-ablation"
WIKI2_DATA="$PROJECT_ROOT/baseline/long-context-multihop/data/base/2wiki_2ndhalfvalid_adtldocs.json"

# ─────────────────────────── generate mode ───────────────────────────

run_script() {
    # Run a script, log failures but don't abort
    local label="$1"; shift
    echo "[$(date +%H:%M:%S)] $label..."
    if "$@"; then
        echo "  OK: $label"
    else
        echo "  FAIL: $label (exit $?)"
        GEN_FAILURES=$((GEN_FAILURES + 1))
    fi
}

generate() {
    local OUT_ROOT="$1"
    mkdir -p "$OUT_ROOT"
    GEN_FAILURES=0

    echo "============================================================"
    echo "Generating regression data to: $OUT_ROOT"
    echo "============================================================"

    # 1. NeoQA standard bank (18-doc)
    if [ -d "$NEOQA_DATA" ]; then
        run_script "NeoQA bank" \
            $PYTHON "$PROJECT_ROOT/src/data_pre/preprocess_neoqa_bank.py" \
            --data_path "$NEOQA_DATA" \
            --output_dir "$OUT_ROOT/neoqa_bank" \
            --num_docs 18 --seed 42
    else
        echo "SKIP: NeoQA data not found at $NEOQA_DATA"
    fi

    # 2. NeoQA random bank (18-doc)
    if [ -d "$NEOQA_DATA" ]; then
        run_script "NeoQA random bank" \
            $PYTHON "$PROJECT_ROOT/src/data_pre/preprocess_neoqa_random_bank.py" \
            --data_path "$NEOQA_DATA" \
            --output_dir "$OUT_ROOT/neoqa_random_bank" \
            --num_docs 18 --seed 42
    else
        echo "SKIP: NeoQA data not found"
    fi

    # 3. MuSiQue 2-hop bank
    run_script "MuSiQue 2-hop bank" \
        $PYTHON "$PROJECT_ROOT/src/data_pre/preprocess_musique_bank.py" \
        --output_dir "$OUT_ROOT/musique_bank" \
        --num_docs 18 --seed 42

    # 4. MuSiQue 3/4-hop ordered bank
    run_script "MuSiQue ordered bank (3-hop + 4-hop)" \
        $PYTHON "$PROJECT_ROOT/src/data_pre/preprocess_musique_bank_3_4hop.py" \
        --output_dir "$OUT_ROOT/musique_bank_ordered" \
        --seed 42

    # 5. 2Wiki 2-hop bank (comparison, compositional, inference)
    if [ -f "$WIKI2_DATA" ]; then
        run_script "2Wiki 2-hop bank" \
            $PYTHON "$PROJECT_ROOT/src/data_pre/preprocess_2wiki_bank.py" \
            --input_path "$WIKI2_DATA" \
            --output_dir "$OUT_ROOT/2wiki_bank" \
            --num_docs 18 --seed 42
    else
        echo "SKIP: 2Wiki data not found at $WIKI2_DATA"
    fi

    # 6. 2Wiki 4-hop bank (bridge_comparison)
    if [ -f "$WIKI2_DATA" ]; then
        run_script "2Wiki 4-hop bank" \
            $PYTHON "$PROJECT_ROOT/src/data_pre/preprocess_2wiki_bank_4hop.py" \
            --input_path "$WIKI2_DATA" \
            --output_dir "$OUT_ROOT/2wiki_bank_4hop" \
            --num_docs 18 --seed 42
    else
        echo "SKIP: 2Wiki data not found"
    fi

    echo "============================================================"
    echo "Generation complete. Output in: $OUT_ROOT"
    if [ $GEN_FAILURES -gt 0 ]; then
        echo "WARNING: $GEN_FAILURES script(s) failed"
    fi
    echo "============================================================"
}

# ─────────────────────────── diff mode ───────────────────────────────

diff_dirs() {
    local BEFORE="$1"
    local AFTER="$2"
    local PASS=0
    local FAIL=0
    local SKIP=0

    echo "============================================================"
    echo "Comparing: $BEFORE  vs  $AFTER"
    echo "============================================================"

    for before_file in $(find "$BEFORE" -name "*.jsonl" | sort); do
        rel_path="${before_file#$BEFORE/}"
        after_file="$AFTER/$rel_path"

        if [ ! -f "$after_file" ]; then
            echo "MISSING: $rel_path (not in after)"
            SKIP=$((SKIP + 1))
            continue
        fi

        if diff -q "$before_file" "$after_file" > /dev/null 2>&1; then
            echo "PASS: $rel_path"
            PASS=$((PASS + 1))
        else
            echo "FAIL: $rel_path"
            # Show first few differing lines
            diff "$before_file" "$after_file" | head -20
            FAIL=$((FAIL + 1))
        fi
    done

    # Check for extra files in after
    for after_file in $(find "$AFTER" -name "*.jsonl" | sort); do
        rel_path="${after_file#$AFTER/}"
        before_file="$BEFORE/$rel_path"
        if [ ! -f "$before_file" ]; then
            echo "EXTRA: $rel_path (only in after)"
            SKIP=$((SKIP + 1))
        fi
    done

    echo "============================================================"
    echo "Results: $PASS passed, $FAIL failed, $SKIP skipped"
    echo "============================================================"

    if [ $FAIL -gt 0 ]; then
        exit 1
    fi
}

# ─────────────────────────── main ────────────────────────────────────

case "${1:-}" in
    generate)
        if [ -z "${2:-}" ]; then
            echo "Usage: $0 generate <output_root>"
            exit 1
        fi
        generate "$2"
        ;;
    diff)
        if [ -z "${2:-}" ] || [ -z "${3:-}" ]; then
            echo "Usage: $0 diff <before_dir> <after_dir>"
            exit 1
        fi
        diff_dirs "$2" "$3"
        ;;
    *)
        echo "Usage: $0 {generate|diff} [args...]"
        echo "  generate <output_root>       Run all scripts, save to output_root/"
        echo "  diff <before_dir> <after_dir> Compare JSONL files"
        exit 1
        ;;
esac

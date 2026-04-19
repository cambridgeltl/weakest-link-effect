#!/bin/bash
#
# MuSiQue 2-hop Experiments via DashScope Cloud API (Qwen2.5-72B-Instruct)
#
# Reduced experiment set for rebuttal (reviewer: larger model results)
#
# Spread: 3 buckets × 3 distances × 2 modes (na,matched) = 18 configs × 600 = 10,800 calls
# Cross:  2 pairs × 2 local-indices × 2 modes (na,matched) = 8 configs × 600 = 4,800 calls
#
# Total: 26 configs × 600 = ~15,600 API calls
#
# Prerequisites:
#   export DASHSCOPE_API_KEY=sk-xxx
#
# Usage:
#   ./scripts/infer/run_musique_dashscope_72b.sh [--foreground]
#

set -e

# ============================================================================
# Configuration
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
MODEL="Qwen2.5-72B-Instruct"
PYTHON="$HOME/miniconda3/envs/event/bin/python"
SPREAD_SCRIPT=(-m src.infer.entity.run_inference --experiment spread)
CROSS_SCRIPT=(-m src.infer.entity.run_inference --experiment cross)
BANK_FILE="dataset/processed_musique_bank/musique_bank_18docs.jsonl"
API_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
LOG_DIR="$PROJECT_ROOT/tmp"

# Experiment parameters (reduced for rebuttal)
NUM_SAMPLES=600
SPREAD_DISTANCES="1,3,5"
CROSS_LOCAL_INDICES="0,3"
CROSS_PAIRS="beginning-midsection,beginning-tail"
MODES="na,matched"
MAX_TOKENS=3000
TEMPERATURE=0.0
SEED=42
PROMPT_ID=0
NUM_THREADS=15   # Cloud API supports high concurrency

# Results directories
SPREAD_RESULTS_DIR="results/musique/2hop/spread"
CROSS_RESULTS_DIR="results/musique/2hop/cross"

RUN_FOREGROUND=false

# Parse command line arguments
while [ $# -gt 0 ]; do
    case $1 in
        --foreground)
            RUN_FOREGROUND=true
            shift
            ;;
        --num-samples)
            NUM_SAMPLES="$2"
            shift 2
            ;;
        --num-threads)
            NUM_THREADS="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Run MuSiQue 2-hop experiments with Qwen2.5-72B-Instruct via DashScope API"
            echo ""
            echo "Options:"
            echo "  --foreground       Run in foreground (default: background)"
            echo "  --num-samples N    Number of samples per config (default: 600)"
            echo "  --num-threads N    Number of concurrent threads (default: 15)"
            echo "  -h, --help         Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# ============================================================================
# Validation
# ============================================================================
if [ -z "$DASHSCOPE_API_KEY" ]; then
    echo "ERROR: DASHSCOPE_API_KEY is not set."
    echo "  export DASHSCOPE_API_KEY=sk-xxx"
    exit 1
fi

if [ ! -f "$BANK_FILE" ]; then
    echo "ERROR: Bank file not found: $BANK_FILE"
    exit 1
fi

# Log file setup
LOG_PREFIX="qwen25_72b_musique_dashscope"
MASTER_LOG="$LOG_DIR/${LOG_PREFIX}_master.log"
SPREAD_LOG="$LOG_DIR/${LOG_PREFIX}_spread.log"
CROSS_LOG="$LOG_DIR/${LOG_PREFIX}_cross.log"

# ============================================================================
# Main run function
# ============================================================================
run_experiments() {

mkdir -p "$LOG_DIR"

echo "================================================================================"
echo "MuSiQue 2-HOP EXPERIMENTS: $MODEL (DashScope Cloud API)"
echo "================================================================================"
echo "Model:           $MODEL"
echo "API URL:         $API_URL"
echo "Bank file:       $BANK_FILE"
echo "Num samples:     $NUM_SAMPLES"
echo "Num threads:     $NUM_THREADS"
echo "Modes:           $MODES"
echo ""
echo "Spread:          distances=$SPREAD_DISTANCES, buckets=beginning,midsection,tail"
echo "Cross:           pairs=$CROSS_PAIRS, local-indices=$CROSS_LOCAL_INDICES"
echo ""
echo "Results:"
echo "  Spread -> $SPREAD_RESULTS_DIR/$MODEL/"
echo "  Cross  -> $CROSS_RESULTS_DIR/$MODEL/"
echo ""
echo "Started at: $(date)"
echo "================================================================================"
echo ""

# ============================================================================
# PHASE 1: CROSS-BUCKET EXPERIMENTS (priority: proves Weakest Link Law)
# ============================================================================
echo "================================================================================"
echo "PHASE 1: CROSS-BUCKET EXPERIMENTS (Weakest Link Law)"
echo "================================================================================"

CROSS_CMD=(
    "$PYTHON" "${CROSS_SCRIPT[@]}"
    --bank-file "$BANK_FILE"
    --model "$MODEL"
    --api-url "$API_URL"
    --pairs "$CROSS_PAIRS"
    --local-indices "$CROSS_LOCAL_INDICES"
    --max-tokens "$MAX_TOKENS"
    --temperature "$TEMPERATURE"
    --prompt-id "$PROMPT_ID"
    --seed "$SEED"
    --modes "$MODES"
    --results-dir "$CROSS_RESULTS_DIR"
    --num-threads "$NUM_THREADS"
    --num-samples "$NUM_SAMPLES"
)

echo "Command:"
printf '    '
printf '%q ' "${CROSS_CMD[@]}"
printf '\n\n'

"${CROSS_CMD[@]}" > "$CROSS_LOG" 2>&1
cross_status=$?

if [ $cross_status -eq 0 ]; then
    echo "  ✓ Cross experiments completed successfully"
else
    echo "  ✗ Cross experiments failed! Check log: $CROSS_LOG"
    echo "  Last 20 lines of log:"
    tail -20 "$CROSS_LOG"
    exit 1
fi

echo ""

# ============================================================================
# PHASE 2: SPREAD EXPERIMENTS (distance invariance within bucket)
# ============================================================================
echo "================================================================================"
echo "PHASE 2: SPREAD EXPERIMENTS (distance invariance)"
echo "================================================================================"

SPREAD_CMD=(
    "$PYTHON" "${SPREAD_SCRIPT[@]}"
    --bank-file "$BANK_FILE"
    --model "$MODEL"
    --api-url "$API_URL"
    --groups "beginning,midsection,tail"
    --distances "$SPREAD_DISTANCES"
    --max-tokens "$MAX_TOKENS"
    --temperature "$TEMPERATURE"
    --prompt-id "$PROMPT_ID"
    --seed "$SEED"
    --modes "$MODES"
    --results-dir "$SPREAD_RESULTS_DIR"
    --num-threads "$NUM_THREADS"
    --num-samples "$NUM_SAMPLES"
)

echo "Command:"
printf '    '
printf '%q ' "${SPREAD_CMD[@]}"
printf '\n\n'

"${SPREAD_CMD[@]}" > "$SPREAD_LOG" 2>&1
spread_status=$?

if [ $spread_status -eq 0 ]; then
    echo "  ✓ Spread experiments completed successfully"
else
    echo "  ✗ Spread experiments failed! Check log: $SPREAD_LOG"
    echo "  Last 20 lines of log:"
    tail -20 "$SPREAD_LOG"
    exit 1
fi

echo ""

# ============================================================================
# SUMMARY
# ============================================================================
echo "================================================================================"
echo "ALL EXPERIMENTS COMPLETED!"
echo "================================================================================"
echo "Finished at: $(date)"
echo ""
echo "Results:"
echo "  Spread: $SPREAD_RESULTS_DIR/$MODEL/"
echo "  Cross:  $CROSS_RESULTS_DIR/$MODEL/"
echo ""
echo "Logs:"
echo "  Spread: $SPREAD_LOG"
echo "  Cross:  $CROSS_LOG"
echo "================================================================================"

}

# ============================================================================
# Launch
# ============================================================================
if [ "$RUN_FOREGROUND" = true ]; then
    run_experiments
else
    echo "Starting experiments in background..."
    mkdir -p "$LOG_DIR"
    (run_experiments) > "$MASTER_LOG" 2>&1 &
    RUN_PID=$!
    echo "✅ Background run started (PID: $RUN_PID)"
    echo "   Model: $MODEL"
    echo "   Master log: $MASTER_LOG"
    echo "   Spread log: $SPREAD_LOG"
    echo "   Cross log:  $CROSS_LOG"
    echo ""
    echo "Use \"tail -f $MASTER_LOG\" to follow progress"
    echo "Use \"tail -f $SPREAD_LOG\" to follow spread progress"
    exit 0
fi

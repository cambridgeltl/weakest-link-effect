#!/bin/bash
#
# Multi-Attention Experiments - Qwen2.5-7B (Cross-Timeline / Random Bank)
#
# Usage:
#   ./scripts/infer/run_qwen2_5_neoqa_random.sh --port <VLLM_PORT>
#

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
MODEL="Qwen2.5-7B-Instruct"
PYTHON="$HOME/miniconda3/envs/event/bin/python"
SPREAD_SCRIPT=(-m src.infer.event.run_inference --experiment spread)
CROSS_SCRIPT=(-m src.infer.event.run_inference --experiment cross)

# --- NEW DATA AND RESULT PATHS ---
BANK_FILE="$PROJECT_ROOT/dataset/processed_neoqa_bank_random/neoqa_random_bank_18docs.jsonl"
SPREAD_RESULTS_DIR="results_random/neoqa_spread"
CROSS_RESULTS_DIR="results_random/neoqa_cross"
# ---------------------------------

API_URL="http://localhost:8000/v1"
LOG_DIR="$PROJECT_ROOT/tmp_random"
MODES="na,matched,unmatched"

# Experiment parameters
MAX_TOKENS=3000
TEMPERATURE=0.0
NUM_THREADS=20
SEED=42

# Parse port
while [ $# -gt 0 ]; do
    case $1 in
        --port)
            API_URL="http://localhost:$2/v1"
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done

set -e
mkdir -p "$LOG_DIR"
MODEL_LOG_NAME="qwen2_5_7b_random"
MASTER_LOG="$LOG_DIR/${MODEL_LOG_NAME}_master.log"

run_experiments() {
    echo "Starting Qwen2.5-7B-Instruct with Random Bank..."
    
    # SPREAD
    $PYTHON "${SPREAD_SCRIPT[@]}" \
        --bank-file "$BANK_FILE" \
        --model "$MODEL" \
        --api-url "$API_URL" \
        --groups "beginning,midsection,tail" \
        --distances "1,2,3,4,5" \
        --modes "$MODES" \
        --results-dir "$SPREAD_RESULTS_DIR" \
        --num-threads "$NUM_THREADS"

    # CROSS
    $PYTHON "${CROSS_SCRIPT[@]}" \
        --bank-file "$BANK_FILE" \
        --model "$MODEL" \
        --api-url "$API_URL" \
        --local-indices "0,1,2,3,4,5" \
        --results-dir "$CROSS_RESULTS_DIR" \
        --num-threads "$NUM_THREADS"
}

echo "Running in foreground..."
run_experiments

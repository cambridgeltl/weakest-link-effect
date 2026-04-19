#!/bin/bash
#
# Multi-Attention Experiments - Qwen3-8B (API Mode)
# Runs all spread and cross-bucket experiments using the API runners
#
# Usage:
#   ./scripts/infer/run_qwen3_neoqa.sh
#
# Options:
#   --api-url URL          API base URL (default: http://localhost:8000/v1)
#   --enable-thinking      Enable thinking/reasoning mode
#   --port PORT            Shortcut: set API URL to http://localhost:PORT/v1
#
# Prerequisites:
#   - vLLM server must be running with Qwen3/Qwen3-8B model
#   - Bank file must exist at dataset/processed_neoqa_bank/neoqa_bank_18docs.jsonl
#

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
MODEL="Qwen3-8B"  # Canonical short name, will be mapped to full name "Qwen/Qwen3-8B" by scripts
PYTHON="$HOME/miniconda3/envs/event/bin/python"
SPREAD_SCRIPT=(-m src.infer.event.run_inference --experiment spread)
CROSS_SCRIPT=(-m src.infer.event.run_inference --experiment cross)
BANK_FILE="dataset/processed_neoqa_bank/neoqa_bank_18docs.jsonl"
API_URL="http://localhost:8000/v1"
API_URL_EXPLICIT=false  # Track if user explicitly set API URL

LOG_DIR="$PROJECT_ROOT/tmp"
ENABLE_THINKING=false
RUN_FOREGROUND=false
REVERSE_ORDER=false
MODES="na,matched,unmatched"  # Default modes: na, matched, unmatched (or any combination)
# Results directories will be set based on ENABLE_THINKING flag

# Experiment parameters
MAX_TOKENS=3000
TEMPERATURE=0.0
NUM_THREADS=5  # Reduced to 5 for maximum stability and to minimize timeout errors
SEED=42

# Parse command line arguments
while [ $# -gt 0 ]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --api-url)
            API_URL="$2"
            API_URL_EXPLICIT=true
            shift 2
            ;;
        --port)
            API_URL="http://localhost:$2/v1"
            API_URL_EXPLICIT=true
            shift 2
            ;;
        --enable-thinking)
            ENABLE_THINKING=true
            shift
            ;;
        --reverse)
            REVERSE_ORDER=true
            shift
            ;;
        --modes)
            MODES="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --model MODEL          Model name (default: Qwen3-8B)"
            echo "  --api-url URL          API base URL (default: http://localhost:8000/v1)"
            echo "  --port PORT            Shortcut: set API URL to http://localhost:PORT/v1"
            echo "  --enable-thinking      Enable thinking/reasoning mode"
            echo "  --reverse              Run experiments in reverse order (from end to beginning)"
            echo "  --modes MODES          Comma-separated modes (default: na,matched)"
            echo "                         Options: na, matched, unmatched, or combinations"
            echo "                         Example: --modes \"na,matched,unmatched\""
            echo "  -h, --help             Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# 'set -e' makes the script exit immediately if any command exits with a non-zero status.
set -e
# Use different log files for reasoning vs non-reasoning mode and model name
if [ "$ENABLE_THINKING" = true ]; then
    LOG_SUFFIX="reason"
else
    LOG_SUFFIX="nonreason"
fi
# Convert model name to lowercase and replace special characters for filename
MODEL_LOG_NAME=$(echo "$MODEL" | tr '[:upper:]' '[:lower:]' | tr '/' '_' | tr '-' '_')
MASTER_LOG="$LOG_DIR/${MODEL_LOG_NAME}_neoqa_${LOG_SUFFIX}_master.log"
PID_FILE="$LOG_DIR/${MODEL_LOG_NAME}_neoqa_${LOG_SUFFIX}.pid"
SPREAD_LOG_PATH="$LOG_DIR/${MODEL_LOG_NAME}_neoqa_${LOG_SUFFIX}_spread.log"
CROSS_LOG_PATH="$LOG_DIR/${MODEL_LOG_NAME}_neoqa_${LOG_SUFFIX}_cross.log"

run_experiments() {
# Adjust max_tokens, results directory, num_threads, and default port for reasoning mode
if [ "$ENABLE_THINKING" = true ]; then
    MAX_TOKENS=10000
    NUM_THREADS=8  # Lower threads for thinking mode to prevent OOM
    SPREAD_RESULTS_DIR="results_reason/neoqa/same_timeline/spread"
    CROSS_RESULTS_DIR="results_reason/neoqa/same_timeline/cross"
    # Only change to port 8001 if user didn't explicitly set the API URL
    if [ "$API_URL_EXPLICIT" = false ] && [ "$API_URL" = "http://localhost:8000/v1" ]; then
        API_URL="http://localhost:8001/v1"
        echo "⚠️  Reasoning mode enabled: defaulting to port 8001"
    fi
    echo "⚠️  Reasoning mode enabled: increasing max_tokens to $MAX_TOKENS"
    echo "⚠️  Reasoning mode enabled: setting num_threads to $NUM_THREADS"
    echo "⚠️  Results will be saved to: $SPREAD_RESULTS_DIR and $CROSS_RESULTS_DIR"
else
    NUM_THREADS=20  # Higher threads for non-thinking mode
    SPREAD_RESULTS_DIR="results/neoqa/same_timeline/spread"
    CROSS_RESULTS_DIR="results/neoqa/same_timeline/cross"
    echo "ℹ️  Non-thinking mode: setting num_threads to $NUM_THREADS"
fi

export WANDB_MODE=disabled

# Create log directory
mkdir -p "$LOG_DIR"

echo "================================================================================"
echo "NeoQA EXPERIMENTS: $MODEL (API MODE)"
echo "================================================================================"
echo "Model: $MODEL"
echo "Bank file: $BANK_FILE"
echo "API URL: $API_URL"
echo "Enable thinking: $ENABLE_THINKING"
echo "Modes: $MODES"
echo "Max tokens: $MAX_TOKENS"
echo "Num threads: $NUM_THREADS"
echo "Results dir: $SPREAD_RESULTS_DIR and $CROSS_RESULTS_DIR"
echo "Started at: $(date)"
echo "================================================================================"
echo ""

# Check if bank file exists
if [ ! -f "$BANK_FILE" ]; then
    echo "ERROR: Bank file not found: $BANK_FILE"
    exit 1
fi

# Check if API server is running
echo "[$(date)] Checking API server..."
# Extract port from API_URL (e.g., http://localhost:8001/v1 -> 8001)
API_PORT=$(echo "$API_URL" | sed -n 's|.*:\([0-9]*\)/.*|\1|p')
if [ -z "$API_PORT" ]; then
    API_PORT=8000  # Default port
fi

# Try health endpoint
HEALTH_URL="http://localhost:${API_PORT}/health"
if ! curl -s "$HEALTH_URL" > /dev/null 2>&1; then
    # Try API endpoint as fallback
if ! curl -s "$API_URL" > /dev/null 2>&1; then
        echo "ERROR: API server is not running on port $API_PORT"
        echo "   Expected URL: $API_URL"
        echo "   Health check: $HEALTH_URL"
        echo "Please start the vLLM server first with Qwen3/Qwen3-8B model"
        exit 1
    fi
fi
echo "  ✓ API server is ready on port $API_PORT"
echo ""

# ============================================================================
# SPREAD EXPERIMENTS
# ============================================================================
echo "================================================================================"
echo "PHASE 1: SPREAD EXPERIMENTS"
echo "================================================================================"
echo "[$(date)] Starting spread experiments..."
echo "  Groups: beginning, midsection, tail"
echo "  Distances: 1, 2, 3, 4, 5"
echo "  Modes: $MODES"
echo "  Expected output (full): 60 files (3 groups × 5 distances × 4 modes)"
echo ""

SPREAD_LOG="$SPREAD_LOG_PATH"
SPREAD_CMD="$PYTHON \"$SPREAD_SCRIPT\" \
    --bank-file \"$BANK_FILE\" \
    --model \"$MODEL\" \
    --api-url \"$API_URL\" \
    --groups \"beginning,midsection,tail\" \
    --distances \"1,2,3,4,5\" \
    --modes \"$MODES\" \
    --max-tokens \"$MAX_TOKENS\" \
    --temperature \"$TEMPERATURE\" \
    --num-threads \"$NUM_THREADS\" \
    --seed \"$SEED\" \
    --results-dir \"$SPREAD_RESULTS_DIR\""
if [ "$ENABLE_THINKING" = true ]; then
    SPREAD_CMD="$SPREAD_CMD --enable-thinking"
fi

eval $SPREAD_CMD > "$SPREAD_LOG" 2>&1

if [ $? -eq 0 ]; then
    echo "  ✓ Spread experiments completed successfully"
    echo "  Log: $SPREAD_LOG"
else
    echo "  ✗ Spread experiments failed! Check log: $SPREAD_LOG"
    exit 1
fi

echo ""
echo "[$(date)] Spread experiments finished"
echo ""

# ============================================================================
# PHASE 2: CROSS-BUCKET EXPERIMENTS
# ============================================================================
echo "================================================================================"
echo "PHASE 2: CROSS-BUCKET EXPERIMENTS"
echo "================================================================================"
echo "[$(date)] Starting cross-bucket experiments..."
echo "  Bucket pairs: beginning-midsection, beginning-tail, midsection-tail"
echo "  Local indices: 0, 1, 2, 3, 4, 5"
echo "  Modes: $MODES (3 variants: gold1_mirror, gold2_mirror, random)"
echo "  Expected output: 90 files (3 pairs × 6 indices × 5 modes)"
echo ""

CROSS_LOG="$CROSS_LOG_PATH"
CROSS_CMD="$PYTHON \"$CROSS_SCRIPT\" \
    --bank-file \"$BANK_FILE\" \
    --model \"$MODEL\" \
    --api-url \"$API_URL\" \
    --local-indices \"0,1,2,3,4,5\" \
    --max-tokens \"$MAX_TOKENS\" \
    --temperature \"$TEMPERATURE\" \
    --num-threads \"$NUM_THREADS\" \
    --seed \"$SEED\" \
    --results-dir \"$CROSS_RESULTS_DIR\""   

if [ "$ENABLE_THINKING" = true ]; then
    CROSS_CMD="$CROSS_CMD --enable-thinking"
fi

eval $CROSS_CMD > "$CROSS_LOG" 2>&1

if [ $? -eq 0 ]; then
    echo "  ✓ Cross-bucket experiments completed successfully"
    echo "  Log: $CROSS_LOG"
else
    echo "  ✗ Cross-bucket experiments failed! Check log: $CROSS_LOG"
    exit 1
fi

echo ""
echo "[$(date)] Cross-bucket experiments finished"
echo ""

# ============================================================================
# SUMMARY
# ============================================================================
echo "================================================================================"
echo "ALL EXPERIMENTS COMPLETED!"
echo "================================================================================"
echo "Finished at: $(date)"
echo ""
echo "Results location:"
echo "  Spread: $SPREAD_RESULTS_DIR/$MODEL/ (expected: 60 files)"
echo "  Cross:  $CROSS_RESULTS_DIR/$MODEL/ (expected: 90 files)"
echo ""
echo "Total experiment scope:"
echo "  Spread: 60 configurations × 402 samples = 24,120 inferences"
echo "  Cross:  90 configurations × 402 samples = 36,180 inferences"
echo "  Grand Total: 150 configurations × 402 samples = 60,300 inferences"
echo ""
echo "Logs:"
echo "  Spread: $SPREAD_LOG"
echo "  Cross:  $CROSS_LOG"
echo "================================================================================"


}

echo "============================"
echo "NeoQA run finished"
echo "============================"

if [ "$RUN_FOREGROUND" = true ]; then
    run_experiments
else
    echo "Starting NeoQA experiments in background..."
    mkdir -p "$LOG_DIR"
    (run_experiments) > "$MASTER_LOG" 2>&1 &
    RUN_PID=$!
    echo "✅ Background run started (PID: $RUN_PID)"
    echo "   Master log: $MASTER_LOG"
    echo "   Spread log: $SPREAD_LOG_PATH"
    echo "   Cross log: $CROSS_LOG_PATH"
    echo ""
    echo $RUN_PID > "$PID_FILE"
    echo "   PID saved to: $PID_FILE"
    echo "Use \"tail -f $MASTER_LOG\" to follow progress"
    exit 0
fi

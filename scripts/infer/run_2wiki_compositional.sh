#!/bin/bash
#
# 2WikiMultiHopQA Compositional Experiments (API Mode)
# Runs spread (distance 1,3,5) and cross-bucket (local-idx 0,3,5) experiments
#
# Usage:
#   ./scripts/infer/run_2wiki_compositional.sh --model Ministral-8B-Instruct [OPTIONS]
#
# Options:
#   --model MODEL          Model name (REQUIRED)
#   --api-url URL          API base URL (default: http://localhost:8000/v1)
#   --port PORT            Shortcut: set API URL to http://localhost:PORT/v1
#   --enable-thinking      Enable thinking/reasoning mode
#   --modes MODES          Comma-separated modes (default: na,matched,unmatched)
#   --reverse              Run experiments in reverse order
#   --foreground           Run in foreground instead of background
#   --results-root DIR     Root directory for 2wiki_spread / 2wiki_cross (default: results or results_reason)
#
# Prerequisites:
#   - vLLM server must be running with the target model
#   - Bank file must exist at dataset/processed_2wiki_bank/2wiki_bank_compositional_18docs.jsonl
#

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
MODEL=""  # REQUIRED — set via --model
PYTHON="$HOME/miniconda3/envs/event/bin/python"
SPREAD_SCRIPT=(-m src.infer.entity.run_inference --experiment spread)
CROSS_SCRIPT=(-m src.infer.entity.run_inference --experiment cross)
BANK_FILE="dataset/processed_2wiki_bank/2wiki_bank_compositional_18docs.jsonl"
API_URL="http://localhost:8000/v1"
API_URL_EXPLICIT=false
LOG_DIR="$PROJECT_ROOT/tmp"
ENABLE_THINKING=false
RUN_FOREGROUND=false
REVERSE_ORDER=false
MODES="na,matched,unmatched"
# When set, spread/cross outputs go under DIR/2wiki_spread and DIR/2wiki_cross (instead of results/... or results_reason/...)
RESULTS_ROOT=""

# Experiment parameters
SPREAD_DISTANCES="1,3,5"
CROSS_LOCAL_INDICES="0,3,5"
MAX_TOKENS=3000
TEMPERATURE=0.0
SEED=42
PROMPT_ID=0  # Standard MuSiQue prompt (works for 2Wiki compositional)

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
        --foreground)
            RUN_FOREGROUND=true
            shift
            ;;
        --modes)
            MODES="$2"
            shift 2
            ;;
        --distances)
            SPREAD_DISTANCES="$2"
            shift 2
            ;;
        --local-indices)
            CROSS_LOCAL_INDICES="$2"
            shift 2
            ;;
        --prompt-id)
            PROMPT_ID="$2"
            shift 2
            ;;
        --results-root)
            RESULTS_ROOT="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 --model MODEL [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --model MODEL          Model name (REQUIRED, e.g., Ministral-8B-Instruct)"
            echo "  --api-url URL          API base URL (default: http://localhost:8000/v1)"
            echo "  --port PORT            Shortcut: set API URL to http://localhost:PORT/v1"
            echo "  --enable-thinking      Enable thinking/reasoning mode"
            echo "  --reverse              Run experiments in reverse order"
            echo "  --foreground           Run in foreground (default: background)"
            echo "  --modes MODES          Comma-separated modes (default: na,matched,unmatched)"
            echo "  --distances DISTS      Comma-separated spread distances (default: 1,3,5)"
            echo "  --local-indices IDXS   Comma-separated cross local indices (default: 0,3,5)"
            echo "  --prompt-id ID         Prompt template ID (default: 0)"
            echo "  --results-root DIR     Write outputs under DIR/2wiki_spread and DIR/2wiki_cross"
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

# Validate model is set
if [ -z "$MODEL" ]; then
    echo "ERROR: --model is required"
    echo "Usage: $0 --model MODEL [OPTIONS]"
    echo "Example: $0 --model Ministral-8B-Instruct"
    exit 1
fi

# Auto-switch port for thinking mode
AUTO_PORT_SWITCHED=false
if [ "$ENABLE_THINKING" = true ] && [ "$API_URL_EXPLICIT" = false ] && [ "$API_URL" = "http://localhost:8000/v1" ]; then
    API_URL="http://localhost:8001/v1"
    AUTO_PORT_SWITCHED=true
fi

set -e

print_command() {
    printf '    '
    printf '%q ' "$@"
    printf '\n'
}

# Determine API port for logging + health checks
API_PORT=$(echo "$API_URL" | sed -n 's|.*:\([0-9]*\)/.*|\1|p')
if [ -z "$API_PORT" ]; then
    API_PORT=8000
fi

# Log file naming
if [ "$ENABLE_THINKING" = true ]; then
    LOG_SUFFIX="reason"
else
    LOG_SUFFIX="nonreason"
fi
MODEL_LOG_NAME=$(echo "$MODEL" | tr '[:upper:]' '[:lower:]' | tr '/' '_' | tr '-' '_')
RUN_MODE_TAG=$([ "$REVERSE_ORDER" = true ] && echo "rev" || echo "fwd")
LOG_PREFIX="${MODEL_LOG_NAME}_2wiki_comp_${LOG_SUFFIX}_${RUN_MODE_TAG}_port${API_PORT}"
MASTER_LOG="$LOG_DIR/${LOG_PREFIX}_master.log"
PID_FILE="$LOG_DIR/${LOG_PREFIX}.pid"
SPREAD_LOG_PATH="$LOG_DIR/${LOG_PREFIX}_spread.log"
CROSS_LOG_PATH="$LOG_DIR/${LOG_PREFIX}_cross.log"

run_experiments() {
# Adjust settings for reasoning mode
if [ -n "$RESULTS_ROOT" ]; then
    SPREAD_RESULTS_DIR="$RESULTS_ROOT/2wiki/composition/spread"
    CROSS_RESULTS_DIR="$RESULTS_ROOT/2wiki/composition/cross"
    if [ "$ENABLE_THINKING" = true ]; then
        MAX_TOKENS=10000
        NUM_THREADS=15
        if [ "$AUTO_PORT_SWITCHED" = true ]; then
            echo "⚠️  Reasoning mode enabled: defaulting to port $API_PORT"
        fi
        echo "⚠️  Reasoning mode enabled: increasing max_tokens to $MAX_TOKENS"
        echo "⚠️  Reasoning mode enabled: setting num_threads to $NUM_THREADS"
    else
        NUM_THREADS=15
        echo "ℹ️  Non-thinking mode: setting num_threads to $NUM_THREADS"
    fi
elif [ "$ENABLE_THINKING" = true ]; then
    MAX_TOKENS=10000
    NUM_THREADS=15
    SPREAD_RESULTS_DIR="results_reason/2wiki/composition/spread"
    CROSS_RESULTS_DIR="results_reason/2wiki/composition/cross"
    if [ "$AUTO_PORT_SWITCHED" = true ]; then
        echo "⚠️  Reasoning mode enabled: defaulting to port $API_PORT"
    fi
    echo "⚠️  Reasoning mode enabled: increasing max_tokens to $MAX_TOKENS"
    echo "⚠️  Reasoning mode enabled: setting num_threads to $NUM_THREADS"
else
    NUM_THREADS=15
    SPREAD_RESULTS_DIR="results/2wiki/composition/spread"
    CROSS_RESULTS_DIR="results/2wiki/composition/cross"
    echo "ℹ️  Non-thinking mode: setting num_threads to $NUM_THREADS"
fi

export WANDB_MODE=disabled

mkdir -p "$LOG_DIR"

echo "================================================================================"
echo "2WikiMultiHopQA COMPOSITIONAL EXPERIMENTS: $MODEL (API MODE)"
echo "================================================================================"
echo "Model: $MODEL"
echo "Bank file: $BANK_FILE"
echo "API URL: $API_URL"
echo "Enable thinking: $ENABLE_THINKING"
echo "Modes: $MODES"
echo "Spread distances: $SPREAD_DISTANCES"
echo "Cross local indices: $CROSS_LOCAL_INDICES"
echo "Max tokens: $MAX_TOKENS"
echo "Num threads: $NUM_THREADS"
echo "Prompt ID: $PROMPT_ID"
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
HEALTH_URL="http://localhost:${API_PORT}/health"
if ! curl -s "$HEALTH_URL" > /dev/null 2>&1; then
    if ! curl -s "$API_URL" > /dev/null 2>&1; then
        echo "ERROR: API server is not running on port $API_PORT"
        echo "   Expected URL: $API_URL"
        echo "Please start the vLLM server first with $MODEL"
        exit 1
    fi
fi
echo "  ✓ API server is ready on port $API_PORT"
echo ""

# ============================================================================
# PHASE 1: SPREAD EXPERIMENTS
# ============================================================================
echo "================================================================================"
echo "PHASE 1: SPREAD EXPERIMENTS (distances: $SPREAD_DISTANCES)"
echo "================================================================================"
echo "[$(date)] Starting spread experiments..."
echo "  Buckets: beginning, midsection, tail"
echo "  Distances: $SPREAD_DISTANCES"
echo "  Modes: $MODES"
echo ""

SPREAD_LOG="$SPREAD_LOG_PATH"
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
)

if [ "$ENABLE_THINKING" = true ]; then
    SPREAD_CMD+=( --enable-thinking )
fi

if [ "$REVERSE_ORDER" = true ]; then
    SPREAD_CMD+=( --reverse )
fi

echo "  Command:"
print_command "${SPREAD_CMD[@]}"

"${SPREAD_CMD[@]}" > "$SPREAD_LOG" 2>&1
spread_status=$?

if [ $spread_status -eq 0 ]; then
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
echo "PHASE 2: CROSS-BUCKET EXPERIMENTS (local indices: $CROSS_LOCAL_INDICES)"
echo "================================================================================"
echo "[$(date)] Starting cross-bucket experiments..."
echo "  Bucket pairs: beginning-midsection, beginning-tail, midsection-tail"
echo "  Local indices: $CROSS_LOCAL_INDICES"
echo "  Modes: $MODES"
echo ""

CROSS_LOG="$CROSS_LOG_PATH"
CROSS_CMD=(
    "$PYTHON" "${CROSS_SCRIPT[@]}"
    --bank-file "$BANK_FILE"
    --model "$MODEL"
    --api-url "$API_URL"
    --local-indices "$CROSS_LOCAL_INDICES"
    --max-tokens "$MAX_TOKENS"
    --temperature "$TEMPERATURE"
    --prompt-id "$PROMPT_ID"
    --seed "$SEED"
    --modes "$MODES"
    --results-dir "$CROSS_RESULTS_DIR"
    --num-threads "$NUM_THREADS"
)

if [ "$ENABLE_THINKING" = true ]; then
    CROSS_CMD+=( --enable-thinking )
fi

if [ "$REVERSE_ORDER" = true ]; then
    CROSS_CMD+=( --reverse )
fi

echo "  Command:"
print_command "${CROSS_CMD[@]}"

"${CROSS_CMD[@]}" > "$CROSS_LOG" 2>&1
cross_status=$?

if [ $cross_status -eq 0 ]; then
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
echo "ALL 2Wiki COMPOSITIONAL EXPERIMENTS COMPLETED!"
echo "================================================================================"
echo "Finished at: $(date)"
echo ""
echo "Results location:"
echo "  Spread: $SPREAD_RESULTS_DIR/$MODEL/"
echo "  Cross:  $CROSS_RESULTS_DIR/$MODEL/"
echo ""
echo "Experiment scope:"
echo "  Spread: 3 buckets × ${SPREAD_DISTANCES//,/ } distances × modes=$MODES"
echo "  Cross:  3 pairs × ${CROSS_LOCAL_INDICES//,/ } local indices × modes=$MODES"
echo ""
echo "Logs:"
echo "  Spread: $SPREAD_LOG"
echo "  Cross:  $CROSS_LOG"
echo "================================================================================"


}

echo "============================"
echo "2Wiki compositional run finished"
echo "============================"

if [ "$RUN_FOREGROUND" = true ]; then
    run_experiments
else
    echo "Starting 2Wiki compositional experiments in background..."
    mkdir -p "$LOG_DIR"
    (run_experiments) > "$MASTER_LOG" 2>&1 &
    RUN_PID=$!
    echo "✅ Background run started (PID: $RUN_PID)"
    echo "   Model: $MODEL"
    echo "   Log prefix: $LOG_PREFIX"
    echo "   Master log: $MASTER_LOG"
    echo "   Spread log: $SPREAD_LOG_PATH"
    echo "   Cross log: $CROSS_LOG_PATH"
    echo ""
    echo $RUN_PID > "$PID_FILE"
    echo "   PID saved to: $PID_FILE"
    echo "Use \"tail -f $MASTER_LOG\" to follow progress"
    exit 0
fi

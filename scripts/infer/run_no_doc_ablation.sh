#!/bin/bash
#
# Run No-Document Ablation Experiments for All Models
#
# This script mirrors run_gold_ablation.sh but calls the no-doc Python script,
# which keeps the question/options/task instruction identical while providing
# zero documents. Use it to quantify how often models answer correctly without
# reading evidence (i.e., memorization or bias).
#
# Usage:
#   ./scripts/infer/run_no_doc_ablation.sh [OPTIONS]
#
# Options:
#   --models MODEL1,MODEL2    Comma-separated list of models (default: all Must Do models)
#   --num-samples N           Number of samples to process (default: all)
#   --enable-thinking         Enable thinking mode for reasoning models
#   --port PORT               Starting port for servers (default: 8000, increments for each model)
#   --skip-server-start       Skip server startup (assumes servers are already running)
#   --skip-server-stop        Skip server shutdown (keep servers running after experiments)
#

set -e

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON="$HOME/miniconda3/envs/event/bin/python"
NO_DOC_SCRIPT="$PROJECT_ROOT/src/infer/neoqa/async_neoqa_inference_no_docs.py"
START_SERVER_SCRIPT="$SCRIPT_DIR/start_vllm_server.sh"
STOP_SERVER_SCRIPT="$SCRIPT_DIR/stop_vllm_server.sh"
BANK_FILE="$PROJECT_ROOT/dataset/processed_neoqa_bank/neoqa_bank_18docs.jsonl"

# Default models (Must Do list from model_name_mapping.py)
DEFAULT_MODELS=(
    # "Qwen3-8B"
    # "Qwen2.5-7B-Instruct"
    # "Qwen2.5-14B-Instruct"
    # "Llama-3.1-8B-Instruct"
    # "Ministral-8B-Instruct"
    "Qwen3-4B-Instruct"
)

# Model to full name mapping (for server startup)
declare -A MODEL_FULL_NAMES=(
    ["Qwen3-8B"]="Qwen/Qwen3-8B"
    ["Qwen2.5-7B-Instruct"]="Qwen/Qwen2.5-7B-Instruct"
    ["Qwen2.5-14B-Instruct"]="Qwen/Qwen2.5-14B-Instruct"
    ["Llama-3.1-8B-Instruct"]="meta-llama/Llama-3.1-8B-Instruct"
    ["Ministral-8B-Instruct"]="mistralai/Ministral-8B-Instruct-2410"
    ["Qwen3-4B-Instruct"]="Qwen/Qwen3-4B-Instruct-2507"
)

# Parse arguments
MODELS=("${DEFAULT_MODELS[@]}")
NUM_SAMPLES=""
ENABLE_THINKING=false
START_PORT=8000
SKIP_SERVER_START=false
SKIP_SERVER_STOP=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --models)
            IFS=',' read -ra MODELS <<< "$2"
            shift 2
            ;;
        --num-samples)
            NUM_SAMPLES="$2"
            shift 2
            ;;
        --enable-thinking)
            ENABLE_THINKING=true
            shift
            ;;
        --port)
            START_PORT="$2"
            shift 2
            ;;
        --skip-server-start)
            SKIP_SERVER_START=true
            shift
            ;;
        --skip-server-stop)
            SKIP_SERVER_STOP=true
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --models MODEL1,MODEL2    Comma-separated list of models (default: all Must Do models)"
            echo "  --num-samples N           Number of samples to process (default: all)"
            echo "  --enable-thinking         Enable thinking mode for reasoning models"
            echo "  --port PORT               Starting port for servers (default: 8000)"
            echo "  --skip-server-start       Skip server startup (assumes servers are already running)"
            echo "  --skip-server-stop        Skip server shutdown (keep servers running after experiments)"
            echo ""
            echo "Available models:"
            for model in "${!MODEL_FULL_NAMES[@]}"; do
                echo "  - $model"
            done
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Function to check if server is running
check_server_ready() {
    local port=$1
    local max_attempts=30
    local attempt=0

    while [ $attempt -lt $max_attempts ]; do
        if curl -s "http://localhost:$port/health" > /dev/null 2>&1; then
            return 0
        fi
        attempt=$((attempt + 1))
        sleep 2
    done
    return 1
}

# Function to stop server (runs twice to ensure it's stopped)
stop_server_for_port() {
    local port=$1
    local model_name=${2:-"unknown"}

    echo ""
    echo "[$(date)] Stopping server for $model_name on port $port..."

    set +e
    bash "$STOP_SERVER_SCRIPT" --port $port > /dev/null 2>&1
    sleep 2
    bash "$STOP_SERVER_SCRIPT" --port $port > /dev/null 2>&1
    sleep 2
    set -e

    if curl -s "http://localhost:$port/health" > /dev/null 2>&1; then
        echo "⚠️  Warning: Server on port $port may still be running"
    else
        echo "✅ Server on port $port stopped"
    fi
}

# Function to run no-doc ablation for a model
run_no_doc_for_model() {
    local model_short=$1
    local model_full=$2
    local port=$3

    echo ""
    echo "================================================================================"
    echo "Running No-Doc Ablation: $model_short"
    echo "================================================================================"
    echo "Model (short): $model_short"
    echo "Model (full): $model_full"
    echo "API URL: http://localhost:$port/v1/chat/completions"
    echo ""

    local cmd="$PYTHON \"$NO_DOC_SCRIPT\" \
        --model \"$model_short\" \
        --api_url \"http://localhost:$port/v1/chat/completions\" \
        --bank-file \"$BANK_FILE\""

    if [ -n "$NUM_SAMPLES" ]; then
        cmd="$cmd --num_samples \"$NUM_SAMPLES\""
    fi

    if [ "$ENABLE_THINKING" = true ]; then
        cmd="$cmd --enable-thinking"
    fi

    echo "[$(date)] Starting no-doc inference..."
    set +e
    eval $cmd
    local exit_code=$?
    set -e

    if [ $exit_code -eq 0 ]; then
        echo "✅ No-doc experiment completed successfully for $model_short"
        return 0
    else
        echo "❌ No-doc experiment failed for $model_short (exit code: $exit_code)"
        return 1
    fi
}

echo "================================================================================"
echo "No-Document Ablation Experiments for All Models"
echo "================================================================================"
echo "Start time: $(date)"
echo "Models: ${MODELS[*]}"
echo "Number of samples: ${NUM_SAMPLES:-all}"
echo "Enable thinking: $ENABLE_THINKING"
echo "Starting port: $START_PORT"
echo "================================================================================"
echo ""

if [ "$SKIP_SERVER_STOP" = false ]; then
    echo "[$(date)] Step 1: Stopping all vLLM servers..."
    bash "$STOP_SERVER_SCRIPT" --all
    echo "✅ All servers stopped"
    echo ""

    sleep 5

    if pgrep -f "vllm.entrypoints.openai.api_server" > /dev/null; then
        echo "⚠️  Warning: Some vLLM servers are still running"
        echo "   Attempting to stop again..."
        bash "$STOP_SERVER_SCRIPT" --all
        sleep 5
    fi

    if pgrep -f "vllm.entrypoints.openai.api_server" > /dev/null; then
        echo "❌ Error: Failed to stop all vLLM servers. Please stop them manually."
        exit 1
    fi
    echo "✅ Confirmed: No vLLM servers are running"
    echo ""
else
    echo "[$(date)] Skipping server stop (--skip-server-stop)"
    echo ""
fi

CURRENT_PORT=$START_PORT
FAILED_MODELS=()

for model_short in "${MODELS[@]}"; do
    if [[ -z "${MODEL_FULL_NAMES[$model_short]}" ]]; then
        echo "⚠️  Warning: Unknown model '$model_short', skipping..."
        continue
    fi
    model_full="${MODEL_FULL_NAMES[$model_short]}"

    echo ""
    echo "================================================================================"
    echo "Processing Model: $model_short"
    echo "================================================================================"

    SERVER_STARTED=false
    if [ "$SKIP_SERVER_START" = false ]; then
        echo "[$(date)] Starting vLLM server for $model_short on port $CURRENT_PORT..."

        server_cmd="bash \"$START_SERVER_SCRIPT\" \
            --model \"$model_full\" \
            --port $CURRENT_PORT"

        if [ "$ENABLE_THINKING" = true ]; then
            server_cmd="$server_cmd --enable-thinking"
        fi

        set +e
        eval $server_cmd
        start_exit_code=$?
        set -e

        if [ $start_exit_code -ne 0 ]; then
            echo "❌ Failed to start server for $model_short"
            FAILED_MODELS+=("$model_short")
            CURRENT_PORT=$((CURRENT_PORT + 1))
            continue
        fi

        SERVER_STARTED=true

        echo "[$(date)] Waiting for server to be ready..."
        if ! check_server_ready $CURRENT_PORT; then
            echo "❌ Server failed to become ready for $model_short"
            FAILED_MODELS+=("$model_short")
            if [ "$SKIP_SERVER_STOP" = false ] && [ "$SERVER_STARTED" = true ]; then
                stop_server_for_port $CURRENT_PORT "$model_short"
            fi
            CURRENT_PORT=$((CURRENT_PORT + 1))
            continue
        fi
        echo "✅ Server is ready"
        echo ""
    else
        echo "[$(date)] Skipping server start (--skip-server-start)"
        echo "   Assuming server is already running on port $CURRENT_PORT"
        echo ""
    fi

    if ! run_no_doc_for_model "$model_short" "$model_full" "$CURRENT_PORT"; then
        FAILED_MODELS+=("$model_short")
    fi

    if [ "$SKIP_SERVER_STOP" = false ] && [ "$SERVER_STARTED" = true ]; then
        stop_server_for_port $CURRENT_PORT "$model_short"
    elif [ "$SKIP_SERVER_STOP" = false ] && [ "$SKIP_SERVER_START" = false ]; then
        stop_server_for_port $CURRENT_PORT "$model_short"
    elif [ "$SKIP_SERVER_STOP" = false ]; then
        echo "[$(date)] Keeping server running (--skip-server-stop)"
    fi

    CURRENT_PORT=$((CURRENT_PORT + 1))
done

RUN_QWEN3_THINK=true

if [ "$RUN_QWEN3_THINK" = true ]; then
    echo ""
    echo "================================================================================"
    echo "Processing Model: Qwen3-4B (with thinking mode)"
    echo "================================================================================"

    model_short="Qwen3-4B-Thinking"
    model_full="Qwen/Qwen3-4B-Thinking-2507"

    QWEN3_SERVER_STARTED=false
    if [ "$SKIP_SERVER_START" = false ]; then
        echo "[$(date)] Starting vLLM server for $model_short on port $CURRENT_PORT (with thinking mode)..."

        server_cmd="bash \"$START_SERVER_SCRIPT\" \
            --model \"$model_full\" \
            --port $CURRENT_PORT \
            --enable-thinking"

        set +e
        eval $server_cmd
        start_exit_code=$?
        set -e

        if [ $start_exit_code -ne 0 ]; then
            echo "❌ Failed to start server for $model_short"
            FAILED_MODELS+=("$model_short")
        else
            QWEN3_SERVER_STARTED=true

            echo "[$(date)] Waiting for server to be ready..."
            if ! check_server_ready $CURRENT_PORT; then
                echo "❌ Server failed to become ready for $model_short"
                FAILED_MODELS+=("$model_short")
                if [ "$SKIP_SERVER_STOP" = false ] && [ "$QWEN3_SERVER_STARTED" = true ]; then
                    stop_server_for_port $CURRENT_PORT "$model_short"
                fi
            else
                echo "✅ Server is ready"
                echo ""
                if ! run_no_doc_for_model "$model_short" "$model_full" "$CURRENT_PORT"; then
                    FAILED_MODELS+=("$model_short")
                fi
            fi
        fi

        if [ "$SKIP_SERVER_STOP" = false ] && [ "$QWEN3_SERVER_STARTED" = true ]; then
            stop_server_for_port $CURRENT_PORT "$model_short"
        fi
    else
        echo "[$(date)] Skipping server start (--skip-server-start)"
        echo "   Assuming server is already running on port $CURRENT_PORT with thinking mode"
        echo ""
        if ! run_no_doc_for_model "$model_short" "$model_full" "$CURRENT_PORT"; then
            FAILED_MODELS+=("$model_short")
        fi
    fi
fi

echo ""
echo "================================================================================"
echo "Summary"
echo "================================================================================"
echo "End time: $(date)"
echo ""

if [ ${#FAILED_MODELS[@]} -eq 0 ]; then
    echo "✅ All models completed successfully!"
else
    echo "⚠️  Some models failed:"
    for model in "${FAILED_MODELS[@]}"; do
        echo "   - $model"
    done
    exit 1
fi

echo "================================================================================"


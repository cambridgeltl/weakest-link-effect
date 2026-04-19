#!/bin/bash
#
# Run Gold-Only Oracle Experiments for All Models
#
# This script:
# 1. Stops all running vLLM servers
# 2. For each model:
#    - Starts vLLM server
#    - Waits for server to be ready
#    - Runs gold-only inference
#    - Stops the server
#
# Usage:
#   ./scripts/infer/run_all_models_gold_only.sh [OPTIONS]
#
# Options:
#   --models MODEL1,MODEL2    Comma-separated list of models (default: all Must Do models)
#   --num-samples N           Number of samples to process (default: all)
#   --enable-thinking         Enable thinking mode for reasoning models
#   --port PORT               Starting port for servers (default: 8000, increments for each model)
#   --skip-server-start       Skip server startup (assumes servers are already running)
#   --skip-server-stop        Skip server shutdown (keep servers running after experiments)
#

set -e  # Exit on error

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON="$HOME/miniconda3/envs/event/bin/python"
GOLD_ONLY_SCRIPT="$PROJECT_ROOT/src/infer/neoqa/async_neoqa_inference_gold_only.py"
START_SERVER_SCRIPT="$SCRIPT_DIR/start_vllm_server.sh"
STOP_SERVER_SCRIPT="$SCRIPT_DIR/stop_vllm_server.sh"
BANK_FILE="$PROJECT_ROOT/dataset/processed_neoqa_bank/neoqa_bank_18docs.jsonl"

# Default models (Must Do list from model_name_mapping.py)
# Note: Qwen3-8B-Think (with --enable-thinking) will run at the end as a separate model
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
    ["Qwen3-4B-Thinking"]="Qwen/Qwen3-4B-Thinking-2507"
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
    
    # First attempt
    set +e
    bash "$STOP_SERVER_SCRIPT" --port $port > /dev/null 2>&1
    sleep 2
    
    # Second attempt to ensure it's stopped
    bash "$STOP_SERVER_SCRIPT" --port $port > /dev/null 2>&1
    sleep 2
    set -e
    
    # Verify server is stopped
    if curl -s "http://localhost:$port/health" > /dev/null 2>&1; then
        echo "⚠️  Warning: Server on port $port may still be running"
    else
        echo "✅ Server on port $port stopped"
    fi
}

# Function to run gold-only experiment for a model
run_gold_only_for_model() {
    local model_short=$1
    local model_full=$2
    local port=$3
    
    echo ""
    echo "================================================================================"
    echo "Running Gold-Only Experiment: $model_short"
    echo "================================================================================"
    echo "Model (short): $model_short"
    echo "Model (full): $model_full"
    echo "API URL: http://localhost:$port/v1/chat/completions"
    echo ""
    
    # Build command
    local cmd="$PYTHON \"$GOLD_ONLY_SCRIPT\" \
        --model \"$model_short\" \
        --api_url \"http://localhost:$port/v1/chat/completions\" \
        --bank-file \"$BANK_FILE\""
    
    if [ -n "$NUM_SAMPLES" ]; then
        cmd="$cmd --num_samples \"$NUM_SAMPLES\""
    fi
    
    if [ "$ENABLE_THINKING" = true ]; then
        cmd="$cmd --enable-thinking"
    fi
    
    # Run inference
    echo "[$(date)] Starting gold-only inference..."
    # Use set +e temporarily to handle errors gracefully
    set +e
    eval $cmd
    local exit_code=$?
    set -e
    
    if [ $exit_code -eq 0 ]; then
        echo "✅ Gold-only experiment completed successfully for $model_short"
        return 0
    else
        echo "❌ Gold-only experiment failed for $model_short (exit code: $exit_code)"
        return 1
    fi
}

# Main execution
echo "================================================================================"
echo "Gold-Only Oracle Experiments for All Models"
echo "================================================================================"
echo "Start time: $(date)"
echo "Models: ${MODELS[*]}"
echo "Number of samples: ${NUM_SAMPLES:-all}"
echo "Enable thinking: $ENABLE_THINKING"
echo "Starting port: $START_PORT"
echo "================================================================================"
echo ""

# Step 1: Stop all servers
if [ "$SKIP_SERVER_STOP" = false ]; then
    echo "[$(date)] Step 1: Stopping all vLLM servers..."
    bash "$STOP_SERVER_SCRIPT" --all
    echo "✅ All servers stopped"
    echo ""
    
    # Wait a bit for ports to be released
    sleep 5
    
    # Verify no servers are running
    if pgrep -f "vllm.entrypoints.openai.api_server" > /dev/null; then
        echo "⚠️  Warning: Some vLLM servers are still running"
        echo "   Attempting to stop again..."
        bash "$STOP_SERVER_SCRIPT" --all
        sleep 5
    fi
    
    # Final check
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

# Step 2: Run experiments for each model
CURRENT_PORT=$START_PORT
FAILED_MODELS=()

for model_short in "${MODELS[@]}"; do
    # Get full model name
    if [[ -z "${MODEL_FULL_NAMES[$model_short]}" ]]; then
        echo "⚠️  Warning: Unknown model '$model_short', skipping..."
        continue
    fi
    model_full="${MODEL_FULL_NAMES[$model_short]}"
    
    echo ""
    echo "================================================================================"
    echo "Processing Model: $model_short"
    echo "================================================================================"
    
    # Start server if needed
    SERVER_STARTED=false
    if [ "$SKIP_SERVER_START" = false ]; then
        echo "[$(date)] Starting vLLM server for $model_short on port $CURRENT_PORT..."
        
        server_cmd="bash \"$START_SERVER_SCRIPT\" \
            --model \"$model_full\" \
            --port $CURRENT_PORT"
        
        if [ "$ENABLE_THINKING" = true ]; then
            server_cmd="$server_cmd --enable-thinking"
        fi
        
        # Use set +e to handle server start errors gracefully
        set +e
        eval $server_cmd
        local start_exit_code=$?
        set -e
        
        if [ $start_exit_code -ne 0 ]; then
            echo "❌ Failed to start server for $model_short"
            FAILED_MODELS+=("$model_short")
            # Increment port for next model even if start failed
            CURRENT_PORT=$((CURRENT_PORT + 1))
            continue
        fi
        
        SERVER_STARTED=true
        
        # Wait for server to be ready
        echo "[$(date)] Waiting for server to be ready..."
        if ! check_server_ready $CURRENT_PORT; then
            echo "❌ Server failed to become ready for $model_short"
            FAILED_MODELS+=("$model_short")
            # Stop server if it was started but not ready
            if [ "$SKIP_SERVER_STOP" = false ] && [ "$SERVER_STARTED" = true ]; then
                stop_server_for_port $CURRENT_PORT "$model_short"
            fi
            # Increment port for next model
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
    
    # Run gold-only experiment
    if ! run_gold_only_for_model "$model_short" "$model_full" "$CURRENT_PORT"; then
        FAILED_MODELS+=("$model_short")
    fi
    
    # Stop server if needed (always stop if we started it)
    if [ "$SKIP_SERVER_STOP" = false ] && [ "$SERVER_STARTED" = true ]; then
        stop_server_for_port $CURRENT_PORT "$model_short"
    elif [ "$SKIP_SERVER_STOP" = false ] && [ "$SKIP_SERVER_START" = false ]; then
        # Also stop if server was supposed to be started (even if start failed)
        stop_server_for_port $CURRENT_PORT "$model_short"
    elif [ "$SKIP_SERVER_STOP" = false ]; then
        echo "[$(date)] Keeping server running (--skip-server-stop)"
    fi
    
    # Increment port for next model
    CURRENT_PORT=$((CURRENT_PORT + 1))
done

# Step 3: Run Qwen3-8B with thinking mode at the end
# This is always run as a separate model (Qwen3-8B-Think) after all other models
RUN_QWEN3_THINK=true

if [ "$RUN_QWEN3_THINK" = true ]; then
    echo ""
    echo "================================================================================"
    echo "Processing Model: Qwen3-8B (with thinking mode)"
    echo "================================================================================"
    
    # model_short="Qwen3-8B-Think"  # Use this name for output directory
    # model_full="Qwen/Qwen3-8B"     # Full name for server startup
    model_short="Qwen3-4B-Thinking"
    model_full="Qwen/Qwen3-4B-Thinking-2507"
    
    # Start server with thinking mode
    QWEN3_SERVER_STARTED=false
    if [ "$SKIP_SERVER_START" = false ]; then
        echo "[$(date)] Starting vLLM server for $model_short on port $CURRENT_PORT (with thinking mode)..."
        
        server_cmd="bash \"$START_SERVER_SCRIPT\" \
            --model \"$model_full\" \
            --port $CURRENT_PORT \
            --enable-thinking"
        
        # Use set +e to handle server start errors gracefully
        set +e
        eval $server_cmd
        local start_exit_code=$?
        set -e
        
        if [ $start_exit_code -ne 0 ]; then
            echo "❌ Failed to start server for $model_short"
            FAILED_MODELS+=("$model_short")
        else
            QWEN3_SERVER_STARTED=true
            
            # Wait for server to be ready
            echo "[$(date)] Waiting for server to be ready..."
            if ! check_server_ready $CURRENT_PORT; then
                echo "❌ Server failed to become ready for $model_short"
                FAILED_MODELS+=("$model_short")
                # Stop server if it was started but not ready
                if [ "$SKIP_SERVER_STOP" = false ] && [ "$QWEN3_SERVER_STARTED" = true ]; then
                    stop_server_for_port $CURRENT_PORT "$model_short"
                fi
            else
                echo "✅ Server is ready"
                echo ""
                
                # Run gold-only experiment with Qwen3-8B-Think as model name
                # The gold_only script will use "Qwen3-8B-Think" for output directory
                # but will map it to "Qwen3-8B" for prompt selection
                if ! run_gold_only_for_model "$model_short" "$model_full" "$CURRENT_PORT"; then
                    FAILED_MODELS+=("$model_short")
                fi
            fi
        fi
        
        # Stop server if needed (always stop if we started it)
        if [ "$SKIP_SERVER_STOP" = false ] && [ "$QWEN3_SERVER_STARTED" = true ]; then
            stop_server_for_port $CURRENT_PORT "$model_short"
        fi
    else
        echo "[$(date)] Skipping server start (--skip-server-start)"
        echo "   Assuming server is already running on port $CURRENT_PORT with thinking mode"
        echo ""
        # Run gold-only experiment
        if ! run_gold_only_for_model "$model_short" "$model_full" "$CURRENT_PORT"; then
            FAILED_MODELS+=("$model_short")
        fi
    fi
fi

# Summary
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
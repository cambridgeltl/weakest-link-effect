#!/usr/bin/env bash
# Automated prompt selection script for prompt_selection_dev.py
# Automatically starts server, iterates through all prompt templates,
# and runs prompt_selection_dev.py for both thinking modes

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_DIR="$ROOT_DIR/scripts/infer"
PROMPT_DIR="$ROOT_DIR/src/infer/prompts/neoqa"
API_URL="http://localhost:8001/v1/chat/completions"
PORT=8001
# MODEL can be either short name or full HuggingFace model name
# MODEL="Qwen/Qwen3-8B"
# MODEL="Qwen/Qwen2.5-7B-Instruct"
# MODEL="Qwen/Qwen2.5-14B-Instruct"
# MODEL="microsoft/phi-3-mini-128k-instruct"
# MODEL="Llama-3.1-8B-Instruct"
# MODEL="Ministral-8B-Instruct"
# MODEL="Qwen3-4B-Thinking"
MODEL="Qwen3-4B-Instruct"

RESULTS_BASE="$ROOT_DIR/results_debug/prompt_selection_optimal_dev"
# THINKING_MODES=("think_enabled")
THINKING_MODES=("no_think")
START_SERVER_SCRIPT="$SCRIPT_DIR/start_vllm_server.sh"
STOP_SERVER_SCRIPT="$SCRIPT_DIR/stop_vllm_server.sh"
PROMPT_SELECTION_SCRIPT="$ROOT_DIR/src/infer/neoqa/prompt_selection_dev.py"

# Thread settings: thinking mode uses 3, no-think uses 20
declare -A NUM_THREADS
NUM_THREADS["think_enabled"]=3
NUM_THREADS["no_think"]=10

# Activate conda environment
export CONDA_PREFIX="$HOME/miniconda3/envs/event"
export PATH=$CONDA_PREFIX/bin:$PATH

cd "$ROOT_DIR"

echo "=========================================="
echo "Automated Prompt Selection"
echo "=========================================="
echo "Model: $MODEL"
echo "Thinking modes: ${THINKING_MODES[@]}"
echo "Results: $RESULTS_BASE"
echo "=========================================="

# Get prompt templates (all last-line-instructions-*.txt files)
mapfile -t PROMPTS < <(printf '%s\n' "$PROMPT_DIR"/last-line-instructions-*.txt | sort)

echo ""
echo "Found ${#PROMPTS[@]} prompt template(s):"
for prompt in "${PROMPTS[@]}"; do
    echo "  - $(basename "$prompt")"
done
echo ""

# Function to convert short name to full name for server
get_full_name() {
    local short_name="$1"
    "$CONDA_PREFIX/bin/python" -c "
import sys
sys.path.insert(0, '$ROOT_DIR/src')
from utils.model_name_mapping import get_full_name
print(get_full_name('$short_name'))
"
}

# Function to start vLLM server
start_server() {
    local thinking_mode="$1"
    local enable_thinking_flag=""
    
    if [[ "$thinking_mode" == "think_enabled" ]]; then
        enable_thinking_flag="--enable-thinking"
    fi
    
    echo ""
    echo "=========================================="
    echo "Starting vLLM server (thinking=$thinking_mode)"
    echo "=========================================="
    
    # Convert short name to full name for server
    FULL_MODEL_NAME=$(get_full_name "$MODEL")
    echo "Model (short): $MODEL"
    echo "Model (full for server): $FULL_MODEL_NAME"
    
    # Stop any existing server first
    stop_server_twice
    
    # Start server (start_vllm_server.sh handles background startup and waiting)
    "$START_SERVER_SCRIPT" \
        --model "$FULL_MODEL_NAME" \
        --port $PORT \
        $enable_thinking_flag
    
    echo "[$(date)] Server is ready on port ${PORT}"
}

# Function to stop vLLM server (once)
stop_server_once() {
    echo "[$(date)] Stopping vLLM server on port ${PORT} (attempt 1)"
    bash "$STOP_SERVER_SCRIPT" --port "$PORT" || true
    sleep 2
}

# Function to stop vLLM server (twice)
stop_server_twice() {
    stop_server_once
    echo "[$(date)] Stopping vLLM server on port ${PORT} (attempt 2)"
    bash "$STOP_SERVER_SCRIPT" --port "$PORT" || true
    sleep 2
    echo "[$(date)] Server stopped"
}

# Function to run prompt selection
run_prompt_selection() {
    local prompt="$1"
    local thinking_mode="$2"
    local prompt_name=$(basename "$prompt" .txt)
    local num_thread="${NUM_THREADS[$thinking_mode]}"
    
    local enable_thinking_flag=""
    if [[ "$thinking_mode" == "think_enabled" ]]; then
        enable_thinking_flag="--enable-thinking"
    fi
    
    echo ""
    echo "[$(date)] Running prompt selection: $prompt_name, thinking=$thinking_mode, num_thread=$num_thread"
    echo "=========================================="
    
    "$CONDA_PREFIX/bin/python" "$PROMPT_SELECTION_SCRIPT" \
        --model "$MODEL" \
        --template "$prompt_name.txt" \
        --api_url "$API_URL" \
        --filter-sufficient \
        --num-thread "$num_thread" \
        $enable_thinking_flag
    
    echo "[$(date)] Completed: $prompt_name (thinking=$thinking_mode)"
    echo "=========================================="
}

# Cleanup function to ensure server is stopped on exit
cleanup() {
    echo ""
    echo "Cleaning up..."
    stop_server_twice
}
trap cleanup EXIT INT TERM

# Stop any existing server at the start
echo ""
echo "=========================================="
echo "Cleaning up any existing servers..."
echo "=========================================="
stop_server_twice

# Run tests
echo ""
echo "Starting automated prompt selection..."
echo ""

for thinking_mode in "${THINKING_MODES[@]}"; do
    echo ""
    echo "=========================================="
    echo "Phase: Processing thinking mode = $thinking_mode"
    echo "Num threads: ${NUM_THREADS[$thinking_mode]}"
    echo "Total prompts to process: ${#PROMPTS[@]}"
    echo "=========================================="
    
    # Start server for this thinking mode
    start_server "$thinking_mode"
    
    # Run all prompt templates for this thinking mode
    echo ""
    echo "[$(date)] Starting to process all ${#PROMPTS[@]} prompts for $thinking_mode mode..."
    prompt_count=0
    for prompt in "${PROMPTS[@]}"; do
        prompt_count=$((prompt_count + 1))
        echo ""
        echo "--- Prompt $prompt_count/${#PROMPTS[@]} ---"
        run_prompt_selection "$prompt" "$thinking_mode"
    done
    
    echo ""
    echo "[$(date)] Completed all ${#PROMPTS[@]} prompts for $thinking_mode mode"
    
    # Stop server before moving to next thinking mode
    echo ""
    echo "Stopping server before switching to next thinking mode..."
    stop_server_twice
    
    echo ""
    echo "✅ Completed all prompts for thinking mode: $thinking_mode"
done

echo ""
echo "=========================================="
echo "✅ All prompt selection completed!"
echo "Results saved to: $RESULTS_BASE"
echo "=========================================="

# Disable cleanup trap since we're exiting normally
trap - EXIT INT TERM


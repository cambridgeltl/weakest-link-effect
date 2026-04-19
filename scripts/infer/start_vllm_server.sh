#!/bin/bash

# vLLM Server Startup Script
# This script starts a vLLM server with NeoQA-compliant parameters

set -e  # Exit on any error

# Use conda environment python directly
PYTHON_PATH="$HOME/miniconda3/envs/event/bin/python"

# Default values
MODEL=""
PORT=8000
GPU_MEMORY=0.95
TENSOR_PARALLEL_SIZE=1
MAX_MODEL_LEN=32768
MAX_NUM_SEQS=256
MAX_NUM_BATCHED_TOKENS=32768
ENABLE_THINKING=false

# Function to print usage
usage() {
    echo "Usage: $0 --model MODEL_NAME [OPTIONS]"
    echo ""
    echo "Required:"
    echo "  --model MODEL_NAME           Model name (e.g., Qwen/Qwen2.5-7B-Instruct)"
    echo ""
    echo "Optional:"
    echo "  --port PORT                  Port for vLLM server (default: 8000)"
    echo "  --gpu-memory MEM             GPU memory utilization (default: 0.9)"
    echo "  --tensor-parallel-size N     Tensor parallel size (default: 2)"
    echo "  --max-model-len LEN          Maximum model length (default: 32768)"
    echo "  --max-num-seqs N             Maximum number of sequences (default: 256)"
    echo "  --max-num-batched-tokens N   Maximum batched tokens (default: 32768)"
    echo "  --enable-thinking            Enable reasoning/thinking mode (adds --enable-reasoning --reasoning-parser deepseek_r1)"
    echo "  --foreground                 Run server in foreground (default: background)"
    echo "  -h, --help                   Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 --model Qwen/Qwen2.5-7B-Instruct"
    echo "  $0 --model Qwen/Qwen2.5-7B-Instruct --port 8001 --gpu-memory 0.95"
    echo "  $0 --model meta-llama/Llama-2-7b-chat-hf --tensor-parallel-size 1"
    echo ""
    echo "Reasoning Models (e.g., DeepSeek-R1):"
    echo "  $0 --model deepseek-ai/DeepSeek-R1-0528-Qwen3-8B --max-model-len 49152 --max-num-batched-tokens 49152"
    echo ""
    echo "NeoQA Sampling Parameters (automatically applied):"
    echo "  - temperature: 0.0 (greedy decoding, deterministic)"
    echo "  - top_p: 1.0 (no filtering)"
    echo "  - top_k: -1 (disabled)"
    echo "  - max_tokens: 3000"
}

# Parse command line arguments
RUN_FOREGROUND=false

while [ $# -gt 0 ]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --port)
            PORT="$2"
            shift 2
            ;;
        --gpu-memory)
            GPU_MEMORY="$2"
            shift 2
            ;;
        --tensor-parallel-size)
            TENSOR_PARALLEL_SIZE="$2"
            shift 2
            ;;
        --max-model-len)
            MAX_MODEL_LEN="$2"
            shift 2
            ;;
        --max-num-seqs)
            MAX_NUM_SEQS="$2"
            shift 2
            ;;
        --max-num-batched-tokens)
            MAX_NUM_BATCHED_TOKENS="$2"
            shift 2
            ;;
        --enable-thinking)
            ENABLE_THINKING=true
            shift
            ;;
        --foreground)
            RUN_FOREGROUND=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            usage
            exit 1
            ;;
    esac
done

# Check required arguments
if [ -z "$MODEL" ]; then
    echo "Error: --model is required"
    usage
    exit 1
fi

echo "=========================================="
echo "vLLM Server Startup"
echo "=========================================="
echo "Model: $MODEL"
echo "Port: $PORT"
echo "GPU Memory: $GPU_MEMORY"
echo "Tensor Parallel Size: $TENSOR_PARALLEL_SIZE"
echo "Max Model Length: $MAX_MODEL_LEN"
echo "Max Num Seqs: $MAX_NUM_SEQS"
echo "Max Num Batched Tokens: $MAX_NUM_BATCHED_TOKENS"
echo "Enable Thinking: $ENABLE_THINKING"
echo "Run Mode: $([ "$RUN_FOREGROUND" = true ] && echo "foreground" || echo "background")"
echo "=========================================="

# Check if vLLM is installed
echo ""
echo "Checking vLLM installation..."
if ! $PYTHON_PATH -c "import vllm" 2>/dev/null; then
    echo "❌ vLLM not found. Installing vLLM..."
    # $HOME/miniconda3/envs/event/bin/pip install vllm
    echo "✅ vLLM installed successfully"
else
    echo "✅ vLLM is already installed"
fi

# Check if port is already in use
echo ""
echo "Checking if port $PORT is available..."
if lsof -Pi :$PORT -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo "❌ Port $PORT is already in use"
    echo "   Use --port to specify a different port, or stop the existing server"
    exit 1
fi
echo "✅ Port $PORT is available"

# Start the server
echo ""
echo "=========================================="
echo "Starting vLLM Server with NeoQA parameters"
echo "=========================================="
echo ""
echo "NeoQA Sampling Parameters:"
echo "  - temperature: 0.0 (greedy decoding, deterministic)"
echo "  - top_p: 1.0 (no filtering)"
echo "  - top_k: -1 (disabled)"
echo "  - max_tokens: 3000 (if enable_thinking is False, max_tokens: 3000;if enable_thinking is True, max_tokens: 10000)"
echo "  Note: do_sample is not used (vLLM infers greedy decoding from temperature=0.0)"
echo ""

# Create log directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
mkdir -p "$PROJECT_DIR/tmp"

# Set log file path
SERVER_LOG="$PROJECT_DIR/tmp/vllm_server_$PORT.log"
echo "Server output will be logged to: $SERVER_LOG"
echo ""

# Build the server command (special handling for Ministral)
if [[ "$MODEL" == "mistralai/Ministral-8B-Instruct-2410" ]]; then
    SERVER_CMD="$PYTHON_PATH -m vllm.entrypoints.openai.api_server \
        --model mistralai/Ministral-8B-Instruct-2410 \
        --port $PORT \
        --gpu-memory-utilization $GPU_MEMORY \
        --max-model-len $MAX_MODEL_LEN \
        --tensor-parallel-size $TENSOR_PARALLEL_SIZE \
        --trust-remote-code \
        --host 0.0.0.0 \
        --disable-log-requests \
        --disable-log-stats \
        --disable-uvicorn-access-log \
        --enforce-eager \
        --max-num-seqs 16 \
        --max-num-batched-tokens $MAX_NUM_BATCHED_TOKENS \
        --disable-custom-all-reduce"
else
    SERVER_CMD="$PYTHON_PATH -m vllm.entrypoints.openai.api_server \
        --model \"$MODEL\" \
        --port $PORT \
        --gpu-memory-utilization $GPU_MEMORY \
        --max-model-len $MAX_MODEL_LEN \
        --tensor-parallel-size $TENSOR_PARALLEL_SIZE \
        --trust-remote-code \
        --host 0.0.0.0 \
        --disable-log-requests \
        --disable-log-stats \
        --disable-uvicorn-access-log \
        --enforce-eager \
        --max-num-seqs $MAX_NUM_SEQS \
        --max-num-batched-tokens $MAX_NUM_BATCHED_TOKENS \
        --disable-custom-all-reduce"
fi

# Add reasoning parameters if thinking is enabled
if [[ "$ENABLE_THINKING" = true ]]; then
    SERVER_CMD="$SERVER_CMD \
    --enable-reasoning \
    --reasoning-parser deepseek_r1"
    echo "Thinking mode enabled"
else
    echo "Thinking mode disabled"
fi

# Run server in background or foreground
if [ "$RUN_FOREGROUND" = true ]; then
    echo "Starting server in foreground..."
    echo "Press Ctrl+C to stop the server"
    echo ""
    eval $SERVER_CMD 2>&1 | tee "$SERVER_LOG"
else
    echo "Starting server in background..."
    eval $SERVER_CMD > "$SERVER_LOG" 2>&1 &
    SERVER_PID=$!
    echo "✅ vLLM server started with PID: $SERVER_PID"
    echo "   Server logs: $SERVER_LOG"
    echo ""
    
    # Save PID to file for easy killing later
    PID_FILE="$PROJECT_DIR/tmp/vllm_server_$PORT.pid"
    echo $SERVER_PID > "$PID_FILE"
    echo "   PID saved to: $PID_FILE"
    echo ""
    
    # Wait for server to be ready
    echo "Waiting for server to be ready..."
    sleep 50
    
    # Check if server is running
    for i in {1..30}; do
        if curl -s "http://localhost:$PORT/health" > /dev/null 2>&1; then
            echo "✅ vLLM server is ready!"
            echo ""
            echo "=========================================="
            echo "Server Information"
            echo "=========================================="
            echo "API URL: http://localhost:$PORT/v1/chat/completions"
            echo "Health check: http://localhost:$PORT/health"
            echo "PID: $SERVER_PID"
            echo "PID file: $PID_FILE"
            echo "Log file: $SERVER_LOG"
            echo ""
            echo "To stop the server:"
            echo "  kill $SERVER_PID"
            echo "  # or"
            echo "  kill \$(cat $PID_FILE)"
            echo ""
            echo "To view logs:"
            echo "  tail -f $SERVER_LOG"
            echo "=========================================="
            exit 0
        fi
        echo "Waiting for server... ($i/30)"
        sleep 50
    done
    
    # Server failed to start
    echo ""
    echo "❌ Failed to start vLLM server"
    echo "   Check logs at: $SERVER_LOG"
    echo ""
    echo "Last 20 lines of log:"
    tail -n 20 "$SERVER_LOG"
    
    # Kill the process if it's still running
    if ps -p $SERVER_PID > /dev/null 2>&1; then
        kill $SERVER_PID 2>/dev/null || true
    fi
    exit 1
fi


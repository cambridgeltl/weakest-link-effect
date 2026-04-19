#!/bin/bash

# vLLM Server Stop Script
# This script stops a running vLLM server

# Default values
PORT=8000

# Function to print usage
usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Optional:"
    echo "  --port PORT      Port of the vLLM server to stop (default: 8000)"
    echo "  --all            Stop all vLLM servers"
    echo "  -h, --help       Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0                # Stop server on default port 8000"
    echo "  $0 --port 8001    # Stop server on port 8001"
    echo "  $0 --all          # Stop all vLLM servers"
}

# Parse command line arguments
STOP_ALL=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --port)
            PORT="$2"
            shift 2
            ;;
        --all)
            STOP_ALL=true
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

echo "=========================================="
echo "vLLM Server Stop"
echo "=========================================="

if [[ "$STOP_ALL" = true ]]; then
    echo "Stopping all vLLM servers..."
    echo ""
    
    # Find all vLLM server processes
    PIDS=$(pgrep -f "vllm.entrypoints.openai.api_server" || true)
    
    if [[ -z "$PIDS" ]]; then
        echo "No vLLM servers found running"
        exit 0
    fi
    
    echo "Found vLLM server processes: $PIDS"
    for PID in $PIDS; do
        echo "Stopping PID: $PID"
        kill $PID 2>/dev/null || true
        sleep 1
        
        # Force kill if still running
        if ps -p $PID > /dev/null 2>&1; then
            echo "Force stopping PID: $PID"
            kill -9 $PID 2>/dev/null || true
        fi
    done
    
    # Clean up all PID files
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
    rm -f "$PROJECT_ROOT/tmp/vllm_server_*.pid" 2>/dev/null || true
    
    echo ""
    echo "✅ All vLLM servers stopped"
    
else
    echo "Port: $PORT"
    echo ""
    
    # Check PID file first
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
    PID_FILE="$PROJECT_ROOT/tmp/vllm_server_$PORT.pid"
    
    if [[ -f "$PID_FILE" ]]; then
        PID=$(cat "$PID_FILE")
        echo "Found PID file: $PID_FILE"
        echo "PID: $PID"
        
        if ps -p $PID > /dev/null 2>&1; then
            echo "Stopping vLLM server (PID: $PID)..."
            kill $PID 2>/dev/null || true
            sleep 2
            
            # Force kill if still running
            if ps -p $PID > /dev/null 2>&1; then
                echo "Force stopping vLLM server (PID: $PID)..."
                kill -9 $PID 2>/dev/null || true
            fi
            
            echo "✅ vLLM server stopped"
        else
            echo "⚠️  Process $PID is not running (stale PID file)"
        fi
        
        # Clean up PID file
        rm -f "$PID_FILE"
    else
        echo "No PID file found at: $PID_FILE"
        echo "Trying to find server by port..."
        
        # Try to find process using the port
        PID=$(lsof -ti:$PORT 2>/dev/null || true)
        
        if [[ -n "$PID" ]]; then
            echo "Found process on port $PORT: PID $PID"
            echo "Stopping process..."
            kill $PID 2>/dev/null || true
            sleep 2
            
            # Force kill if still running
            if ps -p $PID > /dev/null 2>&1; then
                echo "Force stopping process (PID: $PID)..."
                kill -9 $PID 2>/dev/null || true
            fi
            
            echo "✅ Server stopped"
        else
            echo "⚠️  No server found running on port $PORT"
        fi
    fi
fi

echo "=========================================="


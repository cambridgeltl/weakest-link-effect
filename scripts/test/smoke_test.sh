#!/bin/bash
#
# Post-Reorganization Smoke Test
#
# Verifies all inference pipelines work after the eventbot merge and folder
# reorganization.  Runs 5 samples per dataset/config in NA mode.
#
# All output is logged. Use --monitor to tail the log from another terminal.
#
# Prerequisites:
#   - Must run inside an srun session with GPU access
#   - conda env "event" with vllm installed
#
# Usage:
#   cd "$(git rev-parse --show-toplevel)"   # repo root
#   ./scripts/test/smoke_test.sh                    # full run
#   ./scripts/test/smoke_test.sh --skip-server      # server already running
#   ./scripts/test/smoke_test.sh --monitor          # tail the log from another terminal
#

# ============================================================================
# Configuration
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON="$HOME/miniconda3/envs/event/bin/python"
MODEL="Qwen/Qwen2.5-7B-Instruct"
MODEL_SHORT="Qwen2.5-7B-Instruct"
PORT=8000
NUM_SAMPLES=5
RESULTS_DIR="$PROJECT_ROOT/results_smoke_test"
LOG_DIR="$PROJECT_ROOT/tmp"
LOG_FILE="$LOG_DIR/smoke_test.log"
SKIP_SERVER=false

# Parse args
while [ $# -gt 0 ]; do
    case $1 in
        --port) PORT="$2"; shift 2 ;;
        --skip-server) SKIP_SERVER=true; shift ;;
        --model) MODEL="$2"; shift 2 ;;
        --model-short) MODEL_SHORT="$2"; shift 2 ;;
        --monitor)
            # Just tail the log
            if [ -f "$LOG_DIR/smoke_test.log" ]; then
                echo "Monitoring smoke test log (Ctrl+C to stop):"
                tail -f "$LOG_DIR/smoke_test.log"
            else
                echo "No log file found at $LOG_DIR/smoke_test.log"
                echo "Start the smoke test first in another terminal."
            fi
            exit 0 ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --port PORT         vLLM server port (default: 8000)"
            echo "  --skip-server       Skip server startup (assumes already running)"
            echo "  --model MODEL       Full model name (default: Qwen/Qwen2.5-7B-Instruct)"
            echo "  --model-short NAME  Short model name for results dirs (default: Qwen2.5-7B-Instruct)"
            echo "  --monitor           Tail the log file from another terminal"
            echo ""
            echo "Log file: $LOG_FILE"
            echo "To monitor: $0 --monitor"
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

API_URL="http://localhost:$PORT/v1"

# Scripts
NEOQA_SPREAD=-m src.infer.event.run_inference
NEOQA_CROSS=-m src.infer.event.run_inference
MUSIQUE_SPREAD=-m src.infer.entity.run_inference
MUSIQUE_CROSS=-m src.infer.entity.run_inference

# Bank files
NEOQA_BANK="$PROJECT_ROOT/dataset/processed_neoqa_bank/neoqa_bank_18docs.jsonl"
MUSIQUE_2HOP_BANK="$PROJECT_ROOT/dataset/processed_musique_bank/musique_bank_18docs.jsonl"
MUSIQUE_3HOP_BANK="$PROJECT_ROOT/dataset/processed_musique_bank/musique_bank_3hop_ordered_18docs.jsonl"
MUSIQUE_4HOP_BANK="$PROJECT_ROOT/dataset/processed_musique_bank/musique_bank_4hop_ordered_18docs.jsonl"
WIKI2_BANK="$PROJECT_ROOT/dataset/processed_2wiki_bank/2wiki_bank_compositional_18docs.jsonl"

# ============================================================================
# Logging setup — run entire script through log file
# If not already logging, re-exec self with output piped to log file
# ============================================================================
mkdir -p "$LOG_DIR"
if [ -z "$_SMOKE_TEST_LOGGING" ]; then
    export _SMOKE_TEST_LOGGING=1
    echo "Logging to: $LOG_FILE"
    echo "Monitor with: $0 --monitor"
    echo ""
    "$0" "$@" 2>&1 | tee "$LOG_FILE"
    exit ${PIPESTATUS[0]}
fi

# ============================================================================
# Helpers
# ============================================================================
PASS_COUNT=0
FAIL_COUNT=0
RESULTS=()

check_result() {
    local label="$1"
    local result_dir="$2"
    local exit_code="$3"

    if [ "$exit_code" -ne 0 ]; then
        RESULTS+=("FAIL  $label  (script exited with code $exit_code)")
        ((FAIL_COUNT++))
        return
    fi

    # Find any .jsonl file in the result dir tree
    local jsonl_file
    jsonl_file=$(find "$result_dir" -name "*.jsonl" -newer "$RESULTS_DIR/.timestamp" 2>/dev/null | head -1)
    if [ -z "$jsonl_file" ]; then
        RESULTS+=("FAIL  $label  (no output JSONL found)")
        ((FAIL_COUNT++))
    else
        local lines
        lines=$(wc -l < "$jsonl_file")
        if [ "$lines" -ge "$NUM_SAMPLES" ]; then
            RESULTS+=("PASS  $label  ($lines records in $(basename "$jsonl_file"))")
            ((PASS_COUNT++))
        else
            RESULTS+=("FAIL  $label  (only $lines records, expected >= $NUM_SAMPLES)")
            ((FAIL_COUNT++))
        fi
    fi
}

echo "================================================================================"
echo "SMOKE TEST: Post-Reorganization Verification"
echo "================================================================================"
echo "Model:       $MODEL"
echo "Port:        $PORT"
echo "Samples:     $NUM_SAMPLES per test"
echo "Results dir: $RESULTS_DIR"
echo "Log file:    $LOG_FILE"
echo "Monitor:     ./scripts/test/smoke_test.sh --monitor"
echo "Started at:  $(date)"
echo "================================================================================"
echo ""

# ============================================================================
# Step 0: Check prerequisites
# ============================================================================
echo "[Step 0] Checking prerequisites..."
for f in "$NEOQA_SPREAD" "$NEOQA_CROSS" "$MUSIQUE_SPREAD" "$MUSIQUE_CROSS" \
         "$NEOQA_BANK" "$MUSIQUE_2HOP_BANK" "$MUSIQUE_3HOP_BANK" "$MUSIQUE_4HOP_BANK" "$WIKI2_BANK"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: Missing file: $f"
        exit 1
    fi
done
echo "  All scripts and bank files found."
echo ""

# ============================================================================
# Step 1: Start vLLM server
# ============================================================================
if [ "$SKIP_SERVER" = false ]; then
    echo "[Step 1] Starting vLLM server..."

    # Check GPU
    if ! nvidia-smi > /dev/null 2>&1; then
        echo "ERROR: No GPU detected. Run this inside an srun session."
        exit 1
    fi
    echo "  GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

    # Kill any stale process on this port
    if curl -s --max-time 3 "http://localhost:$PORT/health" > /dev/null 2>&1; then
        # Verify it's actually functional
        PROBE=$(curl -s --max-time 10 -w "%{http_code}" -o /dev/null -X POST "http://localhost:$PORT/v1/chat/completions" \
            -H "Content-Type: application/json" \
            -d "{\"model\": \"$MODEL\", \"messages\": [{\"role\": \"user\", \"content\": \"Hi\"}], \"max_tokens\": 5, \"temperature\": 0}" 2>/dev/null || echo "000")
        if [ "$PROBE" = "200" ]; then
            echo "  vLLM already running and functional on port $PORT, reusing."
        else
            echo "  Stale server on port $PORT (health OK but inference failed). Killing..."
            kill $(lsof -t -i :$PORT) 2>/dev/null || true
            sleep 3
            echo "  Starting fresh server..."
            "$SCRIPT_DIR/../infer/start_vllm_server.sh" \
                --model "$MODEL" \
                --port "$PORT" \
                --tensor-parallel-size 1 \
                --gpu-memory 0.90
        fi
    else
        echo "  No server on port $PORT. Starting..."
        "$SCRIPT_DIR/../infer/start_vllm_server.sh" \
            --model "$MODEL" \
            --port "$PORT" \
            --tensor-parallel-size 1 \
            --gpu-memory 0.90
    fi
else
    echo "[Step 1] Skipping server startup (--skip-server)"
fi

# Wait for health endpoint
echo "  Waiting for server health..."
for i in $(seq 1 120); do
    if curl -s --max-time 3 "http://localhost:$PORT/health" > /dev/null 2>&1; then
        echo "  Health endpoint OK after $((i * 5))s."
        break
    fi
    if [ "$i" -eq 120 ]; then
        echo "ERROR: Server not healthy after 10 minutes."
        echo "  Check vLLM log: $LOG_DIR/vllm_server_$PORT.log"
        exit 1
    fi
    sleep 5
done

# Warmup: send a real request to confirm model weights are loaded
echo "  Sending warmup request to verify model is loaded..."
for attempt in $(seq 1 12); do
    WARMUP_HTTP=$(curl -s --max-time 120 -w "%{http_code}" -o /dev/null -X POST "http://localhost:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\": \"$MODEL\", \"messages\": [{\"role\": \"user\", \"content\": \"Hi\"}], \"max_tokens\": 5, \"temperature\": 0}" 2>/dev/null || echo "000")
    if [ "$WARMUP_HTTP" = "200" ]; then
        echo "  Model is loaded and responding (attempt $attempt)."
        break
    fi
    if [ "$attempt" -eq 12 ]; then
        echo "ERROR: Model not responding after 12 warmup attempts."
        echo "  Last HTTP code: $WARMUP_HTTP"
        echo "  Check vLLM log: $LOG_DIR/vllm_server_$PORT.log"
        exit 1
    fi
    echo "  Warmup attempt $attempt got HTTP $WARMUP_HTTP, retrying in 30s..."
    sleep 30
done
echo ""

# ============================================================================
# Step 2: Run tests
# ============================================================================
mkdir -p "$RESULTS_DIR"
touch "$RESULTS_DIR/.timestamp"

TEST_NUM=0
TOTAL_TESTS=12  # 8 spread/cross (with all modes) + 4 ablation
NEOQA_GOLD="$PROJECT_ROOT/src/infer/neoqa/async_neoqa_inference_gold_only.py"
NEOQA_NODOC="$PROJECT_ROOT/src/infer/neoqa/async_neoqa_inference_no_docs.py"
MUSIQUE_GOLD=-m src.infer.entity.run_ablation
MUSIQUE_NODOC=-m src.infer.entity.run_ablation

run_test() {
    local label="$1"
    shift
    ((TEST_NUM++))
    echo "------------------------------------------------------------------------"
    echo "[Test $TEST_NUM/$TOTAL_TESTS] $label"
    echo "  Started: $(date)"
    echo "  CMD: $PYTHON $*"
    local rc=0
    "$PYTHON" "$@" || rc=$?
    echo "  Finished: $(date), exit code: $rc"
    check_result "$label" "$RESULTS_DIR" "$rc"
    echo ""
}

# --- NeoQA spread: test all 3 modes ---
run_test "NeoQA spread (na,matched,unmatched)" "$NEOQA_SPREAD" \
    --bank-file "$NEOQA_BANK" \
    --model "$MODEL_SHORT" \
    --api-url "$API_URL" \
    --groups "beginning" \
    --distances "1" \
    --modes "na,matched,unmatched" \
    --num-samples "$NUM_SAMPLES" \
    --results-dir "$RESULTS_DIR/neoqa/same_timeline/spread" \
    --num-threads 1

# --- NeoQA cross: runs all modes internally (na, matched, unmatched variants) ---
run_test "NeoQA cross (all modes)" "$NEOQA_CROSS" \
    --bank-file "$NEOQA_BANK" \
    --model "$MODEL_SHORT" \
    --api-url "$API_URL" \
    --local-indices "0" \
    --num-samples "$NUM_SAMPLES" \
    --results-dir "$RESULTS_DIR/neoqa/same_timeline/cross" \
    --num-threads 1

# --- MuSiQue 2-hop spread: test all 3 modes ---
run_test "MuSiQue 2-hop spread (na,matched,unmatched)" "$MUSIQUE_SPREAD" \
    --bank-file "$MUSIQUE_2HOP_BANK" \
    --model "$MODEL_SHORT" \
    --api-url "$API_URL" \
    --groups "beginning" \
    --distances "1" \
    --modes "na,matched,unmatched" \
    --num-samples "$NUM_SAMPLES" \
    --results-dir "$RESULTS_DIR/musique/2hop/spread" \
    --num-threads 1

# --- MuSiQue 2-hop cross: test all 3 modes ---
run_test "MuSiQue 2-hop cross (na,matched,unmatched)" "$MUSIQUE_CROSS" \
    --bank-file "$MUSIQUE_2HOP_BANK" \
    --model "$MODEL_SHORT" \
    --api-url "$API_URL" \
    --local-indices "0" \
    --pairs "beginning-midsection" \
    --modes "na,matched,unmatched" \
    --num-samples "$NUM_SAMPLES" \
    --results-dir "$RESULTS_DIR/musique/2hop/cross" \
    --num-threads 1

# --- MuSiQue 3-hop spread: test all 3 modes ---
run_test "MuSiQue 3-hop spread (na,matched,unmatched)" "$MUSIQUE_SPREAD" \
    --bank-file "$MUSIQUE_3HOP_BANK" \
    --model "$MODEL_SHORT" \
    --api-url "$API_URL" \
    --groups "beginning" \
    --distances "1" \
    --modes "na,matched,unmatched" \
    --num-samples "$NUM_SAMPLES" \
    --results-dir "$RESULTS_DIR/musique/multihop/spread_3hop" \
    --num-threads 1

# --- MuSiQue 4-hop spread: test all 3 modes ---
run_test "MuSiQue 4-hop spread (na,matched,unmatched)" "$MUSIQUE_SPREAD" \
    --bank-file "$MUSIQUE_4HOP_BANK" \
    --model "$MODEL_SHORT" \
    --api-url "$API_URL" \
    --groups "beginning" \
    --distances "1" \
    --modes "na,matched,unmatched" \
    --num-samples "$NUM_SAMPLES" \
    --results-dir "$RESULTS_DIR/musique/multihop/spread_4hop" \
    --num-threads 1

# --- 2Wiki spread: test all 3 modes ---
run_test "2Wiki spread (na,matched,unmatched)" "$MUSIQUE_SPREAD" \
    --bank-file "$WIKI2_BANK" \
    --model "$MODEL_SHORT" \
    --api-url "$API_URL" \
    --groups "beginning" \
    --distances "1" \
    --modes "na,matched,unmatched" \
    --num-samples "$NUM_SAMPLES" \
    --results-dir "$RESULTS_DIR/2wiki/composition/spread" \
    --num-threads 1

# --- 2Wiki cross: test all 3 modes ---
run_test "2Wiki cross (na,matched,unmatched)" "$MUSIQUE_CROSS" \
    --bank-file "$WIKI2_BANK" \
    --model "$MODEL_SHORT" \
    --api-url "$API_URL" \
    --local-indices "0" \
    --pairs "beginning-midsection" \
    --modes "na,matched,unmatched" \
    --num-samples "$NUM_SAMPLES" \
    --results-dir "$RESULTS_DIR/2wiki/composition/cross" \
    --num-threads 1

# --- Additional: NeoQA gold-only and no-doc ablation ---
run_test "NeoQA gold-only" "$NEOQA_GOLD" \
    --model "$MODEL_SHORT" \
    --api_url "http://localhost:$PORT/v1/chat/completions" \
    --num_samples "$NUM_SAMPLES" \
    --output_dir "$RESULTS_DIR/neoqa/same_timeline/gold_only"

run_test "NeoQA no-doc" "$NEOQA_NODOC" \
    --model "$MODEL_SHORT" \
    --api_url "http://localhost:$PORT/v1/chat/completions" \
    --num_samples "$NUM_SAMPLES" \
    --output_dir "$RESULTS_DIR/neoqa/same_timeline/no_doc_ablation"

run_test "MuSiQue gold-only" "$MUSIQUE_GOLD" \
    --bank-file "$MUSIQUE_2HOP_BANK" \
    --model "$MODEL_SHORT" \
    --api-url "http://localhost:$PORT/v1" \
    --num-samples "$NUM_SAMPLES" \
    --results-dir "$RESULTS_DIR/musique/2hop/gold_only"

run_test "MuSiQue no-doc" "$MUSIQUE_NODOC" \
    --bank-file "$MUSIQUE_2HOP_BANK" \
    --model "$MODEL_SHORT" \
    --api-url "http://localhost:$PORT/v1" \
    --num-samples "$NUM_SAMPLES" \
    --results-dir "$RESULTS_DIR/musique/2hop/no_doc_ablation"

# ============================================================================
# Step 3: Summary
# ============================================================================
echo ""
echo "================================================================================"
echo "SMOKE TEST RESULTS"
echo "================================================================================"
for r in "${RESULTS[@]}"; do
    echo "  $r"
done
echo ""
echo "  Total: $PASS_COUNT passed, $FAIL_COUNT failed (out of ${#RESULTS[@]} tests)"
echo "  Finished at: $(date)"
echo "  Log file: $LOG_FILE"
echo "================================================================================"

if [ "$FAIL_COUNT" -gt 0 ]; then
    echo ""
    echo "Some tests failed. Check the log for details:"
    echo "  cat $LOG_FILE"
    exit 1
else
    echo ""
    echo "All tests passed! The reorganized codebase is working correctly."
    echo ""
    echo "To clean up smoke test results:"
    echo "  rm -rf $RESULTS_DIR"
fi

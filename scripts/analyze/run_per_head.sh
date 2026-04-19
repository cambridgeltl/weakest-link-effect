#!/bin/bash
# Run per-head and per-layer analysis after background batch completes
# This script waits for the batch to finish, then runs both analyses
#
# Usage:
#   ./run_per_head.sh [--model MODEL_NAME]
#   ./run_per_head.sh --model Qwen/Qwen2.5-7B-Instruct

# Parse command-line arguments
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--model MODEL_NAME]"
            exit 1
            ;;
    esac
done

# Convert model name to directory-safe format (replace / with _)
MODEL_DIR=$(echo "$MODEL" | sed 's/\//_/g')

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Conda environment name (override with WLE_CONDA_ENV if yours differs).
: "${WLE_CONDA_ENV:=event}"
source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
conda activate "$WLE_CONDA_ENV" 2>/dev/null || true
cd "$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"

echo "Using model: $MODEL"
echo "Model directory: $MODEL_DIR"

echo "Waiting for background experiments to complete..."
while ps -p $(cat /tmp/attention_batch.pid 2>/dev/null) >/dev/null 2>&1; do
    sleep 60
    echo "Still waiting... ($(date))"
done

echo "Background experiments completed. Starting attention analyses..."
sleep 10  # Brief pause to ensure GPU memory is freed

# Run per-head and per-layer analysis for each completed experiment
for exp_dir in cross_midsection_tail_idx0 cross_midsection_tail_idx1 cross_beginning_midsection_idx0; do
    # Parse the directory name to get bucket pair and idx
    if [[ $exp_dir == cross_midsection_tail_idx* ]]; then
        bucket_pair="midsection_tail"
        idx=$(echo $exp_dir | grep -oP 'idx\K\d+')
        exp_type="cross"
    elif [[ $exp_dir == cross_beginning_midsection_idx* ]]; then
        bucket_pair="beginning_midsection"
        idx=$(echo $exp_dir | grep -oP 'idx\K\d+')
        exp_type="cross"
    else
        continue
    fi
    
    exp_short="mt"
    if [[ $bucket_pair == "beginning_midsection" ]]; then
        exp_short="bm"
    fi
    
    # Base output directory structure: {cross/spread}/{exp_setting}/
    base_out_dir="results_analysis/${MODEL_DIR}/attn/${exp_type}/${exp_dir}"
    
    echo "=== Starting per-head analysis for ${bucket_pair}_idx${idx} at $(date) ==="
    
    python src/att_heatmap/run_attention_per_head.py \
      --inputs results/multiatten_cross/${MODEL_DIR}/${bucket_pair}/idx${idx}/gold_pair_${exp_short}_idx${idx}_matched.jsonl \
      --compare-inputs results/multiatten_cross/${MODEL_DIR}/${bucket_pair}/idx${idx}/gold_pair_${exp_short}_idx${idx}_na.jsonl \
      --model "${MODEL}" \
      --out-dir ${base_out_dir}/head/ \
      --sample-size 20 \
      --dtype bf16 \
      --pair-filter matched_over_na \
      --valid-layers 1-26 2>&1 | tee /tmp/head_${exp_dir}.log
    
    echo "=== Completed per-head analysis for ${bucket_pair}_idx${idx} at $(date) ==="
    
    echo "=== Starting per-layer analysis for ${bucket_pair}_idx${idx} at $(date) ==="
    
    python src/att_heatmap/run_attention_stratum.py \
      --inputs results/multiatten_cross/${MODEL_DIR}/${bucket_pair}/idx${idx}/gold_pair_${exp_short}_idx${idx}_matched.jsonl \
      --compare-inputs results/multiatten_cross/${MODEL_DIR}/${bucket_pair}/idx${idx}/gold_pair_${exp_short}_idx${idx}_na.jsonl \
      --model "${MODEL}" \
      --out-dir ${base_out_dir}/layer/ \
      --sample-size 20 \
      --dtype bf16 \
      --pair-filter matched_over_na \
      --heatmap-scale log 2>&1 | tee /tmp/layer_${exp_dir}.log
    
    echo "=== Completed per-layer analysis for ${bucket_pair}_idx${idx} at $(date) ==="
done

echo "=== All attention analyses complete at $(date) ==="


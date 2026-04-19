#!/usr/bin/env bash
# Attention heatmap extraction + plotting for Qwen2.5-7B-Instruct, beginning bucket, dist1
# Run on a SLURM GPU node with conda env "event"
#
# Usage:
#   bash scripts/analyze/run_attn_heatmap_beginning.sh
#
# This script generates TWO sets of heatmaps:
#   1) matched_vs_na   (n=100, priority-based sampling, excludes matched✗+na✓)
#   2) matched_over_na (n=55,  strict: matched✓ AND na✗ only)
set -euo pipefail

PYTHON="$HOME/miniconda3/envs/event/bin/python"
MODEL="Qwen/Qwen2.5-7B-Instruct"
BASE_OUT="results_analysis_v1/attn/Qwen2.5-7B-Instruct"
MATCHED="results/neoqa_spread/Qwen2.5-7B-Instruct/beginning/gold_at_b_dist1_matched.jsonl"
NA="results/neoqa_spread/Qwen2.5-7B-Instruct/beginning/gold_at_b_dist1_na.jsonl"

echo "======================================================================"
echo "Step 1/4: Extract attention data (matched_vs_na, n=100)"
echo "======================================================================"
$PYTHON -m src.att_heatmap.extract_attention_data \
  --mode both \
  --matched-result "$MATCHED" \
  --na-result "$NA" \
  --analysis-type matched_vs_na \
  --bucket beginning \
  --model "$MODEL" \
  --out-dir "$BASE_OUT" \
  --sample-size 200 \
  --dtype bf16

DATA_DIR_VS="$BASE_OUT/matched_vs_na/beginning"
echo ""
echo "======================================================================"
echo "Step 2/4: Plot heatmaps for matched_vs_na"
echo "======================================================================"
$PYTHON -m src.att_heatmap.plot_layer_heatmaps --data-dir "$DATA_DIR_VS" --baseline-mode matched --diff-modes na
$PYTHON -m src.att_heatmap.plot_head_heatmaps  --data-dir "$DATA_DIR_VS" --baseline-mode matched --diff-modes na

echo ""
echo "======================================================================"
echo "Step 3/4: Extract attention data (matched_over_na, n=55)"
echo "======================================================================"
$PYTHON -m src.att_heatmap.extract_attention_data \
  --mode both \
  --matched-result "$MATCHED" \
  --na-result "$NA" \
  --analysis-type matched_over_na \
  --bucket beginning \
  --model "$MODEL" \
  --out-dir "$BASE_OUT" \
  --sample-size 55 \
  --dtype bf16

DATA_DIR_OVER="$BASE_OUT/matched_over_na/beginning"
echo ""
echo "======================================================================"
echo "Step 4/4: Plot heatmaps for matched_over_na"
echo "======================================================================"
$PYTHON -m src.att_heatmap.plot_layer_heatmaps --data-dir "$DATA_DIR_OVER" --baseline-mode matched --diff-modes na
$PYTHON -m src.att_heatmap.plot_head_heatmaps  --data-dir "$DATA_DIR_OVER" --baseline-mode matched --diff-modes na

echo ""
echo "======================================================================"
echo "Done! Output directories:"
echo "  - matched_vs_na:   $DATA_DIR_VS"
echo "  - matched_over_na: $DATA_DIR_OVER"
echo "======================================================================"

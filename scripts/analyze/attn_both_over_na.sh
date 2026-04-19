#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:-Qwen/Qwen2.5-7B-Instruct}"
MODEL_SHORT="${MODEL##*/}"
BUCKET="beginning"
BASE_OUT="results_analysis/attn/${MODEL_SHORT}"
DATA_DIR="$BASE_OUT/both_over_na/${BUCKET}"
RESULT_ROOT="results/musique_spread/${MODEL_SHORT}/${BUCKET}"
PYTHON_BIN="$HOME/miniconda3/envs/event/bin/python"
SAMPLE_SIZE="${SAMPLE_SIZE:-20}"

"$PYTHON_BIN" -m src.att_heatmap.extract_attention_data \
  --mode both \
  --matched-result   "${RESULT_ROOT}/gold_at_b_dist1_matched.jsonl" \
  --unmatched-result "${RESULT_ROOT}/gold_at_b_dist1_unmatchedt.jsonl" \
  --na-result        "${RESULT_ROOT}/gold_at_b_dist1_na.jsonl" \
  --analysis-type both_over_na \
  --bank-file dataset/processed_musique_bank/musique_bank_18docs.jsonl \
  --model "$MODEL" \
  --out-dir "$BASE_OUT" \
  --sample-size "$SAMPLE_SIZE" \
  --dtype bf16

"$PYTHON_BIN" -m src.att_heatmap.plot_layer_heatmaps --data-dir "$DATA_DIR" --baseline-mode matched --diff-modes na
"$PYTHON_BIN" -m src.att_heatmap.plot_head_heatmaps  --data-dir "$DATA_DIR" --baseline-mode matched --diff-modes na

"$PYTHON_BIN" -m src.att_heatmap.plot_layer_heatmaps --data-dir "$DATA_DIR" --baseline-mode unmatched --diff-modes na
"$PYTHON_BIN" -m src.att_heatmap.plot_head_heatmaps  --data-dir "$DATA_DIR" --baseline-mode unmatched --diff-modes na

"$PYTHON_BIN" -m src.att_heatmap.plot_span_bar_comparison \
  --data-dir "$DATA_DIR" \
  --modes matched,unmatched,na \
  --topk 5
"$PYTHON_BIN" -m src.att_heatmap.plot_gold_focus_curve --data-dir "$DATA_DIR"

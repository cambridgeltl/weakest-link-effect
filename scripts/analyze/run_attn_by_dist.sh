#!/usr/bin/env bash
set -euo pipefail

MODEL="Qwen/Qwen3-8B"
BASE_RESULTS="results/neoqa_spread/Qwen3-8B/tail"
BASE_OUT="results_analysis/attn/Qwen3-8B"
IDX_DIR="results_analysis/attn/Qwen3-8B/tail"
PY="$HOME/miniconda3/envs/event/bin/python"

run_plots() {
  local data_dir="$1"
  local baseline="$2"
  local compare="$3"

  ${PY} -m src.att_heatmap.plot_layer_heatmaps \
    --data-dir "${data_dir}" \
    --baseline-mode "${baseline}" \
    --diff-modes "${compare}"

  ${PY} -m src.att_heatmap.plot_gold_focus_curve --data-dir "${data_dir}"

  ${PY} -m src.att_heatmap.plot_span_bar_comparison \
    --data-dir "${data_dir}" \
    --modes "${baseline},${compare}"

  ${PY} -m src.att_heatmap.plot_head_heatmaps \
    --data-dir "${data_dir}" \
    --baseline-mode "${baseline}" \
    --diff-modes "${compare}"
}

for dist in 1 2 3 4 5; do
  # 1) unmatched_vs_matched (use saved index array)
  OUT_DIR="${BASE_OUT}/dist${dist}/unmatched_vs_matched"
  IDX_FILE="${IDX_DIR}/matched_wrong_both_unmatched_correct_idx_dist${dist}.npy"

  ${PY} -m src.att_heatmap.extract_attention_data \
    --mode both \
    --matched-result "${BASE_RESULTS}/gold_at_t_dist${dist}_matched.jsonl" \
    --unmatched-result "${BASE_RESULTS}/gold_at_t_dist${dist}_unmatchedb.jsonl" \
    --model "${MODEL}" \
    --out-dir "${OUT_DIR}" \
    --bucket tail \
    --sample-size 1 \
    --index-file "${IDX_FILE}" \
    --dtype bf16

  run_plots "${OUT_DIR}/tail" "unmatched" "matched"

  # 2) matched_vs_na
  OUT_DIR="${BASE_OUT}/dist${dist}/matched_vs_na"

  ${PY} -m src.att_heatmap.extract_attention_data \
    --mode both \
    --matched-result "${BASE_RESULTS}/gold_at_t_dist${dist}_matched.jsonl" \
    --na-result "${BASE_RESULTS}/gold_at_t_dist${dist}_na.jsonl" \
    --analysis-type matched_over_na \
    --model "${MODEL}" \
    --out-dir "${OUT_DIR}" \
    --bucket tail \
    --sample-size 1 \
    --dtype bf16

  run_plots "${OUT_DIR}/matched_over_na/tail" "matched" "na"

  # 3a) unmatchedm_vs_na
  OUT_DIR="${BASE_OUT}/dist${dist}/unmatchedm_vs_na"

  ${PY} -m src.att_heatmap.extract_attention_data \
    --mode both \
    --unmatched-result "${BASE_RESULTS}/gold_at_t_dist${dist}_unmatchedm.jsonl" \
    --na-result "${BASE_RESULTS}/gold_at_t_dist${dist}_na.jsonl" \
    --analysis-type unmatched_over_na \
    --model "${MODEL}" \
    --out-dir "${OUT_DIR}" \
    --bucket tail \
    --sample-size 1 \
    --dtype bf16

  run_plots "${OUT_DIR}/unmatched_over_na/tail" "unmatched" "na"

  # 3b) unmatchedb_vs_na
  OUT_DIR="${BASE_OUT}/dist${dist}/unmatchedb_vs_na"

  ${PY} -m src.att_heatmap.extract_attention_data \
    --mode both \
    --unmatched-result "${BASE_RESULTS}/gold_at_t_dist${dist}_unmatchedb.jsonl" \
    --na-result "${BASE_RESULTS}/gold_at_t_dist${dist}_na.jsonl" \
    --analysis-type unmatched_over_na \
    --model "${MODEL}" \
    --out-dir "${OUT_DIR}" \
    --bucket tail \
    --sample-size 1 \
    --dtype bf16

  run_plots "${OUT_DIR}/unmatched_over_na/tail" "unmatched" "na"
done


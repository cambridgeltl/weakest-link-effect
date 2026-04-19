#!/bin/bash
set -e
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate event

BASE_OUT="results_analysis/attn/Qwen3-8B"

run_plots() {
    local data_dir="$1"
    local mode1="$2"
    local mode2="$3"

    echo "Running plots for $data_dir ($mode1 vs $mode2)"
    if [ ! -d "$data_dir" ]; then
        echo "Warning: Directory $data_dir does not exist. Skipping."
        return
    fi

    python -m src.att_heatmap.plot_layer_heatmaps \
        --data-dir "$data_dir" \
        --diff-modes "$mode2" \
        --baseline-mode "$mode1"

    python -m src.att_heatmap.plot_head_heatmaps \
        --data-dir "$data_dir" \
        --diff-modes "$mode2" \
        --baseline-mode "$mode1"

    python -m src.att_heatmap.plot_span_bar_comparison \
        --data-dir "$data_dir" \
        --modes "$mode1,$mode2"
}

for dist in {1..5}; do
    echo "=== Processing dist $dist ==="
    
    # 1) unmatched_vs_matched
    OUT_DIR="${BASE_OUT}/dist${dist}/unmatched_vs_matched"
    run_plots "${OUT_DIR}/tail" "unmatched" "matched"

    # 2) matched_vs_na
    OUT_DIR="${BASE_OUT}/dist${dist}/matched_vs_na"
    run_plots "${OUT_DIR}/matched_over_na/tail" "matched" "na"

    # 3a) unmatchedm_vs_na
    OUT_DIR="${BASE_OUT}/dist${dist}/unmatchedm_vs_na"
    run_plots "${OUT_DIR}/unmatched_over_na/tail" "unmatched" "na"

    # 3b) unmatchedb_vs_na
    OUT_DIR="${BASE_OUT}/dist${dist}/unmatchedb_vs_na"
    run_plots "${OUT_DIR}/unmatched_over_na/tail" "unmatched" "na"
done

#!/bin/bash
# Run multi-hop (3-hop + 4-hop) placement inference experiments.
#
# Usage:
#   bash scripts/run_multihop_inference.sh [MODEL] [API_URL]
#
# Uses the unified entity CLI: python -m src.infer.entity.run_placement

set -e

MODEL=${1:-"Qwen/Qwen2.5-7B-Instruct"}
API_URL=${2:-"http://localhost:8000/v1"}
PYTHON="$HOME/miniconda3/envs/event/bin/python"
OUTPUT_ROOT="results/musique/multihop/placement"
MODES="na,matched,unmatched"
NUM_THREADS=15

MODEL_SHORT="${MODEL##*/}"

BANK_3HOP="dataset/processed_musique_bank/musique_bank_3hop_ordered_18docs.jsonl"
BANK_4HOP="dataset/processed_musique_bank/musique_bank_4hop_ordered_18docs.jsonl"
OUT_3HOP="${OUTPUT_ROOT}/3hop/${MODEL_SHORT}"
OUT_4HOP="${OUTPUT_ROOT}/4hop/${MODEL_SHORT}"

# 3-hop placement configs: baselines (shifting windows) + one-bad-apple + topology + topology_last_sep
CONFIGS_3HOP=(
    all_beginning all_midsection all_tail
    2B_1M 2B_1T 2M_1T
    topology_B topology_M topology_T
    topology_last_sep_B topology_last_sep_M topology_last_sep_T
)

# 4-hop placement configs
CONFIGS_4HOP=(
    all_beginning all_midsection all_tail
    3B_1M 3B_1T 3M_1T
    topology_B topology_M topology_T
    topology_last_sep_B topology_last_sep_M topology_last_sep_T
)

run_config() {
    local num_hops="$1"
    local bank="$2"
    local out_dir="$3"
    local config_name="$4"

    "$PYTHON" -m src.infer.entity.run_placement \
        --bank-file "$bank" \
        --output-dir "$out_dir" \
        --model "$MODEL" \
        --api-url "$API_URL" \
        --num-hops "$num_hops" \
        --config-name "$config_name" \
        --modes "$MODES" \
        --num-threads "$NUM_THREADS"
}

echo "=========================================="
echo "Running 3-hop placement experiments ($MODEL_SHORT)"
echo "=========================================="
for cfg in "${CONFIGS_3HOP[@]}"; do
    echo ""
    echo "--- 3-hop / $cfg ---"
    run_config 3 "$BANK_3HOP" "$OUT_3HOP" "$cfg"
done

echo ""
echo "=========================================="
echo "Running 4-hop placement experiments ($MODEL_SHORT)"
echo "=========================================="
for cfg in "${CONFIGS_4HOP[@]}"; do
    echo ""
    echo "--- 4-hop / $cfg ---"
    run_config 4 "$BANK_4HOP" "$OUT_4HOP" "$cfg"
done

echo ""
echo "✅ Done: multihop placement inference for $MODEL_SHORT"

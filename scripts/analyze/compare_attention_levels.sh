#!/bin/bash
#
# Compare position-level vs token-level attention results
#
# Usage:
#   bash scripts/analyze/compare_attention_levels.sh MODEL DOC_COUNT
#
# Arguments:
#   MODEL:     Hugging Face model identifier with slashes (e.g., meta-llama/Meta-Llama-3-8B-Instruct)
#   DOC_COUNT: 3 or 9 (number of documents in the experiment)

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 MODEL DOC_COUNT" >&2
    exit 1
fi

MODEL="$1"
DOC_COUNT="$2"

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE_DIR=$(cd "$SCRIPT_DIR/../.." && pwd)
cd "$BASE_DIR"

echo "================================================================================"
echo "  COMPARING POSITION-LEVEL VS TOKEN-LEVEL ATTENTION"
echo "================================================================================"
echo "Model:         $MODEL"
echo "Document Count: ${DOC_COUNT} documents"
echo ""

# Set paths
BASE_RESULTS_PATH="$BASE_DIR/results_zs/neoqa_random_noise"
MODEL_CLEAN=$(echo "$MODEL" | sed 's/\//_/g' | sed 's/\./_/g')
OUTPUT_DIR="$BASE_DIR/results_zs/analysis/attention_level_comparison_${MODEL_CLEAN}_${DOC_COUNT}docs"

echo "Base results path: $BASE_RESULTS_PATH"
echo "Output directory:  $OUTPUT_DIR"
echo ""

# Check if both attention level results exist
POSITION_DIR="$BASE_RESULTS_PATH/$MODEL_CLEAN/${DOC_COUNT}docs/att9_position"
TOKEN_DIR="$BASE_RESULTS_PATH/$MODEL_CLEAN/${DOC_COUNT}docs/att9_token"

if [ ! -d "$POSITION_DIR" ]; then
    echo "ERROR: Position-level results not found: $POSITION_DIR"
    exit 1
fi

if [ ! -d "$TOKEN_DIR" ]; then
    echo "ERROR: Token-level results not found: $TOKEN_DIR"
    exit 1
fi

echo "✓ Found position-level results"
echo "✓ Found token-level results"
echo ""

# Run comparison
echo "Running comparison analysis..."
echo ""

conda run -n event python "$BASE_DIR/src/analyze/compare_attention_levels.py" \
    --model "$MODEL" \
    --doc-count "$DOC_COUNT" \
    --base-path "$BASE_RESULTS_PATH" \
    --output-dir "$OUTPUT_DIR"

echo ""
echo "================================================================================"
echo "  ANALYSIS COMPLETE"
echo "================================================================================"
echo ""
echo "Results saved to: $OUTPUT_DIR"
echo ""
echo "Generated files:"
echo "  - attention_level_comparison.csv      : Summary statistics"
echo "  - position_by_position_comparison.csv : Detailed position comparison"
echo "  - attention_level_comparison.png      : Overall comparison chart"
echo "  - position_by_position_comparison.png : Position-specific comparison"
echo ""
echo "================================================================================"


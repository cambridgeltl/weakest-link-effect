#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:-Qwen/Qwen2.5-7B-Instruct}"
MODEL_SHORT="${MODEL##*/}"
BUCKET="beginning"
BASE_OUT="results_analysis/attn/${MODEL_SHORT}"
DATA_DIR="$BASE_OUT/unmatched_over_na/${BUCKET}"
RESULT_ROOT="results/musique_spread/${MODEL_SHORT}/${BUCKET}"
PYTHON_BIN="$HOME/miniconda3/envs/event/bin/python"
SAMPLE_SIZE="${SAMPLE_SIZE:-20}"

"$PYTHON_BIN" -m src.att_heatmap.extract_attention_data \
  --mode both \
  --unmatched-result "${RESULT_ROOT}/gold_at_b_dist1_unmatchedt.jsonl" \
  --na-result        "${RESULT_ROOT}/gold_at_b_dist1_na.jsonl" \
  --analysis-type unmatched_over_na \
  --bank-file dataset/processed_musique_bank/musique_bank_18docs.jsonl \
  --model "$MODEL" \
  --out-dir "$BASE_OUT" \
  --sample-size "$SAMPLE_SIZE" \
  --dtype bf16

# Copy unmatched outputs to matched filenames for plotting
cp -f "$DATA_DIR/layer_span_mean_unmatched.npy" "$DATA_DIR/layer_span_mean_matched.npy"
cp -f "$DATA_DIR/layer_span_se_unmatched.npy" "$DATA_DIR/layer_span_se_matched.npy"
cp -f "$DATA_DIR/head_span_mean_unmatched.npy" "$DATA_DIR/head_span_mean_matched.npy"

# Update metadata to include matched entry mirroring unmatched
"$PYTHON_BIN" - <<'PY' "$DATA_DIR"
import json, sys
from pathlib import Path
base = Path(sys.argv[1])
for meta_name in ["attention_metadata.json", "head_analysis_metadata.json"]:
    p = base / meta_name
    if not p.exists():
        continue
    data = json.loads(p.read_text())
    num = data.setdefault("num_examples", {})
    if "matched" not in num and "unmatched" in num:
        num["matched"] = num["unmatched"]
    modes = set(data.get("modes", []))
    if "matched" not in modes and "unmatched" in modes:
        modes.add("matched")
        data["modes"] = sorted(modes)
    attn = data.setdefault("attention_positions", {})
    if "matched" not in attn and "unmatched" in attn:
        attn["matched"] = attn["unmatched"]
    p.write_text(json.dumps(data, indent=2))
PY

"$PYTHON_BIN" -m src.att_heatmap.plot_layer_heatmaps --data-dir "$DATA_DIR" --baseline-mode unmatched --diff-modes na
"$PYTHON_BIN" -m src.att_heatmap.plot_head_heatmaps  --data-dir "$DATA_DIR" --baseline-mode unmatched --diff-modes na
"$PYTHON_BIN" -m src.att_heatmap.plot_span_bar_comparison \
  --data-dir "$DATA_DIR" \
  --modes unmatched,na \
  --topk 5
"$PYTHON_BIN" -m src.att_heatmap.plot_gold_focus_curve --data-dir "$DATA_DIR"
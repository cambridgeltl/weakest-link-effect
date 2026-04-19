# Dynamic Gold & Attention Position Detection

## Overview

The attention heatmap scripts now automatically detect and track:
1. **Gold document positions** - which documents contain the answer
2. **Attention instruction positions** - which documents are mentioned in the attention instruction

These positions are extracted from the input JSONL records and saved to `attention_metadata.json` for downstream plotting.

---

## Changes Made

### 1. `run_attention_stratum.py`

**What changed:**
- Extracts `gold_positions` and `attention_positions` from each input record
- Tracks positions across all examples in the sample
- Saves metadata to `attention_metadata.json` in the output directory

**Key fields extracted from JSONL:**
```python
rec.get("gold_positions")        # e.g., [6, 12] - 0-indexed gold doc positions
rec.get("attention_positions")   # e.g., [6, 12] - 0-indexed mentioned doc positions
```

**Example JSONL record:**
```json
{
  "idx": 0,
  "prompt": "...",
  "gold_positions": [6, 12],           # Gold docs at indices 6 and 12
  "attention_positions": [6, 12],      # Attention instruction mentions docs 7 and 13 (1-indexed in text)
  "mode": "matched",
  ...
}
```

**Metadata saved:**
```json
{
  "gold_positions": [6, 12],
  "attention_positions_matched": [6, 12],
  "attention_positions_compare": [],     // Empty for NA condition
  "doc_offset": 4,
  "num_documents": 18
}
```

### 2. `plot_docs_only.py`

**What changed:**
- Automatically reads `attention_metadata.json` if available
- Falls back to command-line arguments if metadata not found
- Command-line args can override metadata if needed

**Priority order:**
1. Command-line `--gold-docs` / `--instructed-docs` (highest priority)
2. `attention_metadata.json` file
3. Default values `(0, 1)` (lowest priority)

---

## Usage Examples

### Running the attention extraction (creates metadata automatically):

```bash
cd "$(git rev-parse --show-toplevel)"

python src/att_heatmap/run_attention_stratum.py \
  --inputs results/multiatten_cross/Qwen_Qwen2.5-7B-Instruct/midsection_tail/idx0/gold_pair_mt_idx0_matched.jsonl \
  --compare-inputs results/multiatten_cross/Qwen_Qwen2.5-7B-Instruct/midsection_tail/idx0/gold_pair_mt_idx0_na.jsonl \
  --model Qwen/Qwen2.5-7B-Instruct \
  --out-dir results_analysis/Qwen_Qwen2.5-7B-Instruct/attn/cross_mt_idx0/ \
  --sample-size 20 \
  --dtype bf16 \
  --pair-filter matched_correct_na_incorrect \
  --span-aggregation mean \
  --heatmap-scale linear
```

**Output:**
- `attention_metadata.json` - contains extracted positions
- `layer_span_mean_matched.npy` - attention data
- `attn_heatmap_matched.png` - full heatmap
- etc.

### Plotting documents-only (uses metadata automatically):

```bash
python src/att_heatmap/plot_docs_only.py \
  --data-dir results_analysis/Qwen_Qwen2.5-7B-Instruct/attn/cross_mt_idx0/ \
  --scale log
```

**Output:**
```
Loading metadata from .../attention_metadata.json
  Gold positions: (6, 12)
  Attention positions (matched): (6, 12)
  Attention positions (compare): ()
Saved: .../docs_only_matched.png
Saved: .../gold_docs_curve_matched.png
...
```

### Overriding with command-line args (if needed):

```bash
python src/att_heatmap/plot_docs_only.py \
  --data-dir results_analysis/Qwen_Qwen2.5-7B-Instruct/attn/cross_mt_idx0/ \
  --scale log \
  --gold-docs 0 3 \
  --instructed-docs 0
```

---

## How Position Extraction Works

### 1. Extraction Logic

For each example processed:
```python
# From matched records
gpos = rec.get("gold_positions") or []        # [6, 12]
apos = rec.get("attention_positions") or []   # [6, 12]

# From compare records (NA)
cmp_apos = paired.get("attention_positions") or []  # [] (no instruction)
```

### 2. Aggregation Across Examples

When processing multiple examples (e.g., `--sample-size 20`):

**For gold positions:**
- Use the most common gold position tuple across all examples
- Example: If 18/20 examples have `(6, 12)` and 2 have `(3, 9)`, use `(6, 12)`

**For attention positions:**
- Collect all mentioned positions across all examples
- Count frequency of each position
- Return sorted tuple of all mentioned positions
- Example: If positions are `[6, 12]` in all examples → `(6, 12)`

### 3. Fallback Logic

If no gold positions found in JSONL:
- Infer from last layer attention: top 2 documents with highest attention

---

## Visual Markers in Plots

### docs_only_matched.png / docs_only_compare.png

**Y-axis labels:**
- `doc_7*` - Gold document (marked with `*`)
- `doc_13*` - Another gold document (marked with `*`)
- **Red bold** - Documents mentioned in attention instruction

**Example:**
```
doc_18
doc_17
...
doc_13*    ← Gold document, marked with * (red bold if instructed)
doc_12
...
doc_7*     ← Gold document, marked with * (red bold if instructed)
doc_6
...
doc_1
```

### docs_only_diff.png

**Shows:** `matched - compare` (effect of attention instruction)
- Positive values (red): more attention in matched condition
- Negative values (blue): less attention in matched condition
- Gold docs marked with `*`
- Instructed docs in red bold

---

## Experiment-Specific Position Patterns

### Document Positioning Schema

**18 documents organized in 3 buckets:**
- **Beginning:** positions 0-5 (doc_1 to doc_6)
- **Midsection:** positions 6-11 (doc_7 to doc_12)
- **Tail:** positions 12-17 (doc_13 to doc_18)

### Spread Experiments (same bucket, varying distance)

**Spread dist3_b:**
```json
{
  "gold_positions": [0, 3],      // doc_1 and doc_4 (distance=3, beginning bucket)
  "attention_positions": [0, 3]
}
```

**Adjacent beginning:**
```json
{
  "gold_positions": [0, 1],      // doc_1 and doc_2 (distance=1, adjacent at start)
  "attention_positions": [0, 1]
}
```

### Cross-Bucket Experiments (different buckets, same local index)

**Cross mt_idx0 (midsection-tail, local index 0):**
```json
{
  "gold_positions": [6, 12],     // doc_7 (mid slot 0) and doc_13 (tail slot 0)
  "attention_positions": [6, 12],
  "local_index": 0
}
```

**Cross mt_idx1 (midsection-tail, local index 1):**
```json
{
  "gold_positions": [7, 13],     // doc_8 (mid slot 1) and doc_14 (tail slot 1)
  "attention_positions": [7, 13],
  "local_index": 1
}
```

**Cross mt_idx2 (midsection-tail, local index 2):**
```json
{
  "gold_positions": [8, 14],     // doc_9 (mid slot 2) and doc_15 (tail slot 2)
  "attention_positions": [8, 14],
  "local_index": 2
}
```

**Cross bm_idx0 (beginning-midsection, local index 0):**
```json
{
  "gold_positions": [0, 6],      // doc_1 (beg slot 0) and doc_7 (mid slot 0)
  "attention_positions": [0, 6],
  "local_index": 0
}
```

**Cross bt_idx0 (beginning-tail, local index 0):**
```json
{
  "gold_positions": [0, 12],     // doc_1 (beg slot 0) and doc_13 (tail slot 0)
  "attention_positions": [0, 12],
  "local_index": 0
}
```

### NA Condition (no attention instruction)
```json
{
  "gold_positions": [6, 12],     // Same gold docs as matched
  "attention_positions": [],      // No instruction → empty
  "mode": "na"
}
```

### Key Insight: Matched Alignment

**"Matched attention instruction"** means `attention_positions` EXACTLY match `gold_positions`.

For any experiment setting (spread/cross, any distance, any local index):
- **Matched:** `attention_positions == gold_positions`
- **NA:** `attention_positions == []`
- **Unmatched:** `attention_positions != gold_positions` (intentionally misaligned)

---

## Validation

### Check if positions are detected correctly:

```bash
# After running run_attention_stratum.py:
cat results_analysis/Qwen_Qwen2.5-7B-Instruct/attn/cross_mt_idx0/attention_metadata.json
```

**Expected output:**
```json
{
  "gold_positions": [6, 12],
  "attention_positions_matched": [6, 12],
  "attention_positions_compare": [],
  "doc_offset": 4,
  "num_documents": 18
}
```

### Verify in plots:

1. **Gold docs marked with `*`:**
   - Check that `doc_7*` and `doc_13*` have asterisks
   
2. **Instructed docs in red:**
   - Check that `doc_7` and `doc_13` are in red bold in matched plots
   - Check that NO docs are red in compare plots (NA has no instruction)

3. **Gold focus curves:**
   - Check that `doc_7 (gold)` and `doc_13 (gold)` are plotted
   - Check that the legend shows correct document numbers

---

## Troubleshooting

### Issue: Wrong gold documents marked

**Cause:** Input JSONL doesn't have `gold_positions` field, or it's inconsistent

**Solution:**
1. Check input JSONL structure: `head -1 input.jsonl | python3 -m json.tool`
2. Verify `gold_positions` field exists and is correct
3. If needed, override with CLI: `--gold-docs 6 12`

### Issue: No red highlighting for instructed documents

**Cause:** 
- `attention_positions` field missing in JSONL
- NA condition (correctly no instruction)

**Solution:**
1. Check matched JSONL has `attention_positions` field
2. Verify metadata.json has non-empty `attention_positions_matched`
3. For NA: this is expected behavior (no instruction = no highlighting)

### Issue: Metadata file not created

**Cause:** `run_attention_stratum.py` didn't process successfully

**Solution:**
1. Check if any examples were processed (look for "Processed X/Y" messages)
2. Check if output directory exists and is writable
3. Re-run with `--sample-size 1` to debug

---

## Benefits

✅ **Automatic:** No manual specification of gold/attention positions needed

✅ **Accurate:** Reads directly from experiment configuration in JSONL

✅ **Flexible:** Works across different experiment settings (spread/cross/adjacent)

✅ **Verifiable:** Saves metadata.json for inspection

✅ **Overridable:** Can still use CLI args if needed

---

## Next Steps

When running new experiments:

1. Run `run_attention_stratum.py` → creates metadata automatically
2. Run `plot_docs_only.py` → uses metadata automatically
3. Check plots to verify gold/instructed docs are correctly marked
4. If wrong, check JSONL structure or override with CLI args


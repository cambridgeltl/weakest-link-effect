# Attention Heatmap Pipeline

This tooling supports per-mode attention analysis for both **NeoQA** and
**MuSiQue** experiments.  Each run of `extract_attention_data.py` ingests
matched / unmatched / NA result files and emits per-mode tensors plus metadata
describing sample counts, document counts, attention targets, and gold doc
placement.  All commands below assume you are inside the repo root and launch
Python via `conda run -n event` (or by activating the `event` env first).

## Recommended Workflow

1. **Base extraction.** Run the extractor with one comparison (matched vs NA or
   unmatched vs NA) to confirm prompt reconstruction, chat templates, and GPU
   capacity.

   *NeoQA example:*
   ```
   conda run -n event python -m src.att_heatmap.extract_attention_data \
     --mode both \
     --matched-result <path>/matched.jsonl \
     --na-result <path>/na.jsonl \
     --analysis-type matched_over_na \
     --model Qwen/Qwen2.5-7B-Instruct \
     --out-dir results_analysis/attn/Qwen2.5-7B-Instruct \
     --sample-size 20 --dtype bf16
   ```

   *MuSiQue example:*
   ```
   conda run -n event python -m src.att_heatmap.extract_attention_data \
     --mode both \
     --matched-result   results/musique_spread/Qwen2.5-7B-Instruct/beginning/gold_at_b_dist1_matched.jsonl \
     --na-result        results/musique_spread/Qwen2.5-7B-Instruct/beginning/gold_at_b_dist1_na.jsonl \
     --analysis-type matched_over_na \
     --bank-file dataset/processed_musique_bank/musique_bank_18docs.jsonl \
     --model Qwen/Qwen2.5-7B-Instruct \
     --out-dir results_analysis/attn/Qwen2.5-7B-Instruct \
     --sample-size 20 --dtype bf16
   ```

2. **Expand comparisons.** For other analyses (unmatched vs NA, both vs NA,
   cross-bucket pairs) point the flags to the appropriate JSONL files.
   - **NeoQA**: unless you override `--bank-file`, the script will load
     `dataset/processed_neoqa_bank/neoqa_bank_18docs.jsonl` for prompt
     reconstruction when records lack `prompt` text.
   - **MuSiQue**: pass `--bank-file dataset/processed_musique_bank/musique_bank_18docs.jsonl`
     so prompts can be reconstructed.

   The extractor samples shared experiments, records per-mode counts, and writes:
   ```
   layer_span_mean_<mode>.npy
   layer_span_se_<mode>.npy
   head_span_mean_<mode>.npy
   attention_metadata.json
   head_analysis_metadata.json
   ```

3. **Generate plots.**
   ```
   python -m src.att_heatmap.plot_layer_heatmaps --data-dir <run_dir>
   python -m src.att_heatmap.plot_head_heatmaps --data-dir <run_dir>
   python -m src.att_heatmap.plot_gold_focus_curve --data-dir <run_dir>
   python -m src.att_heatmap.plot_span_bar_comparison --data-dir <run_dir> --topk 5
   ```

## Key Changes & Checks

- Document-only heatmaps are normalized internally, while full-span heatmaps
  use raw attention mass. Titles now include the per-mode sample count so it is
  obvious when fewer than 20 examples were available.
- Metadata tracks the actual number of documents detected in each prompt.
  Plotters use this value instead of a hard-coded 18 and will fail fast if
  `layer_span_mean_matched.npy` / `head_span_mean_matched.npy` are missing.
- Metadata now also stores the MuSiQue bucket and `analysis_type`, plus a
  `comparison_label` string that the plotting scripts display to show which
  spread/cross configuration each figure summarizes.
- When running Qwen3-8B in reasoning mode, pass `--enable-thinking`; when the
  flag is omitted the extractor still uses the chat template but appends
  `</no_think>` so the model runs in no-thinking mode just like the VLLM
  deployment.
- Difference plots (`matched_vs_<mode>`) are generated automatically when
  multiple modes are present.
- The new `plot_span_bar_comparison.py` script renders grouped bar charts for
  the top-K spans, making it easy to compare matched vs. unmatched vs. NA
  attention allocations.

## Data & Assumptions

The extractor + plotters make a few baseline assumptions so that averaging / color
scales stay meaningful:

- Prompts all follow the same template (same span ordering, same phrasing) so
  span indices line up across examples.  **NeoQA** uses `Document [i]` or
  `<article>…</article>` headings; **MuSiQue** uses `Document <i>:` headings.
  The span extractor (`span_extractor.py`) handles both formats, but mixing them
  in a single run is not supported.
- For layer-level data we average raw attention mass. Because each target-token
  attention row sums to 1, spans are naturally comparable without extra scaling.
  If you expect heterogenous setups (different prompt lengths, pruning, top-k
  truncation), rerun extraction with `--normalize` so every layer vector sums to 1
  before aggregation.
- Head-level means assume the same valid layer window is used across samples
  (default `1-26` to avoid NaN heads).
- Confidence intervals rely on IID samples from the same distribution; we take
  `std / sqrt(n)` with `ddof=1` and multiply by 1.96.
- Metadata reports the actual `n` per mode; to keep plots informative, ensure
  each condition supplies at least a few examples. Titles automatically show
  `(n=<count>)` so you can spot low-sample runs.

When can plots fail or mislead?

- Missing matched data: all diff/compare plots expect a matched baseline and will
  raise if `layer_span_mean_matched.npy` is absent.
- Span detection failure: if prompts deviate from the expected headings, the span
  extractor can mis-locate documents, leading to empty doc heatmaps or incorrect
  gold indices.
- Extremely low sample counts (`n=1`) yield zero-width error bars and noisier heat
  maps; consider increasing `--sample-size`.
- Heterogeneous doc counts: we record `num_documents` per run and verify it is > 0.
  If the span extractor cannot find documents (e.g., completely different prompt),
  the plot scripts will exit.
- Attention mass near zero across all docs: log scales clip to machine epsilon,
  so fully zero columns appear blank; check the raw `.npy` files if this happens.

## Plot Reference

Each plotting script produces a set of figures that summarize attention behavior.

### Extractor Overview (`extract_attention_data.py`)

1. **Input records** – read one or more result JSONL files (matched, unmatched, NA, etc.).
   The `--analysis-type` flag filters for specific correctness combinations:
   - `matched_over_na`: keep experiments where matched is correct AND NA is wrong.
   - `unmatched_over_na`: keep experiments where unmatched is correct AND NA is wrong.
   - `both_over_na`: keep experiments where matched and unmatched are both correct AND NA is wrong.
2. **Prompt reconstruction** – if a record lacks a raw prompt, we rebuild it using
   the document bank.
   - **NeoQA**: uses `--bank-file` (defaults to `dataset/processed_neoqa_bank/...`).
   - **MuSiQue**: requires `--bank-file dataset/processed_musique_bank/musique_bank_18docs.jsonl`.
   Once the prompt is reconstructed, we apply the chat template (e.g., the Qwen
   system/user scaffold) so the extractor sees the exact string supplied to the
   model.  For Qwen3-8B we respect `--enable-thinking`; disabling thinking not
   only calls the tokenizer with `enable_thinking=False` but also appends a closing
   `</no_think>` tag so the model stays in no-think mode.
3. **Span extraction** – `span_extractor.py` parses the templated prompt to locate:
   - task instruction, attention instruction, question, answer instructions
   - the 18 document blocks (detected from `Document <i>:` headings for MuSiQue,
     or `Document [i]` / `<article>` headings for NeoQA)
   - the token index of the answer digit (for measuring attention at the answer token).
4. **Attention sampling** – for each qualifying example we run the model with
   `output_attentions=True`, collect per-layer/per-head matrices, and aggregate:
   - `layer_span_mean_<mode>.npy`: mean attention per span per layer (heads collapsed)
   - `layer_span_se_<mode>.npy`: standard error across examples
   - `head_span_mean_<mode>.npy`: mean attention per span per head (layers collapsed)
5. **Metadata** – write `attention_metadata.json` / `head_analysis_metadata.json`
   capturing doc counts, sample counts, gold doc indices, attention targets, etc.
   These files drive the plotting scripts so they know how many documents exist,
   how many examples each mode contributed (`n`), and which docs should be annotated.

### Layer Heatmaps (`plot_layer_heatmaps`)

*Full-span heatmaps* (`layer_heatmap_full_<mode>.png`) show attention mass per span
for each decoder layer. Colors are log-scaled raw mass. The y-axis lists
task/attention/question/answers plus each document. Labels include the span's
share of total attention (`doc_5 (12.3%)`). Gold docs are labeled as `*doc_i*`
and attended docs (from `attention_positions`) are colored red. The final column
(`avg`) is the per-span average over all layers.

*Doc-only heatmaps* (`layer_heatmap_docs_only_<mode>.png`) focus on the 18
documents. We normalize each layer so the doc columns sum to 1, making it easy to
see relative document attention; colors are log-scaled normalized mass. Labels
still show percentage share and highlight gold/attended docs. A companion
raw-mass difference plot (`..._diff..._raw.png`) shows the absolute attention
difference between modes.

*Diff heatmaps* (`layer_heatmap_full_diff_matched_vs_na.png`, etc.) subtract the
comparison mode from matched/unmatched to reveal how attention shifts. These use
linear `coolwarm` scales, so positive values = more attention in the first mode.
Use `--baseline-mode <mode>` to select the reference profile and `--diff-modes a,b`
to explicitly list which modes should be compared; otherwise every other mode will
generate a diff. This avoids producing redundant plots (e.g., matched_vs_unmatched
when you only care about matched_vs_na).

### Head Heatmaps (`plot_head_heatmaps`)

Analogous to the layer plots but spanning attention heads instead of layers.
Full-span head heatmaps collapse across layers; doc-only head heatmaps can be
viewed in normalized or raw-diff form. Gold/attended annotations match the layer
plots.
The same `--baseline-mode` / `--diff-modes` arguments control which difference plots
are emitted (e.g., baseline `unmatched` with `--diff-modes na` only emits
unmatched_vs_na).

### Gold Focus Curves (`plot_gold_focus_curve`)

For each mode, we plot the average attention over:

- the two gold docs (`gold (avg)`),
- all distractor docs (`distractors (avg)`),
- the docs explicitly mentioned in the attention instruction (`attended (mode)`, if any).

Each curve includes a 95% confidence band (1.96 × standard error). Titles include
the sample count `(n=...)`. These curves make it easy to compare how much mass
collectively lands on gold evidence vs. distractors vs. the instructed docs across
layers.
Because the script averages the raw layer-wise attention mass for each group,
all curves share the same y-axis scale (`attention mass`) and can be compared
directly—higher values truly mean more decoder attention going to that group in
that layer. Confidence intervals reflect the same units, so overlapping bands give
a quick sense of whether gold vs. distractor allocations meaningfully diverge.

### Span Bar Comparison (`plot_span_bar_comparison`)

Generates `span_bar_comparison.png`, a grouped bar chart showing the top-K spans
(default 5) ranked by matched attention share. Each bar is the percentage of total
attention that span receives per mode. Use this to quickly see which spans pick up
or lose mass when switching conditions (matched vs. NA, unmatched vs. NA, etc.).

### CLI Shortcuts

Scripts under `scripts/analyze/` wrap extraction + plotting for common scenarios
(`attn_matched_over_na.sh`, `attn_unmatched_over_na.sh`, `attn_both_over_na.sh`).
Each script accepts an optional model argument (defaults to `Qwen/Qwen2.5-7B-Instruct`)
and runs:

1. `extract_attention_data.py` with the appropriate JSONL files / analysis type
2. Layer + head heatmaps (instructed docs highlighted in red)
3. Span bar comparison for the relevant modes
4. Gold focus curves

Use these wrappers when you need to regenerate the full suite for a given comparison
bucket (e.g., beginning / midsection / tail). The scripts wire up the new
`--baseline-mode` / `--diff-modes` flags so each analysis produces only the
differences that make sense (e.g., unmatched_vs_na without fabricating matched
artifacts). They run entirely inside the `event` conda environment; switch to a
GPU node with enough memory before launching.

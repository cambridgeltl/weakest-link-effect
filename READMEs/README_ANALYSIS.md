# Analysis: Pipeline, Outputs, and Paper Reproduction

The analysis pipeline is a single unified CLI driven by
[`config/evaluate.yaml`](../config/evaluate.yaml). All per-dataset scripts
have been retired; instead one plotter / one stats module handles every
dataset that appears in the config.

## Result Structure

### On disk

```
results/
├── neoqa/<timeline>/{spread,cross,gold_only,no_doc_ablation}/<model>/...
├── musique/{spread,cross,gold_only,no_doc_ablation,multihop_{3,4}hop}/<model>/...
└── 2wiki/{composition,inference,comparison,bridge_comparison}/{spread,cross}/<model>/...
```

Spread files: `gold_at_{b|m|t}_dist{1..5}_{mode}.jsonl`
Cross files:  `gold_pair_{bm|bt|mt}_idx{0..5}_{mode}[_seed<N>].jsonl`

Each JSONL line holds the prediction plus the fields needed for bucketing
(`gold_positions`, `distance`, `bucket_label`, etc. — see
[`README_METHOD.md`](README_METHOD.md) for the full schema).

### `results_analysis/`

The analysis pipeline writes here:

```
results_analysis/
├── plots_new/<dataset>/           # Generated figures (spread_distance.png,
│                                  #   cross_local_idx.png, etc.)
├── stats/
│   ├── stats_bootstrap_ci.csv     # Pooled accuracy + 95% CI per cell
│   └── stats_mcnemar.csv          # McNemar p-values Matched vs NA per cell
└── attn/<model>/...               # Attention-heatmap intermediate tensors
```

## Analysis CLI

```bash
# Spread bar charts + distance scatter (per dataset)
python -m src.analyze --dataset musique --analysis spread
python -m src.analyze --dataset neoqa   --analysis spread

# Cross bar charts + local-idx scatter
python -m src.analyze --dataset musique --analysis cross

# Multi-hop reports (3-hop / 4-hop)
python -m src.analyze --dataset musique --analysis multihop

# Bootstrap CIs + McNemar's test (all datasets)
python -m src.analyze --dataset all --analysis stats
```

Optional flags: `--model <name>` (restrict to one model), `--force`
(overwrite existing outputs), `--metric em|contains` (for open-ended datasets,
`stats` only).

## Statistical Methods

- **Bootstrap 95% CI.** `B = 10,000` resamples of size $N$ with replacement,
  seed 42. CI = 2.5th / 97.5th percentile of replicate accuracies. Used for
  the error bars in `fig:spread_test_main` and `fig:cross_test_main`.
- **McNemar's test.** Paired binary outcomes on the same $N$ questions for
  Matched vs. NA, continuity-corrected, $\chi^2$ with 1 d.o.f. Reported at
  $p < 0.05$ and $p < 0.01$. The regenerated tables land at
  `docs/paper_tables/tab_mcnemar_{spread,cross}.tex` — see
  *Regenerate every appendix table* below.

## Attention-Heatmap Analysis

Located under `src/att_heatmap/` and driven by `scripts/analyze/`:

```bash
./scripts/analyze/attn_matched_over_na.sh      # Matched vs NA (main figure)
./scripts/analyze/attn_unmatched_over_na.sh    # Unmatched vs NA
./scripts/analyze/attn_both_over_na.sh         # Both differences side-by-side
./scripts/analyze/run_attn_by_dist.sh          # Distance-stratified heatmaps
./scripts/analyze/run_per_head.sh              # Per-head attention
```

Each script invokes `src/att_heatmap/run_attention_stratum.py` to extract
attention tensors on priority-sampled correct-under-matched examples, then
plots layer/head heatmaps showing the attention-mass shift toward gold
documents. Details: [`src/att_heatmap/README.md`](../src/att_heatmap/README.md).

## Reproducing Paper Tables and Numbers

### Regenerate every appendix table

```bash
PYTHONPATH=. python scripts/test/generate_paper_tables.py
```

Writes 14 `.tex` snippets to `docs/paper_tables/` (and to `latex/tables/` if
the paper source is locally present). The generator also runs a
cross-table consistency check (e.g., the "Avg" column in the
`tab_2wiki_spread_distance` table must equal the "NA" column of
`tab_2wiki_spread_mfai` at every row; the generator asserts this at build
time).

### Verify every numeric claim in the paper

```bash
PYTHONPATH=. python scripts/test/verify_paper_numbers.py
```

Walks the paper prose, gold-only table, and no-document table; re-computes
every claim against the raw JSONL; emits a PASS/FAIL report to
`docs/paper_numbers_verification.{md,csv}`.

### Order-sensitivity audit

```bash
PYTHONPATH=. python scripts/test/analyze_order_phase2.py
```

Re-runs the reversed-distractor-order experiments (Llama-3.1-8B and
Qwen2.5-7B on both MuSiQue and NeoQA) and compares against the main runs
cell-by-cell. Writes `docs/order_sensitivity_phase2_results.md` on first run.

## Interpreting Results

### Spread: step-function, not linear decay

Within a bucket, accuracy is roughly flat across distances 1–5. Between
buckets, accuracy drops — often by 8–15 pp. The Avg columns of
`tab_2wiki_spread_distance.tex` and equivalents quantify this per model.

### Cross: Weakest Link Effect

For each bucket pair, the Cross-NA accuracy sits *below* the average of the
two constituent Spread-NA accuracies and close to the *minimum*. See
`tab_2wiki_cross_weakest_link.tex` — the "Spread Min" column is the natural
reference, not "Spread Avg".

### Matched MFAI rescue

Matched-vs-NA deltas are positive almost everywhere on MuSiQue / 2Wiki
(36/36 at $p < 0.01$ in the main McNemar table) and still significant on a
majority of NeoQA cells despite smaller effect sizes (higher baselines →
less headroom). The rescue persists at 32B scale on MuSiQue.

### Unmatched MFAI — task topology matters

- On MuSiQue (vertical chains), unmatched MFAI degrades performance: the
  rescue direction is asymmetric.
- On NeoQA (horizontal), unmatched MFAI often has small or even positive
  effect. The regenerated `docs/paper_tables/tab_neoqa_random_timeline.tex`
  shows how replacing same-timeline distractors with random-timeline ones
  restores the standard primacy bias on NeoQA.

### System-2 reasoning

Qwen3-8B-Think matches or exceeds its gold-only baseline even under full
18-document context; its output token count is ≈ 6× the non-thinking
counterpart on NeoQA. The regenerated `docs/paper_tables/tab_think_token_cost.tex`
contains the per-protocol token counts.

## Related Documentation

- [`README_INTRO.md`](README_INTRO.md) — Motivation.
- [`README_METHOD.md`](README_METHOD.md) — Protocol details and module layout.
- [`README_EXPERIMENT.md`](README_EXPERIMENT.md) — How to run the experiments.

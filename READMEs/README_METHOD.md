# Method: Protocols, Data Formats, and Modules

This document covers the experimental protocols, input/output formats, and the
codebase modules that implement them. It matches the camera-ready version of
the paper one-to-one.

## Design Rationale

### Controlled factorial over evidence position

All experiments fix the total context length (**18 documents**), the set of
distractors per question, and the distractor ordering. The only variables are
(i) where the gold documents sit (bucket and local offset), and (ii) the
MFAI treatment (`na` / `matched` / `unmatched`). This isolates position bias
cleanly and removes confounds from document content or order.

### Why include distractors at all?

Position bias is only meaningful relative to other documents. Testing with
distractors also induces realistic recognition failures that a gold-only
baseline would mask. We run a gold-only ablation separately as an *upper-bound
reference* for what synthesis alone achieves.

### MFAI as a probe, not a deployable tool

MFAI relies on oracle knowledge of gold positions — it is a scientific probe,
not a deployed technique. Its purpose is to *simulate successful recognition*
so we can isolate what remains (synthesis). Because matched MFAI also
implicitly reduces the effective search space from 18 candidates to 2
highlighted ones, the gain from matched MFAI is best read as an **upper-bound
estimate of the recognition bottleneck** rather than a precise isolation.

## Protocols

### Spread Test

Both gold documents live in the same bucket (Beginning / Middle / Tail), at
varying inter-gold distances $d \in \{1,2,3,4,5\}$.

- **Goal:** test whether performance depends on the *distance* between gold
  facts *within* a fixed bucket.
- **Finding:** within-bucket variance is small (≈ ±3%); between-bucket gaps
  are large — the step-function result.

### Cross Test

One gold document goes in each of two different buckets (bucket pairs:
Beginning+Middle `bm`, Beginning+Tail `bt`, Middle+Tail `mt`). The two gold
documents share the same *local index* inside their respective buckets, so
inter-gold distance is fixed.

- **Goal:** test what happens when evidence spans a low-visibility and a
  high-visibility region.
- **Finding:** accuracy collapses toward the *weaker* single-bucket reference,
  not the average — the Weakest Link Effect.

### Buckets and Local Indices

With 18 documents, buckets are 6 positions wide:

| Bucket | Positions (0-indexed) | Short label |
|---|---|---|
| Beginning | 0–5 | `b` |
| Middle | 6–11 | `m` |
| Tail | 12–17 | `t` |

Cross bucket pairs use labels `bm`, `bt`, `mt`. Local index $i$ inside a pair
means position $i$ of each bucket (e.g., pair `bm`, idx 3 → positions 3 and
9).

## MFAI Treatments

Three treatments per cell:

| Mode | Description | Fixed phrasing (document indices are 1-based) |
|---|---|---|
| `na` | No MFAI (baseline) | — |
| `matched_att_inst` | MFAI points to the actual gold positions | *"Please pay close attention to the content of document X and document Y when answering the question. The information in these documents is most relevant for this query."* |
| `unmatched_att_inst` | MFAI points to non-gold positions (control) | Same phrasing, different indices |

### Unmatched variants

Unmatched MFAI is averaged across adversarial variants to avoid cherry-picking:

- **Spread unmatched** — two **mirror** variants (MFAI points to the mirrored
  offsets in each of the two other buckets).
- **Cross unmatched** — three variants: two *gold1/gold2-mirror* (one correct
  hop + one mirrored into the third bucket) and one *random* (both indices
  drawn from the third bucket at random).

## Input Format (preprocessed bank)

Each preprocessed bank is a JSONL where every line is one question with a
canonical, deterministic document order (gold + distractors balanced for
length, entity IDs scrubbed on NeoQA to match baseline preprocessing):

```json
{
  "question": "...",
  "answers": ["..."],
  "options": ["A) ...", "B) ...", ...],     // multiple-choice only (NeoQA)
  "gold_answer_idx": 0,
  "ctxs": [
    {"title": "...", "text": "...", "id": "...", "isgold": true,  ...},
    ...
  ],
  "metadata": {"question_id": "...", "num_documents": 18, ...}
}
```

At inference time, `src/infer/` places golds into the chosen bucket/pair and
applies the MFAI phrasing.

## Output Format (inference results)

Each result JSONL contains one prediction per line:

```json
{
  "idx": 17,
  "question": "...",
  "options": [...],
  "gold_answer_idx": 0,
  "model": "Qwen2.5-7B-Instruct",
  "mode": "matched",
  "gold_positions": [2, 5],           // 0-indexed
  "gold_positions_1b": [3, 6],        // 1-indexed, used in MFAI phrasing
  "attention_positions": [2, 5],
  "attention_positions_1b": [3, 6],
  "attention_to": ["matched"],
  "distance": 3,                      // spread only
  "bucket_label": "b",                // spread only
  "bucket_name": "beginning",         // spread only
  "num_documents": 18,
  "model_response": "Answer: [A]",
  "reasoning_content": "...",         // thinking models only
  "response_length": 12,
  "reasoning_length": 0,
  "extracted_answer": "A",
  "predicted_answer_idx": 0,
  "parse_success": true,
  "correct": true
}
```

### Answer Extraction and Scoring

- **NeoQA (multiple-choice)** — extract "Answer: [X]" (or fallback patterns)
  and compare option index to `gold_answer_idx`. Metric: accuracy.
- **MuSiQue and 2WikiMultiHopQA (open-ended)** — normalise the extracted
  answer (lowercase, strip punctuation/articles, whitespace squash) and
  compute `compute_exact` against the gold answer. Metric: exact match (EM).
- The normalisation + EM implementation is self-contained in
  `src/evaluate/metrics.py` and mirrors the MoreDocsSameLen baseline
  behaviour byte-for-byte.

## Core Modules

### `src/data_pre/` — Data preprocessing

- `bank_utils.py` — balanced document pairing, distractor selection, context
  templating.
- `neoqa_utils.py` — NeoQA loaders, entity-ID removal (matches baseline
  preprocessing), document creation.
- `preprocess_neoqa_bank.py`, `preprocess_neoqa_random_bank.py`,
  `preprocess_musique_bank.py`, `preprocess_musique_bank_3_4hop.py`,
  `preprocess_2wiki_bank.py`, `preprocess_2wiki_bank_4hop.py` — per-dataset
  bank generators (all use `--seed 42` by default).

### `src/infer/` — Inference

- `entity/` — unified entity-QA runners (MuSiQue and 2Wiki: spread, cross,
  placement/multihop, ablation).
- `event/` — unified event-QA runner (NeoQA: multiple-choice).
- `neoqa/` — NeoQA-specific runtime (prompts, inference manager, thinking
  mode handling).
- `musique/` — MuSiQue-specific debug helpers.
- All inference is served via vLLM (see
  [`README_EXPERIMENT.md`](README_EXPERIMENT.md) for server startup).

### `src/evaluate/` — Unified evaluation

- `evaluate.py` + `metrics.py` + `dataset_evaluators.py` — YAML-driven
  evaluation pipeline. Reads `config/evaluate.yaml`, writes `.metrics.json`
  next to each result JSONL.
- CLI: `python -m src.evaluate.evaluate --dataset <name> --experiment <type>
  --model <name>`. Or `python scripts/evaluate/run_evaluate.py` for the full
  sweep.

### `src/analyze/` — Analysis, plotting, statistics

- `core.py` — shared scanners, bucket categorisation, plot primitives.
- `plot_spread.py`, `plot_cross.py`, `plot_multihop.py` — unified plotters
  (replace the old per-dataset scripts).
- `compute_stats.py` — bootstrap 95% CI (10,000 resamples, seed 42) and
  McNemar's test with continuity correction.
- `datasets.py` — evaluator dispatch (`multiple_choice` vs. `open_ended`).
- CLI: `python -m src.analyze --dataset <name> --analysis <spread|cross|stats|multihop>`.

### `src/att_heatmap/` — Attention heatmaps

- Extracts per-layer/per-head attention tensors and plots the difference
  between matched and `na` conditions. Used to produce the attention-mass
  redistribution figures in the paper.

### `src/utils/` — Shared prompting and extraction

- `neoqa_answer_extraction.py`, `neoqa_prompting.py`,
  `prompting_new.py`, `prompts/` — prompt templates, answer parsing,
  attention phrasing.

## Reproducibility Hooks

- `scripts/test/verify_paper_numbers.py` — every numeric claim in the paper is
  a unit-tested assertion against the raw results. Writes
  `docs/paper_numbers_verification.{md,csv}`.
- `scripts/test/generate_paper_tables.py` — re-generates every `.tex` snippet
  under `docs/paper_tables/` from the pooled stats CSV, with a cross-table
  consistency checker.
- `scripts/test/analyze_order_phase2.py` — audits the reversed-distractor
  order-sensitivity experiment (96 cells, ±2 pp threshold).

## Related Documentation

- [`README_INTRO.md`](README_INTRO.md) — Research motivation and questions.
- [`README_EXPERIMENT.md`](README_EXPERIMENT.md) — Full experiment setup.
- [`README_ANALYSIS.md`](README_ANALYSIS.md) — Analysis pipeline and outputs.

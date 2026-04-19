# Experiment Setup and Execution

## Datasets

| Dataset | Type | Metric | #Questions (main) | Notes |
|---|---|---|---|---|
| **MuSiQue** | Open-ended, entity-centric | Exact Match | 1,246 (2-hop) | Vertical reasoning chain |
| **NeoQA** | Multiple-choice, event-centric | Accuracy | 402 (filtered to answerable-sufficient) | Horizontal reasoning; fictional timelines |
| **2WikiMultiHopQA** | Open-ended, entity-centric | Exact Match | Compositional 2,685 · Inference 736 · Comparison 30 | Supplementary validation |

All main experiments use **18 documents per question** (2 gold + 16
distractors), distractors drawn deterministically per question, gold-pair
length-balanced to within a tolerance.

Supplementary:
- **MuSiQue 3-hop (757 examples) / 4-hop (405 examples)** — confirm the
  Weakest Link Effect generalises to longer reasoning chains.
- **NeoQA random-timeline bank** — replace same-timeline distractors with
  documents from random timelines; surfaces primacy bias hidden by NeoQA's
  natural homogeneity.
- **Qwen2.5-32B-Instruct-GPTQ-Int8** — first 600 MuSiQue examples; replicates
  the main findings at larger scale.

## Data Preprocessing

All bank generators live in `src/data_pre/` and use `--seed 42` for
reproducibility:

```bash
python src/data_pre/preprocess_neoqa_bank.py         --output_dir dataset/processed_neoqa_bank        --num_docs 18 --seed 42
python src/data_pre/preprocess_neoqa_random_bank.py  --output_dir dataset/processed_neoqa_bank_random --num_docs 18 --seed 42
python src/data_pre/preprocess_musique_bank.py       --output_dir dataset/processed_musique_bank                    --seed 42
python src/data_pre/preprocess_musique_bank_3_4hop.py --output_dir dataset/processed_musique_bank                   --seed 42
python src/data_pre/preprocess_2wiki_bank.py         --input_path baseline/long-context-multihop/data/base/2wiki_2ndhalfvalid_adtldocs.json --output_dir dataset/processed_2wiki_bank --seed 42
python src/data_pre/preprocess_2wiki_bank_4hop.py    --input_path baseline/long-context-multihop/data/base/2wiki_2ndhalfvalid_adtldocs.json --output_dir dataset/processed_2wiki_bank --seed 42
```

Each output directory holds one JSONL per gold-document bucket
(`gold_at_b.jsonl`, `gold_at_m.jsonl`, `gold_at_t.jsonl`) containing the
canonical document order, gold/distractor flags, and question metadata.

## Models

### Main set (5 instruction-tuned models)

| Model | Short name | HF repo |
|---|---|---|
| Llama-3.1-8B-Instruct | Llama-3.1-8B | `meta-llama/Llama-3.1-8B-Instruct` |
| Ministral-8B-Instruct-2410 | Ministral-8B | `mistralai/Ministral-8B-Instruct-2410` |
| Qwen2.5-7B-Instruct | Qwen2.5-7B | `Qwen/Qwen2.5-7B-Instruct` |
| Qwen2.5-14B-Instruct | Qwen2.5-14B | `Qwen/Qwen2.5-14B-Instruct` |
| Qwen3-8B | Qwen3-8B | `Qwen/Qwen3-8B` |

### Thinking / non-thinking

Qwen3-8B is evaluated in **both** modes:
- Non-thinking: `</no_think>` trigger.
- Thinking: `<think>` trigger — run as a separate "model" named
  `Qwen3-8B-Think`.

### Scale reference

- `Qwen2.5-32B-Instruct-GPTQ-Int8` (`Qwen/Qwen2.5-32B-Instruct-GPTQ-Int8`).

Canonical model list lives in [`config/evaluate.yaml`](../config/evaluate.yaml).

### Inference settings

- Temperature **0.0** (greedy) with seed 42.
- vLLM ≥ 0.8.5, `--max-model-len` at least 16384 for 18-document contexts
  (32768 preferred for thinking mode).
- Thinking mode requires longer `--max-tokens` (≥ 8192; in practice we observe
  mean ≈ 1,500 output tokens on NeoQA, ≈ 6× the non-thinking baseline).

## Factorial Design

### Spread test

- 3 buckets × 5 distances × 4 MFAI conditions (`na`, `matched`, and 2
  unmatched-mirror variants pointing to each of the other two buckets)
  = **60 conditions per model** per dataset. Unmatched is averaged across
  the 2 mirror variants for headline numbers and split out in appendix figures.

### Cross test

- 3 bucket pairs (`bm`, `bt`, `mt`) × 6 local indices (0–5) × 5 MFAI
  conditions (`na`, `matched`, `unmatched_gold1_mirror`,
  `unmatched_gold2_mirror`, `unmatched_random`) = **90 conditions per model**
  per dataset. Unmatched is the average of the three variants; each is
  reported separately in the appendix.

### 2WikiMultiHopQA caveat

To keep compute tractable, 2Wiki Spread is swept at **three inter-gold
distances only (d ∈ {1, 3, 5})** instead of the full d ∈ {1..5} used on
MuSiQue and NeoQA. Cross uses the same 6 local indices as the main grid.
Factorial per subset per model: 3 buckets × 3 distances × 4 conditions
= **36 conditions** on Spread; 90 conditions on Cross, matching the main
protocol. Subsets: compositional, inference, comparison (and a separate
`bridge_comparison` 4-hop bank).

### MuSiQue 3-hop and 4-hop: placement protocol

MuSiQue 3-/4-hop does **not** use the two-hop `dist`-spread naming. Instead
it enumerates explicit *placement patterns* — each run fixes the bucket and
local offset of every gold document. File names are
`{3,4}hop_golds_{positions}_{mode}.jsonl`, where `{positions}` is a
concatenation of `{b|m|t}{local_idx}` tokens (e.g., `b0b1b2` means three
golds in Beginning at positions 0, 1, 2; `b0b1m2` means two golds in
Beginning and one in Middle).

| Subset | Single-bucket placements | Cross-bucket placements | MFAI modes | Conditions / model |
|---|---|---|---|---|
| **3-hop** | 6 per bucket × 3 buckets = 18 | 3 | 3 (`na`, `matched`, `unmatched`) | **63** |
| **4-hop** | 5 per bucket × 3 buckets = 15 | 3 | 3 | **54** |

The paper's 3-/4-hop tables aggregate these into:
- `tab_multihop_single_bucket` — average over single-bucket placements
  per bucket, per model (the "All-B / All-M / All-T" columns).
- `tab_multihop_cross_weakest_link` — cross-bucket placements vs. their
  single-bucket references, showing the weakest-link pattern persists at
  higher hop counts.

### Ablations (NeoQA and MuSiQue)

- `gold_only` — 2 gold documents, no distractors.
- `no_doc_ablation` — question only, no documents. Confirms the task is not
  solvable from parametric memory.

## Running Experiments

### 1. Environment

```bash
conda create -n event python=3.10
conda activate event
pip install -r requirements.txt
```

### 2. Start a vLLM server

```bash
# 7B / 8B single-GPU
./scripts/infer/start_vllm_server.sh --model Qwen/Qwen2.5-7B-Instruct

# 14B — tensor parallel across 2 GPUs
./scripts/infer/start_vllm_server.sh \
    --model Qwen/Qwen2.5-14B-Instruct \
    --tensor-parallel-size 2

# Thinking model — extended context for longer outputs
./scripts/infer/start_vllm_server.sh \
    --model Qwen/Qwen3-8B \
    --max-model-len 32768 \
    --max-num-batched-tokens 32768
```

Default endpoint: `http://localhost:8000/v1`.

### 3. Launch experiments

Each dataset has a top-level runner script that drives both Spread and Cross:

```bash
# NeoQA
./scripts/infer/run_qwen3_neoqa.sh      --model Qwen2.5-7B-Instruct

# MuSiQue
./scripts/infer/run_qwen3_musique.sh    --model Qwen2.5-7B-Instruct

# 2WikiMultiHopQA (per-subset)
./scripts/infer/run_2wiki_compositional.sh --model Qwen2.5-7B-Instruct
```

Ablations:

```bash
./scripts/infer/run_gold_ablation.sh          # NeoQA gold-only
./scripts/infer/run_no_doc_ablation.sh        # NeoQA no-document
./scripts/infer/musique_gold-ablation.sh      # MuSiQue gold-only
./scripts/infer/musique_no_doc-ablation.sh    # MuSiQue no-document
```

Multi-hop (MuSiQue 3-/4-hop):

```bash
./scripts/run_multihop_inference.sh --model Qwen2.5-7B-Instruct
```

Fine-grained control is available via the Python entry points under
`src/infer/entity/` and `src/infer/event/`.

### 4. Stop the server

```bash
./scripts/infer/stop_vllm_server.sh
```

## Evaluation

```bash
# single cell
python -m src.evaluate.evaluate --dataset musique --experiment spread --model Qwen2.5-7B-Instruct

# full sweep (everything in config/evaluate.yaml)
python scripts/evaluate/run_evaluate.py

# force rewrite of existing .metrics.json
python scripts/evaluate/run_evaluate.py --force
```

Each result JSONL gets a sibling `.metrics.json` containing accuracy / EM /
parse-success / sample count.

## Result Layout

```
results/
├── neoqa/same_timeline/{spread,cross,gold_only,no_doc_ablation}/<model>/...
├── neoqa/random_timeline/{spread,cross}/<model>/...
├── musique/{spread,cross,gold_only,no_doc_ablation}/<model>/...
├── musique/{multihop_3hop,multihop_4hop}/{spread,cross}/<model>/...
├── 2wiki/{compositional,inference,comparison}/{spread,cross}/<model>/...
└── 2wiki/bridge_comparison/{spread,cross}/<model>/...
```

File naming:

- Spread: `gold_at_{b|m|t}_dist{1..5}_{na|matched|unmatched<variant>}.jsonl`
- Cross:  `gold_pair_{bm|bt|mt}_idx{0..5}_{na|matched|unmatched_<variant>[_seed<N>]}.jsonl`

## Hardware Notes

- Main grid: 2× RTX 3090 (24 GB) per model, or one A100/A6000.
- Full Spread + Cross for one 7B/8B model ≈ 0.5 h on 2× 3090 (faster on A100).
- Qwen3-8B-Think takes ≈ 3 h per run due to longer outputs.
- Total compute used in the paper: ~150 discrete inference runs per model.

## Troubleshooting

1. **18-document context exceeds model limit** — bump `--max-model-len` (we
   use 16384 for most, 32768 for thinking mode).
2. **Parse-failure rate > 1%** — inspect `extracted_answer` in the JSONL;
   usually a prompt variant mismatch.
3. **vLLM OOM on larger models** — increase `--tensor-parallel-size` or
   lower `--gpu-memory-utilization`.

## Related Documentation

- [`README_INTRO.md`](README_INTRO.md) — Research motivation.
- [`README_METHOD.md`](README_METHOD.md) — Protocols and module layout.
- [`README_ANALYSIS.md`](README_ANALYSIS.md) — Analysis pipeline and outputs.

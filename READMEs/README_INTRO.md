# Introduction: Failure Modes in Multi-Hop QA

## Motivation

Large Language Models (LLMs) scale their context windows from thousands to
millions of tokens, yet their *effective* use of that context remains
constrained by position bias — information at certain positions is
systematically overlooked (lost-in-the-middle, primacy, recency). When a model
fails at multi-hop QA, is it because it could not **locate** the evidence
(recognition failure), or because it could not **integrate** it (synthesis
failure)?

This repository accompanies the paper *"Failure Modes in Multi-Hop QA: The
Weakest Link Effect and the Recognition Bottleneck"*. We introduce
**Multi-Focus Attention Instruction (MFAI)** as a training-free semantic probe
that explicitly indexes evidence positions in natural language, letting us
isolate recognition from synthesis and quantify how much of the "multi-hop
gap" is attentional rather than reasoning-bound.

## Our Approach: MFAI as a Diagnostic Probe

We partition the 18-document context into three positional buckets
(Beginning / Middle / Tail) and vary how gold documents are distributed
(*Spread* — both in one bucket; *Cross* — split across two buckets).
Each condition is run under three attention treatments:

- `na` — no MFAI (baseline).
- `matched_att_inst` — MFAI correctly indexes the gold documents (simulates
  perfect recognition).
- `unmatched_att_inst` — MFAI points to non-gold positions (control).

By comparing `matched` to `na` we isolate the recognition component; by
comparing `unmatched` to `na` we probe robustness to misleading cues.

## Research Questions

1. **RQ1 — Evidence topology.** Does multi-hop performance depend on the
   *linear distance* between supporting facts, or on their *absolute position*
   within the context?
2. **RQ2 — Recognition vs. synthesis.** Can matched MFAI isolate recognition
   failures from reasoning limitations, and does steering attention restore
   performance?
3. **RQ3 — Robustness and System-2 reasoning.** How do models handle misleading
   MFAI, and does extended test-time compute ("thinking" mode) confer
   robustness?

## Headline Findings

1. **Step-function, not linear decay.** Within a fixed bucket, varying distance
   between gold documents produces negligible variation (typically ±3%).
   Shifting the entire evidence set between buckets causes large drops
   (on MuSiQue, up to 14.7% for Ministral-8B). The between-bucket gap is ≈ 4×
   the within-bucket variation.
2. **Weakest Link Effect.** When evidence is split across buckets, accuracy
   collapses toward the minimum single-bucket accuracy rather than averaging.
   The recognition probability of the least-visible hop bounds the whole chain.
3. **Recognition is the bottleneck.** Matched MFAI rescues low-visibility
   positions by up to 11.5%, often closing most of the gap to the gold-only
   upper bound. Internal attention heatmaps confirm the mass shifts toward
   gold documents, concentrated in deep layers.
4. **Task topology modulates robustness to misleading MFAI.** Vertical
   reasoning chains (MuSiQue, entity-centric) collapse under unmatched MFAI;
   horizontal tasks (NeoQA, event-centric) are resilient because evidence can
   be retrieved in parallel.
5. **System-2 reasoning overrides both biases**, but at roughly 6× the output
   token cost of the non-thinking counterpart.

These findings replicate across MuSiQue, NeoQA, 2WikiMultiHopQA, MuSiQue 3-
and 4-hop, and at larger scale (Qwen2.5-32B-Instruct-GPTQ-Int8).

## How to Use This Code

- High-level reading order: [README_INTRO.md](README_INTRO.md) →
  [README_METHOD.md](README_METHOD.md) →
  [README_EXPERIMENT.md](README_EXPERIMENT.md) →
  [README_ANALYSIS.md](README_ANALYSIS.md).
- Quick start and release layout: top-level [`README.md`](../README.md).

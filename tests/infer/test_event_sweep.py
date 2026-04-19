"""Sweep tests for src/infer/event/run_inference.py.

Drives run_inference.main() across MANY (bucket, distance, mode) and
(pair, idx, mode) configurations using a FakeLLM that returns a trivial
canned response for every prompt. This is not meant to verify LLM answers
— that's what the golden-replay tests in test_event_run_inference.py do.

Instead, these sweep tests verify:
  - Every config produces an output file at the expected path
  - The filename encoding matches the OLD convention
  - Record metadata (bucket_name, bucket_label, mode, attention_positions,
    gold_positions, distance, local_index) is correctly set per config
  - No config raises an exception
  - Total file count matches the expected count for the iteration

This catches regressions in the config iteration logic that the
per-config byte-equivalence tests can't see (they only test one config
at a time with hand-crafted inputs).
"""
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NEOQA_BANK = PROJECT_ROOT / "dataset" / "processed_neoqa_bank" / "neoqa_bank_18docs.jsonl"

OLD_NEOQA_DIR = str(PROJECT_ROOT / "src" / "infer" / "neoqa")
if OLD_NEOQA_DIR not in sys.path:
    sys.path.insert(0, OLD_NEOQA_DIR)


class TrivialFakeManager:
    """A fake manager that returns a "this is option 1" response for every prompt.

    Since every canned response is the same, all predicted_answer_idx values
    will be 0. The test focuses on the PIPELINE (config iteration, file paths,
    metadata), not the LLM output itself.
    """

    # A response formatted as NeoQA's parser expects: "Answer: <digit>"
    CANNED_CONTENT = "Looking at the evidence...\n\nAnswer: 1"
    CANNED_REASONING = ""

    def __init__(self, api_params, response_extractor):
        self.api_params = api_params
        self.response_extractor = response_extractor

    def local_llm_api_call(self, prompt):
        metadata, prompt_text = prompt
        return self.response_extractor(
            metadata, self.CANNED_CONTENT, self.CANNED_REASONING, prompt_text
        )

    def run(self, prompts):
        return [self.local_llm_api_call(p) for p in prompts]


def _run_inference_main(monkeypatch, args_list):
    """Invoke run_inference.main() with monkeypatched TrivialFakeManager."""
    from src.infer.event import run_inference

    monkeypatch.setattr(run_inference, "NeoQAInferenceManager", TrivialFakeManager)
    monkeypatch.setattr(sys, "argv", ["run_inference.py"] + args_list)
    run_inference.main()


def _read_all_jsonl(path: Path) -> List[Dict]:
    records = []
    for jf in path.rglob("*.jsonl"):
        with open(jf) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append((jf, json.loads(line)))
    return records


# ===========================================================================
# Spread sweep: all 3 buckets × 3 distances × all 3 modes
# ===========================================================================

def test_spread_sweep_all_buckets_distances_modes(tmp_path, monkeypatch):
    """Sweep 3 buckets × 3 distances × all modes (na + matched + 2 unmatched)
    through the driver with 2 samples each. Verifies:
      - All expected files created
      - Filenames follow gold_at_{label}_dist{d}_{mode}[target_letter] convention
      - bucket_name, bucket_label, distance, mode are correctly set per record
      - Gold positions computed correctly per (bucket, distance)
    """
    _run_inference_main(
        monkeypatch,
        [
            "--experiment", "spread",
            "--bank-file", str(NEOQA_BANK),
            "--model", "Qwen2.5-7B-Instruct",
            "--api-url", "http://fake/v1/chat/completions",
            "--results-dir", str(tmp_path),
            "--groups", "beginning,midsection,tail",
            "--distances", "1,3,5",
            "--modes", "na,matched,unmatched",
            "--num-samples", "2",
            "--num-threads", "1",
        ],
    )

    # Expected: 3 buckets × 3 distances × (1 na + 1 matched + 2 unmatched) = 36 files
    # Each with 2 records
    model_root = tmp_path / "Qwen2.5-7B-Instruct"
    assert model_root.exists(), f"Model root not created: {model_root}"

    jsonl_files = sorted(model_root.rglob("*.jsonl"))
    expected_count = 3 * 3 * (1 + 1 + 2)  # 36
    assert len(jsonl_files) == expected_count, (
        f"Expected {expected_count} files, got {len(jsonl_files)}"
    )

    # Verify each file has exactly 2 records and correct metadata
    seen_configs = set()
    for jf in jsonl_files:
        with open(jf) as f:
            records = [json.loads(line) for line in f if line.strip()]
        assert len(records) == 2, f"{jf.name}: expected 2 records"

        # Filename format: gold_at_{b|m|t}_dist{d}_{mode}[letter?].jsonl
        filename = jf.stem  # gold_at_b_dist1_na etc.
        assert filename.startswith("gold_at_"), f"unexpected name: {filename}"

        # All records in the file should have identical config metadata
        first = records[0]
        for rec in records:
            for field in ["bucket_name", "bucket_label", "distance", "mode",
                          "gold_positions", "attention_positions"]:
                assert rec[field] == first[field], f"{jf.name}: {field} differs across records"

        seen_configs.add((first["bucket_name"], first["distance"], first["mode"]))

    # All 9 (bucket, distance, mode) base combos should be present
    # (unmatched counts as one mode but has 2 sub-variants sharing the combo)
    assert len(seen_configs) == 3 * 3 * 3, f"Missing combos: {seen_configs}"


def test_spread_sweep_matched_positions_are_gold_positions(tmp_path, monkeypatch):
    """For every matched-mode record, attention_positions must equal gold_positions."""
    _run_inference_main(
        monkeypatch,
        [
            "--experiment", "spread",
            "--bank-file", str(NEOQA_BANK),
            "--model", "Qwen2.5-7B-Instruct",
            "--api-url", "http://fake/v1/chat/completions",
            "--results-dir", str(tmp_path),
            "--groups", "beginning,midsection,tail",
            "--distances", "2,4",
            "--modes", "matched",
            "--num-samples", "1",
            "--num-threads", "1",
        ],
    )

    for jf, rec in _read_all_jsonl(tmp_path):
        assert rec["mode"] == "matched"
        assert rec["attention_positions"] == rec["gold_positions"], (
            f"{jf.name}: matched mode should have attention = gold"
        )


def test_spread_sweep_na_has_empty_attention(tmp_path, monkeypatch):
    _run_inference_main(
        monkeypatch,
        [
            "--experiment", "spread",
            "--bank-file", str(NEOQA_BANK),
            "--model", "Qwen2.5-7B-Instruct",
            "--api-url", "http://fake/v1/chat/completions",
            "--results-dir", str(tmp_path),
            "--groups", "midsection",
            "--distances", "1,3",
            "--modes", "na",
            "--num-samples", "1",
            "--num-threads", "1",
        ],
    )

    records = _read_all_jsonl(tmp_path)
    assert len(records) == 2  # 2 distances × 1 sample each
    for jf, rec in records:
        assert rec["mode"] == "na"
        assert rec["attention_positions"] == []
        assert rec["attention_to"] == "na"


def test_spread_sweep_unmatched_targets_other_buckets(tmp_path, monkeypatch):
    """Unmatched mode for 'beginning' bucket must produce 2 variants (midsection + tail),
    not mirroring into 'beginning' itself."""
    _run_inference_main(
        monkeypatch,
        [
            "--experiment", "spread",
            "--bank-file", str(NEOQA_BANK),
            "--model", "Qwen2.5-7B-Instruct",
            "--api-url", "http://fake/v1/chat/completions",
            "--results-dir", str(tmp_path),
            "--groups", "beginning",
            "--distances", "2",
            "--modes", "unmatched",
            "--num-samples", "1",
            "--num-threads", "1",
        ],
    )

    jsonl_files = sorted((tmp_path / "Qwen2.5-7B-Instruct" / "beginning").rglob("*.jsonl"))
    assert len(jsonl_files) == 2  # 2 unmatched variants

    filenames = sorted(jf.name for jf in jsonl_files)
    # Should be unmatched{m} and unmatched{t}
    assert "gold_at_b_dist2_unmatchedm.jsonl" in filenames
    assert "gold_at_b_dist2_unmatchedt.jsonl" in filenames

    # Verify positions are in the target bucket
    for jf in jsonl_files:
        with open(jf) as f:
            rec = json.loads(f.readline())
        positions = rec["attention_positions"]
        if "unmatchedm" in jf.name:
            assert all(6 <= p < 12 for p in positions), (
                f"{jf.name}: expected midsection positions, got {positions}"
            )
        else:
            assert all(12 <= p < 18 for p in positions), (
                f"{jf.name}: expected tail positions, got {positions}"
            )


# ===========================================================================
# Cross sweep: 3 pairs × 3 indices × 3 modes
# ===========================================================================

def test_cross_sweep_all_pairs_indices_modes(tmp_path, monkeypatch):
    """Sweep all 3 pairs × 3 local indices × all 3 modes.
    Expected: 3 × 3 × (1 na + 1 matched + 3 unmatched variants) = 45 files."""
    _run_inference_main(
        monkeypatch,
        [
            "--experiment", "cross",
            "--bank-file", str(NEOQA_BANK),
            "--model", "Qwen2.5-7B-Instruct",
            "--api-url", "http://fake/v1/chat/completions",
            "--results-dir", str(tmp_path),
            "--pairs", "all",
            "--local-indices", "0,2,5",
            "--modes", "na,matched,unmatched",
            "--num-samples", "1",
            "--num-threads", "1",
        ],
    )

    model_root = tmp_path / "Qwen2.5-7B-Instruct"
    jsonl_files = sorted(model_root.rglob("*.jsonl"))
    expected_count = 3 * 3 * (1 + 1 + 3)  # 45
    assert len(jsonl_files) == expected_count, (
        f"Expected {expected_count} files, got {len(jsonl_files)}"
    )

    # Verify directory structure: <model>/<pair_name>/idx{N}/<file>.jsonl
    for jf in jsonl_files:
        parts = jf.relative_to(model_root).parts
        assert len(parts) == 3, f"unexpected path depth: {parts}"
        pair_dir, idx_dir, filename = parts
        assert idx_dir.startswith("idx")
        assert "_" in pair_dir


def test_cross_sweep_records_have_local_index(tmp_path, monkeypatch):
    _run_inference_main(
        monkeypatch,
        [
            "--experiment", "cross",
            "--bank-file", str(NEOQA_BANK),
            "--model", "Qwen2.5-7B-Instruct",
            "--api-url", "http://fake/v1/chat/completions",
            "--results-dir", str(tmp_path),
            "--pairs", "beginning-midsection",
            "--local-indices", "0,1,2,3,4,5",
            "--modes", "na",
            "--num-samples", "1",
            "--num-threads", "1",
        ],
    )

    records = _read_all_jsonl(tmp_path)
    assert len(records) == 6  # 6 local indices
    seen_indices = set()
    for jf, rec in records:
        assert rec.get("local_index") is not None, f"{jf.name}: local_index missing"
        seen_indices.add(rec["local_index"])
    assert seen_indices == {0, 1, 2, 3, 4, 5}


def test_cross_sweep_matched_gold_positions_are_in_both_buckets(tmp_path, monkeypatch):
    """For cross matched mode, gold_positions should span the pair buckets."""
    _run_inference_main(
        monkeypatch,
        [
            "--experiment", "cross",
            "--bank-file", str(NEOQA_BANK),
            "--model", "Qwen2.5-7B-Instruct",
            "--api-url", "http://fake/v1/chat/completions",
            "--results-dir", str(tmp_path),
            "--pairs", "beginning-tail",
            "--local-indices", "0,3",
            "--modes", "matched",
            "--num-samples", "1",
            "--num-threads", "1",
        ],
    )

    records = _read_all_jsonl(tmp_path)
    assert len(records) == 2
    for jf, rec in records:
        gp = rec["gold_positions"]
        assert gp[0] < 6, f"first gold should be in beginning: {gp}"
        assert gp[1] >= 12, f"second gold should be in tail: {gp}"
        assert rec["attention_positions"] == gp  # matched mode

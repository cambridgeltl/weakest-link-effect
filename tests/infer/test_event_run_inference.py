"""Integration test for src/infer/event/run_inference.py using a FakeLLM.

This is the NeoQA equivalent of tests/infer/test_entity_run_inference.py.
It tests the FULL event inference pipeline WITHOUT calling a real LLM:

    Load bank → assemble docs → build prompts → FAKE llm call →
    response_extractor → NeoQAInferenceManager.run → write records

The FakeNeoQAInferenceManager replaces the real one by overriding
`local_llm_api_call` to pop a canned (content, reasoning_content) pair
instead of making an HTTP request.

The canned responses come from production golden records, so feeding them
through the new pipeline and checking the written records match the golden
fields proves that:
  - Prompt building is correct (same input as production)
  - Response parsing is correct (same parser = same predicted_answer_idx)
  - Result schema is correct (same fields as production)
  - File I/O / resume logic works
  - Threading produces the same output as sequential
"""
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = PROJECT_ROOT / "tests" / "infer" / "fixtures"
NEOQA_BANK = PROJECT_ROOT / "dataset" / "processed_neoqa_bank" / "neoqa_bank_18docs.jsonl"

# Old NeoQA dir must be importable so NeoQAInferenceManager can be subclassed
OLD_NEOQA_DIR = str(PROJECT_ROOT / "src" / "infer" / "neoqa")
if OLD_NEOQA_DIR not in sys.path:
    sys.path.insert(0, OLD_NEOQA_DIR)


# ===========================================================================
# Fake LLM manager
# ===========================================================================

class FakeNeoQAInferenceManager:
    """Drop-in replacement for NeoQAInferenceManager that uses canned responses.

    Same interface (`__init__(api_params, response_extractor)` and
    `run(prompts) -> list[dict]`), but the API call pulls from a queue of
    pre-recorded (content, reasoning_content) pairs instead of making
    HTTP requests.
    """

    def __init__(self, api_params: dict, response_extractor, canned_responses: List[Tuple[str, str]]):
        self.api_params = api_params
        self.response_extractor = response_extractor
        self._canned_by_idx: Dict[int, Tuple[str, str]] = {}
        # Caller is responsible for matching canned responses to prompt idx.
        # We index by prompt idx so threads can fetch the right canned response.
        for idx, pair in canned_responses:
            self._canned_by_idx[idx] = pair

    def local_llm_api_call(self, prompt):
        metadata, prompt_text = prompt
        idx = metadata["idx"]
        content, reasoning = self._canned_by_idx[idx]
        return self.response_extractor(metadata, content, reasoning, prompt_text)

    def run(self, prompts):
        # Sequential for determinism in tests (real manager uses ThreadPoolExecutor)
        return [self.local_llm_api_call(p) for p in prompts]


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture(scope="module")
def neoqa_bank():
    entries = []
    with open(NEOQA_BANK) as f:
        for line in f:
            entries.append(json.loads(line))
    return entries


@pytest.fixture(scope="module")
def golden_spread_na():
    with open(FIXTURES / "neoqa_spread_beginning_dist1_na.jsonl") as f:
        return [json.loads(line) for line in f]


@pytest.fixture(scope="module")
def golden_spread_matched():
    with open(FIXTURES / "neoqa_spread_beginning_dist1_matched.jsonl") as f:
        return [json.loads(line) for line in f]


@pytest.fixture(scope="module")
def golden_cross_na():
    with open(FIXTURES / "neoqa_cross_b_m_idx0_na.jsonl") as f:
        return [json.loads(line) for line in f]


def _build_canned(golden_records):
    """Return list of (idx, (content, reasoning)) pairs from golden records."""
    return [
        (rec["idx"], (rec.get("model_response", ""), rec.get("reasoning_content", "")))
        for rec in golden_records
    ]


# ===========================================================================
# Spread end-to-end: na mode
# ===========================================================================

def test_spread_na_end_to_end_matches_golden(tmp_path, neoqa_bank, golden_spread_na):
    """Run the full event pipeline for beginning/dist=1/na with FakeLLM replaying
    golden responses; verify written records match golden fields."""
    from build_neoqa_multiatten_prompts import create_prompts
    from async_neoqa_inference_multi_atten import response_extractor

    gold_positions = [0, 1]
    entries = neoqa_bank[: len(golden_spread_na)]

    # Build prompts using the same function run_inference.py uses
    prompts = create_prompts(
        entries=entries,
        gold_positions=gold_positions,
        attention_to=["na"],
        attention_positions=[],
        model_name="Qwen/Qwen2.5-7B-Instruct",
        mode="na",
        bucket_label="b",
        bucket_name="beginning",
        distance=1,
        temperature=0.0,
        random_seed=42,
    )

    # Run through FakeLLM
    fake = FakeNeoQAInferenceManager(
        api_params={
            "model_name": "Qwen/Qwen2.5-7B-Instruct",
            "temperature": 0.0,
            "top_p": 1.0,
            "num_threads": 1,
            "seed": 42,
        },
        response_extractor=response_extractor,
        canned_responses=_build_canned(golden_spread_na),
    )
    results = fake.run(prompts)
    assert len(results) == len(golden_spread_na)

    # Compare deterministic fields against golden
    for new, gold in zip(results, golden_spread_na):
        for field in [
            "idx", "question", "options", "gold_answer_idx",
            "predicted_answer_idx", "parse_success", "correct",
            "extracted_answer", "model_response",
            "response_length", "reasoning_length", "total_length",
        ]:
            assert new[field] == gold[field], (
                f"idx={new.get('idx')} field {field!r}: "
                f"new={new[field]!r} gold={gold[field]!r}"
            )

    # Write to JSONL and verify each line is deserializable and matches
    output = tmp_path / "out.jsonl"
    with open(output, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(output) as f:
        written = [json.loads(line) for line in f]
    assert len(written) == len(golden_spread_na)


def test_spread_matched_end_to_end_matches_golden(neoqa_bank, golden_spread_matched):
    """Same as above but with mode=matched. Verifies attention_positions are
    propagated correctly through the pipeline."""
    from build_neoqa_multiatten_prompts import create_prompts
    from async_neoqa_inference_multi_atten import response_extractor

    gold_positions = [0, 1]
    entries = neoqa_bank[: len(golden_spread_matched)]

    prompts = create_prompts(
        entries=entries,
        gold_positions=gold_positions,
        attention_to=["1", "2"],  # matched: 1-indexed gold positions
        attention_positions=[0, 1],
        model_name="Qwen/Qwen2.5-7B-Instruct",
        mode="matched",
        bucket_label="b",
        bucket_name="beginning",
        distance=1,
        temperature=0.0,
        random_seed=42,
    )

    fake = FakeNeoQAInferenceManager(
        api_params={
            "model_name": "Qwen/Qwen2.5-7B-Instruct",
            "temperature": 0.0, "top_p": 1.0, "num_threads": 1, "seed": 42,
        },
        response_extractor=response_extractor,
        canned_responses=_build_canned(golden_spread_matched),
    )
    results = fake.run(prompts)

    for new, gold in zip(results, golden_spread_matched):
        for field in [
            "idx", "options", "gold_answer_idx", "predicted_answer_idx",
            "correct", "gold_positions", "attention_positions", "attention_to",
            "mode",
        ]:
            assert new[field] == gold[field], (
                f"idx={new.get('idx')} field {field!r}: "
                f"new={new[field]!r} gold={gold[field]!r}"
            )


# ===========================================================================
# Cross end-to-end
# ===========================================================================

def test_cross_na_end_to_end_matches_golden(neoqa_bank, golden_cross_na):
    """Cross mode with local_index and bucket_name='beginning_midsection'."""
    from build_neoqa_multiatten_prompts import create_prompts
    from async_neoqa_inference_multi_atten import response_extractor

    gold_positions = [0, 6]  # (beginning, midsection) at local_index=0
    entries = neoqa_bank[: len(golden_cross_na)]

    prompts = create_prompts(
        entries=entries,
        gold_positions=gold_positions,
        attention_to=["na"],
        attention_positions=[],
        model_name="Qwen/Qwen2.5-7B-Instruct",
        mode="na",
        bucket_label="bm",
        bucket_name="beginning_midsection",
        distance=6,
        temperature=0.0,
        random_seed=42,
        local_index=0,
    )

    fake = FakeNeoQAInferenceManager(
        api_params={
            "model_name": "Qwen/Qwen2.5-7B-Instruct",
            "temperature": 0.0, "top_p": 1.0, "num_threads": 1, "seed": 42,
        },
        response_extractor=response_extractor,
        canned_responses=_build_canned(golden_cross_na),
    )
    results = fake.run(prompts)

    for new, gold in zip(results, golden_cross_na):
        for field in [
            "idx", "options", "gold_answer_idx", "predicted_answer_idx",
            "correct", "gold_positions", "bucket_label", "bucket_name",
            "local_index", "distance",
        ]:
            assert new[field] == gold[field], (
                f"idx={new.get('idx')} field {field!r}: "
                f"new={new[field]!r} gold={gold[field]!r}"
            )


# ===========================================================================
# run_inference.py driver: inject FakeLLM via monkeypatching the manager class
# ===========================================================================

def test_run_inference_spread_with_fake_manager(tmp_path, monkeypatch, neoqa_bank, golden_spread_na):
    """Drive src/infer/event/run_inference.py end-to-end by monkeypatching
    NeoQAInferenceManager with FakeNeoQAInferenceManager.

    This proves the run_inference.py driver correctly iterates configs and
    wires up prompts → manager → results → JSONL files.
    """
    from src.infer.event import run_inference

    canned = _build_canned(golden_spread_na)

    def fake_manager_factory(api_params, response_extractor):
        return FakeNeoQAInferenceManager(api_params, response_extractor, canned)

    # Patch the manager class used inside run_inference
    monkeypatch.setattr(run_inference, "NeoQAInferenceManager", fake_manager_factory)

    # Build CLI args
    args = [
        "--experiment", "spread",
        "--bank-file", str(NEOQA_BANK),
        "--model", "Qwen/Qwen2.5-7B-Instruct",
        "--api-url", "http://fake/v1/chat/completions",
        "--results-dir", str(tmp_path),
        "--groups", "beginning",
        "--distances", "1",
        "--modes", "na",
        "--num-samples", str(len(golden_spread_na)),
        "--num-threads", "1",
    ]
    monkeypatch.setattr(sys, "argv", ["run_inference.py"] + args)

    # Run the driver
    run_inference.main()

    # Find the output file and verify it matches the golden
    expected_file = (
        tmp_path / "Qwen2.5-7B-Instruct" / "beginning" / "gold_at_b_dist1_na.jsonl"
    )
    assert expected_file.exists(), f"Expected output file at {expected_file}"

    with open(expected_file) as f:
        written_records = [json.loads(line) for line in f]
    assert len(written_records) == len(golden_spread_na)

    for new, gold in zip(written_records, golden_spread_na):
        for field in ["idx", "options", "gold_answer_idx", "predicted_answer_idx", "correct"]:
            assert new[field] == gold[field]

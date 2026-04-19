"""Integration test for src/infer/entity/run_inference.py.

Uses a FakeLLM to drive the full pipeline without a GPU. Verifies that:
  - Output files land at the expected paths
  - Records have the trimmed schema (no ctxs/metadata)
  - The `correct` field is computed consistently with src/evaluate/metrics.py
  - Field values (gold_answer, gold_positions, etc.) match what the old code
    would have produced (cross-checked against golden fixtures).
"""
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = PROJECT_ROOT / "tests" / "infer" / "fixtures"
BANK_FILE = PROJECT_ROOT / "dataset" / "processed_musique_bank" / "musique_bank_18docs.jsonl"


@pytest.fixture(scope="module")
def golden_spread():
    with open(FIXTURES / "musique_spread_beginning_dist1_na.jsonl") as f:
        return [json.loads(line) for line in f]


@pytest.fixture(scope="module")
def golden_cross():
    with open(FIXTURES / "musique_cross_b_m_idx0_na.jsonl") as f:
        return [json.loads(line) for line in f]


def make_fake_llm(canned_responses):
    """Build an llm_fn that returns canned (response, reasoning) pairs in order."""
    it = iter(canned_responses)

    def _call(prompt: str) -> Tuple[str, str]:
        return next(it), ""

    return _call


def make_golden_replay_llm(golden_records):
    """Build an llm_fn that replays each golden record's response_content, in order.

    This lets us verify that feeding the OLD responses through the NEW pipeline
    produces the OLD parsed fields — a strong assertion that the parser behavior
    is preserved end-to-end.
    """
    responses = [(rec.get("response_content", ""), rec.get("reasoning_content", "")) for rec in golden_records]
    it = iter(responses)

    def _call(prompt: str) -> Tuple[str, str]:
        return next(it)

    return _call


def test_process_experiment_file_spread_with_fake_llm(tmp_path, golden_spread):
    """Run process_experiment_file end-to-end with a fake LLM and compare to golden."""
    from src.infer.entity.common import (
        assemble_documents_spread,
        build_attention_instruction,
        build_result_record,
        load_bank,
        process_experiment_file,
    )
    from functools import partial

    # Load 5 real bank entries
    examples = load_bank(BANK_FILE, num_samples=5)
    # Ensure we test the SAME question_ids as the golden fixture
    assert [e["question_id"] for e in examples] == [
        rec["question_id"] for rec in golden_spread
    ], "bank order must match golden fixture order"

    output_file = tmp_path / "out.jsonl"

    assemble_fn = partial(
        assemble_documents_spread, bucket_name="beginning", distance=1
    )

    def build_record(idx, example, documents, gold_positions,
                     response_content, reasoning_content, pred_dict, prompt):
        return build_result_record(
            idx=idx,
            question_id=example.get("question_id", ""),
            question=example["question"],
            model="Qwen/Qwen2.5-7B-Instruct",
            temperature=0.0,
            top_p=1.0,
            prompt_id=0,
            enable_thinking=False,
            mode="na",
            mode_variant="na",
            attention_positions=[],
            gold_positions=gold_positions,
            num_documents=len(documents),
            num_gold_docs=len(example.get("gold_docs", [])),
            num_distractor_docs=len(example.get("distractor_docs", [])),
            gold_distance=gold_positions[1] - gold_positions[0],
            gold_answer=example["answers"][0],
            is_answerable_gt=True,
            response_content=response_content,
            reasoning_content=reasoning_content,
            pred_dict=pred_dict,
            config_name="gold_at_b_dist1_na",
            prompt=prompt,
        )

    llm_fn = make_golden_replay_llm(golden_spread)

    total = process_experiment_file(
        examples=examples,
        output_file=output_file,
        assemble_fn=lambda ex, af=assemble_fn: af(ex),
        llm_fn=llm_fn,
        build_record=build_record,
        attention_instruction=None,
        num_threads=1,
        force_rewrite=False,
        prompt_id=0,
        use_baseline_prompt=False,
    )

    assert total == 5, f"expected 5 records written, got {total}"
    assert output_file.exists()

    # Read back and compare to golden
    with open(output_file) as f:
        new_records = [json.loads(line) for line in f]

    assert len(new_records) == 5

    for i, (new, gold) in enumerate(zip(new_records, golden_spread)):
        # Fields that MUST match exactly
        for field in [
            "idx", "question_id", "question", "gold_answer", "model_answer",
            "is_answerable_pred", "correct", "gold_positions", "gold_positions_1b",
            "gold_distance", "num_documents", "num_gold_docs", "num_distractor_docs",
            "mode", "mode_variant",
        ]:
            assert new[field] == gold[field], (
                f"record {i} field {field!r}: new={new[field]!r} gold={gold[field]!r}"
            )

        # Fields that should be ABSENT from new records (trimmed schema)
        for dropped in ["ctxs", "metadata"]:
            assert dropped not in new, f"record {i} should not contain {dropped!r}"

        # Fields that MUST still be present (debugging)
        for kept in ["response_content", "reasoning_content", "config"]:
            assert kept in new, f"record {i} missing {kept!r}"


def test_process_experiment_file_resumes_from_partial(tmp_path):
    """If the output file already has N records, only process len(examples) - N more."""
    from src.infer.entity.common import (
        assemble_documents_spread,
        build_result_record,
        load_bank,
        process_experiment_file,
    )
    from functools import partial

    examples = load_bank(BANK_FILE, num_samples=5)
    output_file = tmp_path / "out.jsonl"

    # Pre-populate with 3 dummy records
    with open(output_file, "w") as f:
        for i in range(3):
            f.write(json.dumps({"idx": i, "pre_existing": True}) + "\n")

    # Use a fake LLM that returns the SAME response for all calls
    # (and would fail loudly if called more than 2 times — expected remainder)
    call_count = [0]

    def llm_fn(prompt):
        call_count[0] += 1
        return '{"is_answerable": true, "answer_content": "test"}', ""

    def build_record(idx, example, documents, gold_positions,
                     response_content, reasoning_content, pred_dict, prompt):
        return build_result_record(
            idx=idx,
            question_id=example.get("question_id", ""),
            question=example["question"],
            model="fake",
            temperature=0.0,
            top_p=1.0,
            prompt_id=0,
            enable_thinking=False,
            mode="na",
            mode_variant="na",
            attention_positions=[],
            gold_positions=gold_positions,
            num_documents=len(documents),
            num_gold_docs=len(example.get("gold_docs", [])),
            num_distractor_docs=len(example.get("distractor_docs", [])),
            gold_distance=gold_positions[1] - gold_positions[0],
            gold_answer=example["answers"][0],
            is_answerable_gt=True,
            response_content=response_content,
            reasoning_content=reasoning_content,
            pred_dict=pred_dict,
            config_name="test",
            prompt=prompt,
        )

    assemble_fn = partial(
        assemble_documents_spread, bucket_name="beginning", distance=1
    )

    total = process_experiment_file(
        examples=examples,
        output_file=output_file,
        assemble_fn=lambda ex, af=assemble_fn: af(ex),
        llm_fn=llm_fn,
        build_record=build_record,
        attention_instruction=None,
        num_threads=1,
    )

    # Expected: 3 pre-existing + 2 new = 5 total
    assert total == 5
    assert call_count[0] == 2, f"llm_fn should be called for only 2 remaining, got {call_count[0]}"

    with open(output_file) as f:
        lines = f.readlines()
    assert len(lines) == 5

    # First 3 should be the pre-existing dummy records
    for i in range(3):
        rec = json.loads(lines[i])
        assert rec.get("pre_existing") is True

    # Last 2 should be new records with idx=3 and idx=4
    for i in range(3, 5):
        rec = json.loads(lines[i])
        assert rec.get("pre_existing") is None
        assert rec["idx"] == i
        assert rec["model_answer"] == "test"


def test_process_experiment_file_skips_if_complete(tmp_path):
    """If the output file already has len(examples) records, skip entirely."""
    from src.infer.entity.common import (
        assemble_documents_spread,
        build_result_record,
        load_bank,
        process_experiment_file,
    )
    from functools import partial

    examples = load_bank(BANK_FILE, num_samples=3)
    output_file = tmp_path / "out.jsonl"

    # Pre-populate with all 3 records
    with open(output_file, "w") as f:
        for i in range(3):
            f.write(json.dumps({"idx": i, "complete": True}) + "\n")

    llm_called = [False]

    def llm_fn(prompt):
        llm_called[0] = True
        return "", ""

    total = process_experiment_file(
        examples=examples,
        output_file=output_file,
        assemble_fn=lambda ex: assemble_documents_spread(ex, "beginning", 1),
        llm_fn=llm_fn,
        build_record=lambda *a, **kw: {},
        attention_instruction=None,
        num_threads=1,
    )

    assert total == 3
    assert llm_called[0] is False, "llm should not be called when file is complete"

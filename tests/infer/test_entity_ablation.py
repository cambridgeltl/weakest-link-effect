"""Integration test for src/infer/entity/run_ablation.py.

Uses the musique_gold_only.jsonl fixture to verify that the new ablation
runner produces records with fields matching the old code.
"""
import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = PROJECT_ROOT / "tests" / "infer" / "fixtures"
BANK_FILE = PROJECT_ROOT / "dataset" / "processed_musique_bank" / "musique_bank_18docs.jsonl"


@pytest.fixture(scope="module")
def golden_gold_only():
    with open(FIXTURES / "musique_gold_only.jsonl") as f:
        return [json.loads(line) for line in f]


def test_gold_only_docs_returns_only_gold(tmp_path):
    """gold_only_docs helper returns exactly the gold docs, nothing else."""
    from src.infer.entity.common import gold_only_docs

    entry = {"gold_docs": [{"title": "A"}, {"title": "B"}], "distractor_docs": [{"title": "C"}]}
    docs, positions = gold_only_docs(entry)
    assert len(docs) == 2
    assert all(d["isgold"] is True for d in docs)
    assert positions == [0, 1]
    assert docs[0]["title"] == "A"
    assert docs[1]["title"] == "B"


def test_no_docs_returns_empty():
    from src.infer.entity.common import no_docs

    entry = {"gold_docs": [{"title": "A"}], "distractor_docs": [{"title": "B"}]}
    docs, positions = no_docs(entry)
    assert docs == []
    assert positions == []


def test_gold_only_end_to_end_matches_golden(tmp_path, golden_gold_only):
    """Feed the golden fixture's response_content through the new ablation pipeline
    and verify the resulting records match the fields in the golden fixture."""
    from src.infer.entity.common import (
        build_ablation_record,
        gold_only_docs,
        load_bank,
        process_experiment_file,
    )

    examples = load_bank(BANK_FILE, num_samples=5)
    # Ensure bank order matches golden (sanity check)
    assert [e["question_id"] for e in examples] == [
        rec["question_id"] for rec in golden_gold_only
    ]

    output_file = tmp_path / "gold_only_results.jsonl"

    # Replay golden responses
    responses = [
        (rec.get("response_content", ""), rec.get("reasoning_content", ""))
        for rec in golden_gold_only
    ]
    it = iter(responses)

    def llm_fn(prompt):
        return next(it)

    def build_record(idx, example, documents, gold_positions,
                     response_content, reasoning_content, pred_dict, prompt):
        return build_ablation_record(
            idx=idx,
            question_id=example.get("question_id", ""),
            question=example["question"],
            model="Qwen/Qwen2.5-7B-Instruct",
            temperature=0.0,
            top_p=1.0,
            prompt_id=0,
            enable_thinking=False,
            num_documents=len(documents),
            num_gold_docs=len(example.get("gold_docs", [])),
            gold_answer=example["answers"][0],
            is_answerable_gt=True,
            response_content=response_content,
            reasoning_content=reasoning_content,
            pred_dict=pred_dict,
            experiment_type="gold_only_oracle",
            prompt=prompt,
        )

    total = process_experiment_file(
        examples=examples,
        output_file=output_file,
        assemble_fn=gold_only_docs,
        llm_fn=llm_fn,
        build_record=build_record,
        attention_instruction=None,
        num_threads=1,
    )

    assert total == 5

    with open(output_file) as f:
        new_records = [json.loads(line) for line in f]

    assert len(new_records) == 5

    for i, (new, gold) in enumerate(zip(new_records, golden_gold_only)):
        # Fields that must match exactly
        for field in [
            "idx", "question_id", "question", "gold_answer", "model_answer",
            "is_answerable_pred", "correct", "num_gold_docs", "num_documents",
            "experiment_type",
        ]:
            assert new[field] == gold[field], (
                f"record {i} field {field!r}: new={new[field]!r} gold={gold[field]!r}"
            )

        # Trimmed schema: metadata MUST be absent
        assert "metadata" not in new, f"record {i}: metadata should be dropped"

        # But ablation records don't have spread/cross fields either
        for absent in ["mode", "gold_positions", "gold_distance", "attention_positions"]:
            assert absent not in new, f"record {i}: {absent} should not be in ablation"


# ---------------------------------------------------------------------------
# no_doc end-to-end (parallel to test_gold_only_end_to_end_matches_golden)
# ---------------------------------------------------------------------------

def test_no_doc_end_to_end_with_fake_llm(tmp_path):
    """Run no_doc through process_experiment_file with canned responses.

    Unlike gold_only, we don't have production no_doc records with clean
    structured responses to replay, so we use a simple canned response and
    verify the pipeline produces valid records with experiment_type='no_doc_ablation'
    and num_documents=0.
    """
    from src.infer.entity.common import (
        build_ablation_record,
        load_bank,
        no_docs,
        process_experiment_file,
    )

    examples = load_bank(BANK_FILE, num_samples=3)
    output_file = tmp_path / "no_doc_results.jsonl"

    def llm_fn(prompt):
        # Canned: answer is "", unanswerable (typical for no-doc)
        return '{"is_answerable": false, "answer_content": ""}', ""

    def build_record(idx, example, documents, gold_positions,
                     response_content, reasoning_content, pred_dict, prompt):
        return build_ablation_record(
            idx=idx,
            question_id=example.get("question_id", ""),
            question=example["question"],
            model="Qwen/Qwen2.5-7B-Instruct",
            temperature=0.0,
            top_p=1.0,
            prompt_id=0,
            enable_thinking=False,
            num_documents=len(documents),
            num_gold_docs=len(documents),  # 0 for no_doc
            gold_answer=example["answers"][0],
            is_answerable_gt=True,
            response_content=response_content,
            reasoning_content=reasoning_content,
            pred_dict=pred_dict,
            experiment_type="no_doc_ablation",
            prompt=prompt,
        )

    total = process_experiment_file(
        examples=examples,
        output_file=output_file,
        assemble_fn=no_docs,
        llm_fn=llm_fn,
        build_record=build_record,
        attention_instruction=None,
        num_threads=1,
    )

    assert total == 3
    with open(output_file) as f:
        records = [json.loads(line) for line in f]

    assert len(records) == 3
    for rec in records:
        assert rec["experiment_type"] == "no_doc_ablation"
        assert rec["num_documents"] == 0
        assert rec["num_gold_docs"] == 0
        assert rec["model_answer"] == ""
        assert rec["is_answerable_pred"] is False
        assert rec["correct"] is False  # compute_exact("", gold) = 0 for any non-empty gold
        # Must NOT have spread/cross fields
        for absent in ["mode", "gold_positions", "attention_positions", "ctxs", "metadata"]:
            assert absent not in rec

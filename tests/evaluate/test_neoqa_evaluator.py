"""Tests for src/evaluate/datasets/neoqa.py evaluator."""
from pathlib import Path
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def test_neoqa_evaluate_normal():
    from src.evaluate.datasets.neoqa import evaluate_file
    result = evaluate_file(FIXTURES / "neoqa_normal.jsonl")
    assert result["total"] == 4
    assert result["correct"] == 2
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["mean_f1"] is None
    assert result["fallback_count"] == 0
    assert result["skipped_count"] == 0


def test_neoqa_evaluate_fallback():
    from src.evaluate.datasets.neoqa import evaluate_file
    result = evaluate_file(FIXTURES / "neoqa_fallback.jsonl")
    assert result["total"] == 2
    assert result["correct"] == 1  # First: "Answer: 2" -> idx 1 -> matches gold 1
    assert result["fallback_count"] == 2
    assert result["mean_f1"] is None


def test_neoqa_evaluate_malformed():
    from src.evaluate.datasets.neoqa import evaluate_file
    result = evaluate_file(FIXTURES / "neoqa_malformed.jsonl")
    assert result["total"] == 2
    assert result["correct"] == 2
    assert result["skipped_count"] == 1


def test_neoqa_evaluate_empty_file(tmp_path):
    from src.evaluate.datasets.neoqa import evaluate_file
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("")
    result = evaluate_file(empty_file)
    assert result["total"] == 0
    assert result["accuracy"] == 0.0

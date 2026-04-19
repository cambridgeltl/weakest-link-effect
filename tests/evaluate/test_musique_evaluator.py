"""Tests for src/evaluate/datasets/musique.py evaluator."""
from pathlib import Path
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def test_musique_evaluate_normal():
    from src.evaluate.datasets.musique import evaluate_file
    result = evaluate_file(FIXTURES / "musique_normal.jsonl")
    assert result["total"] == 3
    assert result["correct"] == 2
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["mean_f1"] is not None
    assert result["mean_f1"] > 0
    assert result["fallback_count"] == 0


def test_musique_evaluate_fallback():
    from src.evaluate.datasets.musique import evaluate_file
    result = evaluate_file(FIXTURES / "musique_fallback.jsonl")
    assert result["total"] == 2
    assert result["correct"] == 1
    assert result["fallback_count"] == 1
    assert result["mean_f1"] == pytest.approx(1.0)


def test_musique_evaluate_all_fallback():
    from src.evaluate.datasets.musique import evaluate_file
    result = evaluate_file(FIXTURES / "musique_all_fallback.jsonl")
    assert result["total"] == 2
    assert result["correct"] == 1
    assert result["fallback_count"] == 2
    assert result["mean_f1"] is None


def test_musique_evaluate_int_correct():
    from src.evaluate.datasets.musique import evaluate_file
    result = evaluate_file(FIXTURES / "musique_int_correct.jsonl")
    assert result["total"] == 2
    assert result["correct"] == 1
    assert result["fallback_count"] == 1


def test_musique_evaluate_empty_file(tmp_path):
    from src.evaluate.datasets.musique import evaluate_file
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("")
    result = evaluate_file(empty_file)
    assert result["total"] == 0
    assert result["accuracy"] == 0.0
    assert result["mean_f1"] is None

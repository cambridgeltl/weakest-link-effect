"""Tests for src/evaluate/datasets/twowiki.py evaluator."""
from pathlib import Path
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def test_twowiki_reuses_musique():
    from src.evaluate.datasets.twowiki import evaluate_file
    result = evaluate_file(FIXTURES / "musique_normal.jsonl")
    assert result["total"] == 3
    assert result["correct"] == 2

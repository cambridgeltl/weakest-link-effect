"""Tests for src.analyze.compute_stats — bootstrap CI and McNemar."""
import pytest
import numpy as np

from src.analyze.compute_stats import bootstrap_ci, run_mcnemar


class TestBootstrapCi:
    def test_deterministic_with_seed(self):
        scores = [1, 1, 1, 0, 0, 1, 0, 1, 1, 0]
        lo1, hi1 = bootstrap_ci(scores, B=1000, seed=42)
        lo2, hi2 = bootstrap_ci(scores, B=1000, seed=42)
        assert lo1 == lo2
        assert hi1 == hi2

    def test_perfect_scores(self):
        scores = [1] * 100
        lo, hi = bootstrap_ci(scores, B=1000, seed=42)
        assert lo == 1.0
        assert hi == 1.0

    def test_ci_bounds(self):
        scores = [1, 1, 1, 0, 0, 1, 0, 1, 1, 0]
        lo, hi = bootstrap_ci(scores, B=5000, seed=42)
        assert 0.0 <= lo <= hi <= 1.0
        mean = sum(scores) / len(scores)
        assert lo <= mean <= hi


class TestMcNemar:
    def test_significant_improvement(self):
        na = [0] * 100 + [1] * 50
        matched = [1] * 100 + [1] * 50
        result = run_mcnemar(na, matched)
        assert result["c_better"] == 100
        assert result["b_worse"] == 0
        assert result["p_value"] < 0.001

    def test_no_difference(self):
        na = [1, 0, 1, 0, 1, 0]
        matched = [1, 0, 1, 0, 1, 0]
        result = run_mcnemar(na, matched)
        assert result["b_worse"] == 0
        assert result["c_better"] == 0

    def test_return_keys(self):
        result = run_mcnemar([1, 0], [0, 1])
        assert set(result.keys()) == {"a", "b_worse", "c_better", "d", "p_value"}

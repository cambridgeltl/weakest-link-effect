"""Cross-check new metrics against baseline MoreDocsSameLen functions."""
import sys
from pathlib import Path
import pytest

BASELINE_ROOT = Path(__file__).resolve().parents[2] / "baseline" / "MoreDocsSameLen"


@pytest.mark.skipif(
    not BASELINE_ROOT.exists(),
    reason="Baseline directory not found",
)
class TestBaselineCrossCheck:
    @classmethod
    def setup_class(cls):
        sys.path.insert(0, str(BASELINE_ROOT))
        from evaluation_classes.MusiQue_metrics.answer import (
            normalize_answer as baseline_normalize,
            compute_exact as baseline_exact,
            compute_f1 as baseline_f1,
        )
        cls.baseline_normalize = staticmethod(baseline_normalize)
        cls.baseline_exact = staticmethod(baseline_exact)
        cls.baseline_f1 = staticmethod(baseline_f1)

    @classmethod
    def teardown_class(cls):
        sys.path.remove(str(BASELINE_ROOT))

    def test_normalize_answer_matches_baseline(self):
        from src.evaluate.metrics import normalize_answer
        test_cases = [
            "The Quick Brown Fox",
            "Hello, World!",
            "a cat an the dog",
            "Miller County",
            "",
            "  extra   spaces  ",
            "Toronto Coach Terminal",
            "Tanis",
        ]
        for case in test_cases:
            assert normalize_answer(case) == self.baseline_normalize(case), (
                f"Mismatch for: {case!r}"
            )

    def test_compute_exact_matches_baseline(self):
        from src.evaluate.metrics import compute_exact
        pairs = [
            ("Miller County", "Miller County"),
            ("The Miller County", "miller county"),
            ("Miller County", "Baker County"),
            ("", ""),
            ("answer", ""),
            ("Toronto Coach Terminal", "toronto coach terminal"),
        ]
        for gold, pred in pairs:
            assert compute_exact(gold, pred) == self.baseline_exact(
                gold, pred
            ), f"Mismatch for: {gold!r} vs {pred!r}"

    def test_compute_f1_matches_baseline(self):
        from src.evaluate.metrics import compute_f1
        pairs = [
            ("Miller County", "Miller County"),
            ("Miller County", "Miller"),
            ("the Battle of Gettysburg", "Gettysburg"),
            ("Paris", "London"),
            ("", ""),
            ("answer", ""),
        ]
        for gold, pred in pairs:
            new_f1 = compute_f1(gold, pred)
            old_f1 = self.baseline_f1(gold, pred)
            assert abs(new_f1 - old_f1) < 1e-9, (
                f"F1 mismatch for: {gold!r} vs {pred!r}: "
                f"new={new_f1}, old={old_f1}"
            )

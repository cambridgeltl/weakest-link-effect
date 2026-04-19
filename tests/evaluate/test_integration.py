"""Integration tests against actual result files."""
from pathlib import Path
import pytest

RESULTS_ROOT = Path("results")


NEOQA_SPREAD = RESULTS_ROOT / "neoqa" / "same_timeline" / "spread"
MUSIQUE_SPREAD = RESULTS_ROOT / "musique" / "2hop" / "spread"
TWOWIKI_SPREAD = RESULTS_ROOT / "2wiki" / "composition" / "spread"
MUSIQUE_MULTIHOP = RESULTS_ROOT / "musique" / "multihop"


@pytest.mark.skipif(
    not NEOQA_SPREAD.exists(),
    reason="Real results not available",
)
class TestIntegrationNeoQA:
    def test_neoqa_spread_one_file(self):
        from src.evaluate.datasets.neoqa import evaluate_file
        test_file = next(NEOQA_SPREAD.rglob("*.jsonl"))
        result = evaluate_file(test_file)
        assert result["total"] > 0
        assert 0 <= result["accuracy"] <= 1.0
        assert result["mean_f1"] is None
        assert result["skipped_count"] == 0


@pytest.mark.skipif(
    not MUSIQUE_SPREAD.exists(),
    reason="Real results not available",
)
class TestIntegrationMuSiQue:
    def test_musique_spread_one_file(self):
        from src.evaluate.datasets.musique import evaluate_file
        test_file = next(MUSIQUE_SPREAD.rglob("*.jsonl"))
        result = evaluate_file(test_file)
        assert result["total"] > 0
        assert 0 <= result["accuracy"] <= 1.0
        assert result["skipped_count"] == 0


@pytest.mark.skipif(
    not TWOWIKI_SPREAD.exists(),
    reason="Real results not available",
)
class TestIntegration2Wiki:
    def test_2wiki_spread_one_file(self):
        from src.evaluate.datasets.twowiki import evaluate_file
        test_file = next(TWOWIKI_SPREAD.rglob("*.jsonl"))
        result = evaluate_file(test_file)
        assert result["total"] > 0
        assert 0 <= result["accuracy"] <= 1.0


@pytest.mark.skipif(
    not MUSIQUE_MULTIHOP.exists(),
    reason="Real results not available",
)
class TestIntegrationMultihop:
    def test_multihop_one_file(self):
        from src.evaluate.datasets.musique import evaluate_file
        test_file = next(MUSIQUE_MULTIHOP.rglob("*.jsonl"))
        result = evaluate_file(test_file)
        assert result["total"] > 0
        assert result["fallback_count"] >= 0

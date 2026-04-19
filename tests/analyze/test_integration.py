"""Integration tests: verify new analysis pipeline matches golden baselines.

These tests use real result files and compare accuracy numbers
against baselines captured from the existing analysis scripts.
"""
import json
import pytest
from pathlib import Path

import yaml

from src.analyze.datasets import EVALUATORS
from src.analyze.core import scan_and_evaluate, categorize_by_bucket

FIXTURES = Path(__file__).parent / "fixtures"
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Map long bucket names used in cross-bucket golden files to short labels
_BUCKET_LONG_TO_SHORT = {
    "beginning": "b",
    "midsection": "m",
    "tail": "t",
}

# Map long pair names to short pair keys used by categorize_cross_results
_PAIR_LONG_TO_SHORT = {
    "beginning_midsection": "bm",
    "beginning_tail": "bt",
    "midsection_tail": "mt",
}


def load_config():
    config_path = PROJECT_ROOT / "config" / "evaluate.yaml"
    if not config_path.exists():
        pytest.skip(f"Config not found: {config_path}")
    with open(config_path) as f:
        return yaml.safe_load(f)


def _load_golden(name):
    path = FIXTURES / name
    if not path.exists():
        pytest.skip(f"Golden fixture not found: {path}")
    with open(path) as f:
        return json.load(f)


def _check_results_exist(path_template, experiment, model):
    """Skip if result files don't exist (e.g., on CI without data)."""
    spread_dir = Path(path_template.format(experiment=experiment, model=model))
    if not spread_dir.exists():
        pytest.skip(f"Results dir not found: {spread_dir}")
    return spread_dir


class TestSpreadNeoqaGolden:
    """Verify NeoQA spread accuracy matches golden baselines."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.golden = _load_golden("golden_spread_neoqa.json")
        self.config = load_config()
        self.ds = self.config["datasets"]["neoqa"]
        self.evaluate_fn = EVALUATORS[self.ds["type"]]

    def test_per_model_bucket_accuracy(self):
        path_template = self.ds["path_template"]
        tested = 0
        for model, buckets in self.golden.items():
            spread_dir = Path(path_template.format(experiment="spread", model=model))
            if not spread_dir.exists():
                continue
            for cond in ("na", "matched"):
                results = scan_and_evaluate(spread_dir, cond, self.evaluate_fn)
                cat = categorize_by_bucket(results)
                for bl in ("b", "m", "t"):
                    if bl not in buckets or cond not in buckets[bl]:
                        continue
                    # Golden stores accuracy as fraction 0-1, pipeline as percentage 0-100
                    expected_pct = buckets[bl][cond]["accuracy"] * 100
                    actual_pct = cat[bl]["accuracy"]
                    assert abs(actual_pct - expected_pct) < 0.01, (
                        f"{model}/{bl}/{cond}: expected {expected_pct:.4f}%, got {actual_pct:.4f}%"
                    )
                    tested += 1
        assert tested > 0, "No models found in results — integration test cannot validate"


class TestSpreadMusiqueGolden:
    """Verify MuSiQue spread accuracy matches golden baselines.

    This is the critical test: it proves that src.evaluate.metrics
    normalization matches the old baseline normalization.
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        self.golden = _load_golden("golden_spread_musique.json")
        self.config = load_config()
        self.ds = self.config["datasets"]["musique"]
        self.evaluate_fn = EVALUATORS[self.ds["type"]]

    def test_per_model_bucket_accuracy(self):
        path_template = self.ds["path_template"]
        tested = 0
        for model, buckets in self.golden.items():
            spread_dir = Path(path_template.format(experiment="spread", model=model))
            if not spread_dir.exists():
                continue
            for cond in ("na", "matched"):
                results = scan_and_evaluate(spread_dir, cond, self.evaluate_fn)
                cat = categorize_by_bucket(results)
                for bl in ("b", "m", "t"):
                    if bl not in buckets or cond not in buckets[bl]:
                        continue
                    expected_pct = buckets[bl][cond]["accuracy"] * 100
                    actual_pct = cat[bl]["accuracy"]
                    assert abs(actual_pct - expected_pct) < 0.01, (
                        f"{model}/{bl}/{cond}: expected {expected_pct:.4f}%, got {actual_pct:.4f}%"
                    )
                    tested += 1
        assert tested > 0, "No models found in results — integration test cannot validate"

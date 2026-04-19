"""Tests for src/evaluate/evaluate.py CLI entry point."""
import json
from pathlib import Path
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def test_evaluate_single_file(tmp_path):
    """Evaluate writes .metrics.json alongside JSONL."""
    from src.evaluate.evaluate import evaluate_directory

    model_dir = tmp_path / "beginning"
    model_dir.mkdir()
    src = FIXTURES / "neoqa_normal.jsonl"
    dst = model_dir / "test.jsonl"
    dst.write_text(src.read_text())

    evaluate_directory(tmp_path, "neoqa", force=True)

    metrics_file = model_dir / "test.metrics.json"
    assert metrics_file.exists()
    metrics = json.loads(metrics_file.read_text())
    assert metrics["total"] == 4
    assert metrics["correct"] == 2


def test_evaluate_skip_if_fresh(tmp_path):
    """Skip evaluation if .metrics.json is newer than .jsonl."""
    from src.evaluate.evaluate import evaluate_directory

    model_dir = tmp_path / "beginning"
    model_dir.mkdir()
    src = FIXTURES / "neoqa_normal.jsonl"
    jsonl_file = model_dir / "test.jsonl"
    jsonl_file.write_text(src.read_text())

    evaluate_directory(tmp_path, "neoqa", force=False)
    metrics_file = model_dir / "test.metrics.json"
    first_content = metrics_file.read_text()

    evaluate_directory(tmp_path, "neoqa", force=False)
    assert metrics_file.read_text() == first_content


def test_evaluate_force_overwrites(tmp_path):
    """--force re-evaluates even if .metrics.json exists."""
    from src.evaluate.evaluate import evaluate_directory

    model_dir = tmp_path / "beginning"
    model_dir.mkdir()
    src = FIXTURES / "neoqa_normal.jsonl"
    jsonl_file = model_dir / "test.jsonl"
    jsonl_file.write_text(src.read_text())

    evaluate_directory(tmp_path, "neoqa", force=False)
    metrics_file = model_dir / "test.metrics.json"
    assert metrics_file.exists()

    evaluate_directory(tmp_path, "neoqa", force=True)
    assert metrics_file.exists()


def test_evaluate_zero_files_errors(tmp_path):
    """Error if directory has no JSONL files."""
    from src.evaluate.evaluate import evaluate_directory

    with pytest.raises(FileNotFoundError):
        evaluate_directory(tmp_path, "neoqa", force=True)

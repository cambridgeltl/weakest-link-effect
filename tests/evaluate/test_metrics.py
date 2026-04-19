"""Tests for src/evaluate/metrics.py — normalization and exact match."""
import pytest


def test_normalize_answer_basic():
    from src.evaluate.metrics import normalize_answer
    assert normalize_answer("The Quick Brown Fox") == "quick brown fox"


def test_normalize_answer_punctuation():
    from src.evaluate.metrics import normalize_answer
    assert normalize_answer("Hello, World!") == "hello world"


def test_normalize_answer_articles():
    from src.evaluate.metrics import normalize_answer
    assert normalize_answer("a cat an the dog") == "cat dog"


def test_normalize_answer_whitespace():
    from src.evaluate.metrics import normalize_answer
    assert normalize_answer("  extra   spaces  ") == "extra spaces"


def test_normalize_answer_empty():
    from src.evaluate.metrics import normalize_answer
    assert normalize_answer("") == ""


def test_compute_exact_match():
    from src.evaluate.metrics import compute_exact
    assert compute_exact("Miller County", "Miller County") == 1


def test_compute_exact_normalization():
    from src.evaluate.metrics import compute_exact
    assert compute_exact("The Miller County", "miller county") == 1


def test_compute_exact_mismatch():
    from src.evaluate.metrics import compute_exact
    assert compute_exact("Miller County", "Baker County") == 0


def test_compute_exact_empty():
    from src.evaluate.metrics import compute_exact
    assert compute_exact("", "") == 1


def test_compute_exact_one_empty():
    from src.evaluate.metrics import compute_exact
    assert compute_exact("answer", "") == 0


def test_compute_exact_option_match():
    from src.evaluate.metrics import compute_exact_option
    assert compute_exact_option(1, 1) == 1


def test_compute_exact_option_mismatch():
    from src.evaluate.metrics import compute_exact_option
    assert compute_exact_option(2, 1) == 0


def test_compute_exact_option_none():
    from src.evaluate.metrics import compute_exact_option
    assert compute_exact_option(None, 1) == 0


def test_compute_f1_exact_match():
    from src.evaluate.metrics import compute_f1
    assert compute_f1("Miller County", "Miller County") == 1.0

def test_compute_f1_partial_overlap():
    from src.evaluate.metrics import compute_f1
    f1 = compute_f1("the Battle of Gettysburg", "Gettysburg")
    assert 0.4 < f1 < 0.6

def test_compute_f1_no_overlap():
    from src.evaluate.metrics import compute_f1
    assert compute_f1("Paris", "London") == 0

def test_compute_f1_empty_both():
    from src.evaluate.metrics import compute_f1
    assert compute_f1("", "") == 1

def test_compute_f1_empty_one():
    from src.evaluate.metrics import compute_f1
    assert compute_f1("answer", "") == 0

def test_compute_f1_normalization():
    from src.evaluate.metrics import compute_f1
    f1 = compute_f1("Miller County", "Miller")
    assert 0.6 < f1 < 0.7


def test_extract_answer_content_plain_string():
    from src.evaluate.metrics import extract_answer_content
    assert extract_answer_content("Miller County", is_gold=True) == "Miller County"

def test_extract_answer_content_gold_passthrough():
    from src.evaluate.metrics import extract_answer_content
    assert extract_answer_content("Paris", is_gold=True) == "Paris"

def test_extract_answer_content_model_plain():
    from src.evaluate.metrics import extract_answer_content
    assert extract_answer_content("Miller County", is_gold=False) == "Miller County"

def test_extract_answer_content_model_embedded_dict():
    from src.evaluate.metrics import extract_answer_content
    raw = "{'is_answerable': True, 'answer_content': 'Paris'}"
    assert extract_answer_content(raw, is_gold=False) == "Paris"

def test_extract_answer_content_model_double_quote_json():
    from src.evaluate.metrics import extract_answer_content
    raw = '{"is_answerable": true, "answer_content": "Tokyo"}'
    assert extract_answer_content(raw, is_gold=False) == "Tokyo"

def test_extract_answer_content_empty():
    from src.evaluate.metrics import extract_answer_content
    assert extract_answer_content("", is_gold=False) == ""

def test_extract_answer_content_truncated():
    from src.evaluate.metrics import extract_answer_content
    raw = "{'answer_content': 'Par"
    assert extract_answer_content(raw, is_gold=False) == "Par"


def test_extract_last_line_answer_basic():
    from src.evaluate.metrics import extract_last_line_answer
    assert extract_last_line_answer("Some reasoning...\nAnswer: 3") == "3"

def test_extract_last_line_answer_reasoning_model():
    from src.evaluate.metrics import extract_last_line_answer
    text = "Let me think... Answer: maybe 2\nFinal Answer: 3"
    assert extract_last_line_answer(text) == "3"

def test_extract_last_line_answer_with_brackets():
    from src.evaluate.metrics import extract_last_line_answer
    assert extract_last_line_answer("Answer: [2]") == "[2]"

def test_extract_last_line_answer_none():
    from src.evaluate.metrics import extract_last_line_answer
    assert extract_last_line_answer("No answer here") is None

def test_extract_last_line_answer_empty():
    from src.evaluate.metrics import extract_last_line_answer
    assert extract_last_line_answer("") is None

def test_parse_answer_to_index_number():
    from src.evaluate.metrics import parse_answer_to_index
    assert parse_answer_to_index("2", ["A", "B", "C"]) == 1

def test_parse_answer_to_index_bracket():
    from src.evaluate.metrics import parse_answer_to_index
    assert parse_answer_to_index("[1]", ["A", "B", "C"]) == 0

def test_parse_answer_to_index_bracket_with_text():
    from src.evaluate.metrics import parse_answer_to_index
    options = ["First option", "Second option"]
    assert parse_answer_to_index("[2] Second option", options) == 1

def test_parse_answer_to_index_text_match():
    from src.evaluate.metrics import parse_answer_to_index
    options = ["Paris", "London", "Tokyo"]
    assert parse_answer_to_index("London", options) == 1

def test_parse_answer_to_index_out_of_range():
    from src.evaluate.metrics import parse_answer_to_index
    assert parse_answer_to_index("99", ["A", "B"]) is None

def test_parse_answer_to_index_empty():
    from src.evaluate.metrics import parse_answer_to_index
    assert parse_answer_to_index("", ["A", "B"]) is None

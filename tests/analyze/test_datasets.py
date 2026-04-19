"""Tests for src.analyze.datasets — dataset-specific record evaluators."""
import pytest

from src.analyze.datasets import evaluate_record_mcq, evaluate_record_open, EVALUATORS


class TestEvaluateRecordMcq:
    def test_correct_true(self):
        assert evaluate_record_mcq({"correct": True}) == 1

    def test_correct_false(self):
        assert evaluate_record_mcq({"correct": False}) == 0

    def test_missing_correct_field(self):
        assert evaluate_record_mcq({}) == 0

    def test_correct_truthy_int(self):
        assert evaluate_record_mcq({"correct": 1}) == 1

    def test_correct_none(self):
        assert evaluate_record_mcq({"correct": None}) == 0


class TestEvaluateRecordOpen:
    def test_exact_match(self):
        record = {"model_answer": "Paris", "gold_answer": "Paris"}
        assert evaluate_record_open(record) == 1

    def test_case_insensitive(self):
        record = {"model_answer": "paris", "gold_answer": "Paris"}
        assert evaluate_record_open(record) == 1

    def test_no_match(self):
        record = {"model_answer": "London", "gold_answer": "Paris"}
        assert evaluate_record_open(record) == 0

    def test_article_removal(self):
        record = {"model_answer": "the Eiffel Tower", "gold_answer": "Eiffel Tower"}
        assert evaluate_record_open(record) == 1

    def test_punctuation_removal(self):
        record = {"model_answer": "Paris.", "gold_answer": "Paris"}
        assert evaluate_record_open(record) == 1

    def test_dict_answer_content(self):
        record = {
            "model_answer": "{'answer_content': 'Paris'}",
            "gold_answer": "Paris",
        }
        assert evaluate_record_open(record) == 1

    def test_empty_answers(self):
        record = {"model_answer": "", "gold_answer": "Paris"}
        assert evaluate_record_open(record) == 0


class TestEvaluators:
    def test_multiple_choice_key(self):
        assert EVALUATORS["multiple_choice"] is evaluate_record_mcq

    def test_open_ended_key(self):
        assert EVALUATORS["open_ended"] is evaluate_record_open

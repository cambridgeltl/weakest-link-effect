"""Dataset-specific record evaluators for the analysis pipeline.

Each evaluator takes a single JSONL record dict and returns 1 (correct) or 0.
EVALUATORS maps (dataset_type, metric) → evaluator. `get_evaluator` resolves
a metric name to a callable; default metric is "em".
"""
from src.evaluate.metrics import (
    compute_contains,
    compute_exact,
    extract_answer_content,
)


def evaluate_record_mcq(record: dict) -> int:
    """NeoQA: return 1 if record['correct'] is truthy, else 0."""
    return int(bool(record.get("correct")))


def _extracted(record: dict) -> tuple[str, str]:
    model_answer = record.get("model_answer", "")
    gold_answer = record.get("gold_answer", "")
    pred = extract_answer_content(model_answer, is_gold=False)
    gold = extract_answer_content(gold_answer, is_gold=True)
    return gold, pred


def evaluate_record_open(record: dict) -> int:
    """MuSiQue/2Wiki: exact match on normalized strings."""
    gold, pred = _extracted(record)
    return compute_exact(gold, pred)


def evaluate_record_open_contains(record: dict) -> int:
    """MuSiQue/2Wiki: 1 iff normalized gold is a substring of normalized pred."""
    gold, pred = _extracted(record)
    return compute_contains(gold, pred)


EVALUATORS = {
    ("multiple_choice", "em"): evaluate_record_mcq,
    ("multiple_choice", "contains"): evaluate_record_mcq,
    ("open_ended", "em"): evaluate_record_open,
    ("open_ended", "contains"): evaluate_record_open_contains,
}


def get_evaluator(dataset_type: str, metric: str = "em"):
    try:
        return EVALUATORS[(dataset_type, metric)]
    except KeyError as exc:
        raise ValueError(
            f"No evaluator for dataset_type={dataset_type!r} metric={metric!r}. "
            f"Available: {sorted(EVALUATORS)}"
        ) from exc

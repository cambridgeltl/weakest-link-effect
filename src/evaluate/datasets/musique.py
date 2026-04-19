"""MuSiQue dataset evaluator — open-ended questions."""
import json
import logging
from pathlib import Path

from src.evaluate.metrics import (
    EvalResult,
    compute_exact,
    compute_f1,
    extract_answer_content,
)

logger = logging.getLogger(__name__)


def evaluate_file(filepath: Path) -> EvalResult:
    """Evaluate a MuSiQue/2Wiki JSONL result file."""
    total = 0
    correct = 0
    fallback_count = 0
    skipped_count = 0
    f1_scores = []

    with open(filepath) as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                logger.warning(
                    "%s:%d: malformed JSON, skipping", filepath, line_num
                )
                skipped_count += 1
                continue

            total += 1
            model_answer = record.get("model_answer", "")
            gold_answer = record.get("gold_answer", "")

            if model_answer and gold_answer:
                pred = extract_answer_content(model_answer, is_gold=False)
                gold = extract_answer_content(gold_answer, is_gold=True)
                is_correct = compute_exact(gold, pred)
                f1 = compute_f1(gold, pred)
                if is_correct:
                    correct += 1
                f1_scores.append(f1)
            else:
                fallback_count += 1
                if record.get("correct"):
                    correct += 1

    mean_f1 = None
    if f1_scores:
        mean_f1 = sum(f1_scores) / len(f1_scores)
    elif total > 0 and fallback_count == total:
        logger.warning(
            "%s: all %d records used fallback path; F1 unavailable",
            filepath,
            total,
        )

    return EvalResult(
        total=total,
        correct=correct,
        accuracy=correct / total if total > 0 else 0.0,
        mean_f1=mean_f1,
        fallback_count=fallback_count,
        skipped_count=skipped_count,
    )

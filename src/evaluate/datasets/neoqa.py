"""NeoQA dataset evaluator — multiple-choice questions."""
import json
import logging
from pathlib import Path

from src.evaluate.metrics import (
    EvalResult,
    compute_exact_option,
    extract_last_line_answer,
    parse_answer_to_index,
)

logger = logging.getLogger(__name__)


def evaluate_file(filepath: Path) -> EvalResult:
    """Evaluate a NeoQA JSONL result file."""
    total = 0
    correct = 0
    fallback_count = 0
    skipped_count = 0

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
            gold_idx = record["gold_answer_idx"]
            pred_idx = record.get("predicted_answer_idx")

            if pred_idx is None:
                fallback_count += 1
                model_response = record.get("model_response", "")
                options = record.get("options", [])
                answer_str = extract_last_line_answer(model_response)
                if answer_str and options:
                    pred_idx = parse_answer_to_index(answer_str, options)

            if compute_exact_option(pred_idx, gold_idx):
                correct += 1

    return EvalResult(
        total=total,
        correct=correct,
        accuracy=correct / total if total > 0 else 0.0,
        mean_f1=None,
        fallback_count=fallback_count,
        skipped_count=skipped_count,
    )

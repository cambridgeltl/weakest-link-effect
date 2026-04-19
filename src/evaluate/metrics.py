"""Self-contained evaluation metrics for MHQA experiments.

Replaces the baseline/MoreDocsSameLen dependency. All functions use stdlib
only (re, string, collections) to match baseline behavior exactly.
"""
import re
import string
import collections
from typing import TypedDict


class EvalResult(TypedDict):
    total: int
    correct: int
    accuracy: float
    mean_f1: float | None
    fallback_count: int
    skipped_count: int


def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        regex = re.compile(r"\b(a|an|the)\b", re.UNICODE)
        return re.sub(regex, " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_exact(a_gold: str, a_pred: str) -> int:
    return int(normalize_answer(a_gold) == normalize_answer(a_pred))


def compute_contains(a_gold: str, a_pred: str) -> int:
    """1 iff the normalized gold string appears as a substring of the prediction.

    Useful for question forms that elicit sentence-form answers (e.g. 2Wiki
    comparison) where EM under-counts content-correct responses like
    "Akbank was established first".
    """
    gold = normalize_answer(a_gold)
    if not gold:
        return 0
    return int(gold in normalize_answer(a_pred))


def compute_exact_option(predicted_idx: int | None, gold_idx: int) -> int:
    if predicted_idx is None:
        return 0
    return int(predicted_idx == gold_idx)


def extract_answer_content(raw: str, is_gold: bool = False) -> str:
    """Extract answer content from a string.

    For gold answers (is_gold=True), returns as-is.
    For model answers (is_gold=False), handles embedded dict-like strings
    such as "{'answer_content': 'Paris'}" by extracting the value.
    """
    if is_gold or not raw:
        return raw

    match = re.search(
        r"""['"]answer_content['"]:\s*['"](.+?)['"]""", raw
    )
    if match:
        return match.group(1)

    # Handle truncated output where closing quote is missing
    trunc = re.search(r"""['"]answer_content['"]:\s*['"](.+)$""", raw)
    if trunc:
        return trunc.group(1)

    return raw


def extract_last_line_answer(model_output: str) -> str | None:
    """Extract answer from model output, finding the last 'Answer:' line.

    For reasoning models (e.g., DeepSeek-R1), the first 'Answer:' may be
    part of chain-of-thought — we want the final one.
    """
    if not model_output:
        return None

    all_matches = list(re.finditer(r'[Aa]nswer:\s*([^\n]+)', model_output))
    if all_matches:
        return all_matches[-1].group(1).strip()

    return None


def parse_answer_to_index(
    answer_str: str, options: list[str]
) -> int | None:
    """Parse extracted answer string to a 0-based option index.

    Supports: "[N] option text", "1", "[1]", "option text".
    """
    if not answer_str:
        return None

    answer_str = answer_str.strip()

    # Pattern 1: "[N] option text"
    pattern1 = re.match(r'\[(\d+)\]\s*(.*)', answer_str)
    if pattern1:
        idx = int(pattern1.group(1)) - 1
        if 0 <= idx < len(options):
            text = pattern1.group(2).strip()
            if text and len(text) > 3:
                text_lower = text.lower()
                expected = options[idx].lower()
                if text_lower in expected or expected in text_lower:
                    return idx
                opt_words = set(w for w in text_lower.split() if len(w) > 2)
                exp_words = set(w for w in expected.split() if len(w) > 2)
                if opt_words and exp_words and len(
                    opt_words & exp_words
                ) >= min(2, len(opt_words)):
                    return idx
            return idx

    # Pattern 2: bare number "1", "[1]", "(1)"
    num_match = re.search(r'[\[\(]?(\d+)[\]\)]?', answer_str)
    if num_match:
        idx = int(num_match.group(1)) - 1
        if 0 <= idx < len(options):
            return idx

    # Pattern 3: text matching
    answer_lower = answer_str.lower().strip()
    for i, option in enumerate(options):
        option_lower = option.lower().strip()
        if option_lower == answer_lower:
            return i
        if answer_lower in option_lower or option_lower in answer_lower:
            overlap = min(len(answer_lower), len(option_lower))
            if overlap > len(answer_lower) * 0.8 or overlap > len(
                option_lower
            ) * 0.8:
                return i

    return None


def get_tokens(s: str) -> list[str]:
    if not s:
        return []
    return normalize_answer(s).split()


def compute_f1(a_gold: str, a_pred: str) -> float:
    gold_toks = get_tokens(a_gold)
    pred_toks = get_tokens(a_pred)
    common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
    num_same = sum(common.values())
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return int(gold_toks == pred_toks)
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(pred_toks)
    recall = 1.0 * num_same / len(gold_toks)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

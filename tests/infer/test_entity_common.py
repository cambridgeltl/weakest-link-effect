"""Unit tests for src/infer/entity/common.py.

These tests pin the behavior of document assembly, answer extraction,
and result record construction. They are written BEFORE common.py exists
so that the first run fails with ImportError — classic TDD.

Each test loads a real bank entry from dataset/processed_musique_bank/
and asserts that common.py produces the same documents/positions as
the golden fixture (extracted from a known-good result file).
"""
import copy
import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = PROJECT_ROOT / "tests" / "infer" / "fixtures"
BANK_FILE = PROJECT_ROOT / "dataset" / "processed_musique_bank" / "musique_bank_18docs.jsonl"


@pytest.fixture(scope="module")
def bank_entries():
    """Load first 10 entries from the MuSiQue 18-doc bank."""
    entries = []
    with open(BANK_FILE) as f:
        for i, line in enumerate(f):
            if i >= 10:
                break
            entries.append(json.loads(line))
    return entries


@pytest.fixture(scope="module")
def spread_golden():
    """Load the 5 golden records for spread beginning dist=1 na."""
    records = []
    with open(FIXTURES / "musique_spread_beginning_dist1_na.jsonl") as f:
        for line in f:
            records.append(json.loads(line))
    return records


@pytest.fixture(scope="module")
def cross_golden():
    """Load the 5 golden records for cross b-m idx=0 na."""
    records = []
    with open(FIXTURES / "musique_cross_b_m_idx0_na.jsonl") as f:
        for line in f:
            records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# BUCKET_CONFIG
# ---------------------------------------------------------------------------

def test_bucket_config_matches_18doc_layout():
    """18 slots split into 3 buckets of 6 each."""
    from src.infer.entity.common import BUCKET_CONFIG

    assert set(BUCKET_CONFIG.keys()) == {"beginning", "midsection", "tail"}
    assert BUCKET_CONFIG["beginning"]["slots"] == list(range(0, 6))
    assert BUCKET_CONFIG["midsection"]["slots"] == list(range(6, 12))
    assert BUCKET_CONFIG["tail"]["slots"] == list(range(12, 18))
    assert BUCKET_CONFIG["beginning"]["label"] == "b"
    assert BUCKET_CONFIG["midsection"]["label"] == "m"
    assert BUCKET_CONFIG["tail"]["label"] == "t"


def test_bucket_pairs_are_ordered_combinations():
    from src.infer.entity.common import BUCKET_PAIRS

    assert BUCKET_PAIRS == [
        ("beginning", "midsection"),
        ("beginning", "tail"),
        ("midsection", "tail"),
    ]


# ---------------------------------------------------------------------------
# assemble_documents_spread
# ---------------------------------------------------------------------------

def test_assemble_spread_beginning_dist1(bank_entries):
    """Gold docs at positions [0, 1] when bucket=beginning, distance=1."""
    from src.infer.entity.common import assemble_documents_spread

    docs, gold_positions = assemble_documents_spread(
        bank_entries[0], "beginning", 1
    )
    assert len(docs) == 18
    assert gold_positions == [0, 1]
    assert docs[0]["isgold"] is True
    assert docs[1]["isgold"] is True
    for i in range(2, 18):
        assert docs[i]["isgold"] is False


def test_assemble_spread_midsection_dist2(bank_entries):
    """Gold docs at positions [6, 8] when bucket=midsection, distance=2."""
    from src.infer.entity.common import assemble_documents_spread

    docs, gold_positions = assemble_documents_spread(
        bank_entries[0], "midsection", 2
    )
    assert gold_positions == [6, 8]
    assert docs[6]["isgold"] is True
    assert docs[8]["isgold"] is True
    assert docs[7]["isgold"] is False


def test_assemble_spread_preserves_gold_content(bank_entries):
    """The gold docs placed in positions must have the same content as entry['gold_docs']."""
    from src.infer.entity.common import assemble_documents_spread

    entry = bank_entries[0]
    docs, gold_positions = assemble_documents_spread(entry, "beginning", 1)

    # Gold docs should contain the same titles as the original gold_docs
    gold_titles = {d["title"] for d in entry["gold_docs"]}
    placed_gold_titles = {docs[p]["title"] for p in gold_positions}
    assert gold_titles == placed_gold_titles


def test_assemble_spread_matches_golden(bank_entries, spread_golden):
    """For the first golden record, new assembly must match the stored ctxs field.

    The golden fixture was produced by the OLD code, so matching it proves
    the new common.py preserves byte-identical document placement.
    """
    from src.infer.entity.common import assemble_documents_spread

    # Find the bank entry that matches the first golden record by question_id
    golden_0 = spread_golden[0]
    entry = next(e for e in bank_entries if e["question_id"] == golden_0["question_id"])

    docs, gold_positions = assemble_documents_spread(entry, "beginning", 1)

    # Golden must have ctxs field (only first 5 records do)
    assert golden_0.get("ctxs") is not None, "golden must carry ctxs for first record"
    golden_ctxs = golden_0["ctxs"]
    assert len(docs) == len(golden_ctxs)

    # Compare doc titles and isgold flags position-by-position
    for i, (new_doc, gold_doc) in enumerate(zip(docs, golden_ctxs)):
        assert new_doc["title"] == gold_doc["title"], f"position {i} title mismatch"
        assert new_doc["isgold"] == gold_doc["isgold"], f"position {i} isgold mismatch"
        assert new_doc["id"] == gold_doc["id"], f"position {i} id mismatch"

    assert gold_positions == golden_0["gold_positions"]


# ---------------------------------------------------------------------------
# assemble_documents_cross
# ---------------------------------------------------------------------------

def test_assemble_cross_b_m_idx0(bank_entries):
    """Cross beginning-midsection at idx=0 places gold at [0, 6]."""
    from src.infer.entity.common import assemble_documents_cross

    docs, gold_positions = assemble_documents_cross(
        bank_entries[0], ("beginning", "midsection"), 0
    )
    assert gold_positions == [0, 6]
    assert docs[0]["isgold"] is True
    assert docs[6]["isgold"] is True


def test_assemble_cross_b_t_idx2(bank_entries):
    """Cross beginning-tail at idx=2 places gold at [2, 14]."""
    from src.infer.entity.common import assemble_documents_cross

    docs, gold_positions = assemble_documents_cross(
        bank_entries[0], ("beginning", "tail"), 2
    )
    assert gold_positions == [2, 14]
    assert docs[2]["isgold"] is True
    assert docs[14]["isgold"] is True


def test_assemble_cross_matches_golden(bank_entries, cross_golden):
    """Cross assembly matches the golden fixture's ctxs field."""
    from src.infer.entity.common import assemble_documents_cross

    golden_0 = cross_golden[0]
    entry = next(e for e in bank_entries if e["question_id"] == golden_0["question_id"])

    docs, gold_positions = assemble_documents_cross(
        entry, ("beginning", "midsection"), 0
    )

    assert golden_0.get("ctxs") is not None
    golden_ctxs = golden_0["ctxs"]
    assert len(docs) == len(golden_ctxs)

    for i, (new_doc, gold_doc) in enumerate(zip(docs, golden_ctxs)):
        assert new_doc["title"] == gold_doc["title"], f"position {i} title mismatch"
        assert new_doc["isgold"] == gold_doc["isgold"], f"position {i} isgold mismatch"

    assert gold_positions == golden_0["gold_positions"]


# ---------------------------------------------------------------------------
# extract_answer_from_response
# ---------------------------------------------------------------------------

def test_extract_answer_clean_json():
    from src.infer.entity.common import extract_answer_from_response

    raw = '{"is_answerable": true, "answer_content": "Miller County"}'
    result = extract_answer_from_response(raw)
    assert result["is_answerable"] is True
    assert result["answer_content"] == "Miller County"


def test_extract_answer_unanswerable():
    from src.infer.entity.common import extract_answer_from_response

    raw = '{"is_answerable": false, "answer_content": "unknown"}'
    result = extract_answer_from_response(raw)
    assert result["is_answerable"] is False


def test_extract_answer_with_prefix():
    from src.infer.entity.common import extract_answer_from_response

    raw = 'Here is my answer:\n{"is_answerable": true, "answer_content": "Paris"}'
    result = extract_answer_from_response(raw)
    assert result["answer_content"] == "Paris"


def test_extract_answer_none_input():
    from src.infer.entity.common import extract_answer_from_response

    result = extract_answer_from_response(None)
    # Should not crash — returns default dict
    assert "is_answerable" in result
    assert "answer_content" in result


def test_extract_answer_matches_golden(spread_golden):
    """For each golden record, re-extracting from response_content must yield the stored model_answer."""
    from src.infer.entity.common import extract_answer_from_response

    for rec in spread_golden:
        response_text = rec.get("response_content", "")
        if not response_text:
            continue
        extracted = extract_answer_from_response(response_text)
        assert extracted["answer_content"] == rec["model_answer"], (
            f"q_id={rec['question_id']}: "
            f"extracted={extracted['answer_content']!r} stored={rec['model_answer']!r}"
        )


# ---------------------------------------------------------------------------
# compute_exact (new — uses src/evaluate/metrics.py, not baseline)
# ---------------------------------------------------------------------------

def test_compute_exact_uses_internal_metrics():
    """Verify common.py imports from src.evaluate.metrics, not baseline."""
    from src.infer.entity import common

    # Grab the compute_exact symbol from the module
    ce = common.compute_exact
    assert ce is not None, "compute_exact must be available in common.py"

    # Same normalization as golden evaluation
    assert ce("Miller County", "Miller County") == 1
    assert ce("Miller County", "miller county") == 1  # case-insensitive
    assert ce("Miller County", "Miller Co.") == 0  # punctuation differs
    assert ce("Miller County", "Paris") == 0


def test_compute_exact_matches_golden_correct_field(spread_golden):
    """For each golden record, re-computing 'correct' from gold_answer + model_answer
    must match the stored correct field."""
    from src.infer.entity.common import compute_exact

    for rec in spread_golden:
        if rec.get("model_answer") is None or rec.get("gold_answer") is None:
            continue
        recomputed = bool(compute_exact(rec["gold_answer"], rec["model_answer"]))
        assert recomputed == rec["correct"], (
            f"q_id={rec['question_id']}: "
            f"recomputed={recomputed} stored={rec['correct']}"
        )

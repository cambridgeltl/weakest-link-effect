"""Unit tests for src/infer/event/common.py.

These tests pin behavior of NeoQA inference primitives:
- seeded_shuffle (already verified reproducible against production)
- assemble_documents (places golds at given positions, fills with distractors)
- compute_unmatched_positions (mirrors gold positions into another bucket)
- get_spread_mode_entries / get_cross_mode_entries
- result schema construction

Tests use real NeoQA bank entries and golden fixtures captured from
production results as the oracle.
"""
import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = PROJECT_ROOT / "tests" / "infer" / "fixtures"
NEOQA_BANK = PROJECT_ROOT / "dataset" / "processed_neoqa_bank" / "neoqa_bank_18docs.jsonl"


@pytest.fixture(scope="module")
def neoqa_bank():
    entries = []
    with open(NEOQA_BANK) as f:
        for i, line in enumerate(f):
            if i >= 10:
                break
            entries.append(json.loads(line))
    return entries


@pytest.fixture(scope="module")
def golden_spread_na():
    with open(FIXTURES / "neoqa_spread_beginning_dist1_na.jsonl") as f:
        return [json.loads(line) for line in f]


@pytest.fixture(scope="module")
def golden_spread_matched():
    with open(FIXTURES / "neoqa_spread_beginning_dist1_matched.jsonl") as f:
        return [json.loads(line) for line in f]


@pytest.fixture(scope="module")
def golden_cross_na():
    with open(FIXTURES / "neoqa_cross_b_m_idx0_na.jsonl") as f:
        return [json.loads(line) for line in f]


@pytest.fixture(scope="module")
def golden_gold_only():
    with open(FIXTURES / "neoqa_gold_only.jsonl") as f:
        return [json.loads(line) for line in f]


@pytest.fixture(scope="module")
def golden_no_doc():
    with open(FIXTURES / "neoqa_no_doc.jsonl") as f:
        return [json.loads(line) for line in f]


# ---------------------------------------------------------------------------
# BUCKET_CONFIG
# ---------------------------------------------------------------------------

def test_bucket_config_18_doc_layout():
    from src.infer.event.common import BUCKET_CONFIG

    assert set(BUCKET_CONFIG.keys()) == {"beginning", "midsection", "tail"}
    assert BUCKET_CONFIG["beginning"]["base"] == 0
    assert BUCKET_CONFIG["midsection"]["base"] == 6
    assert BUCKET_CONFIG["tail"]["base"] == 12
    assert BUCKET_CONFIG["beginning"]["label"] == "b"
    assert BUCKET_CONFIG["midsection"]["label"] == "m"
    assert BUCKET_CONFIG["tail"]["label"] == "t"


# ---------------------------------------------------------------------------
# seeded_shuffle (reproducibility verified in test_coverage_expanded.py)
# ---------------------------------------------------------------------------

def test_seeded_shuffle_in_event_common():
    from src.infer.event.common import seeded_shuffle

    items = list("abcdefg")
    s1 = seeded_shuffle(items.copy(), "qid_xyz", 42)
    s2 = seeded_shuffle(items.copy(), "qid_xyz", 42)
    assert s1 == s2


def test_seeded_shuffle_matches_production_options(neoqa_bank, golden_spread_na):
    """Reproducing production options verifies seeded_shuffle is unchanged."""
    from src.infer.event.common import seeded_shuffle

    for prod_rec in golden_spread_na:
        bank_entry = neoqa_bank[prod_rec["idx"]]
        raw_options = bank_entry["options"]
        question_id = bank_entry["question_id"]
        reproduced = seeded_shuffle(list(raw_options), question_id, 42)
        assert reproduced == prod_rec["options"]


# ---------------------------------------------------------------------------
# assemble_documents
# ---------------------------------------------------------------------------

def test_assemble_documents_places_golds(neoqa_bank):
    from src.infer.event.common import assemble_documents

    entry = neoqa_bank[0]
    docs = assemble_documents(entry, [0, 1])
    assert len(docs) == 18
    assert docs[0]["isgold"] is True
    assert docs[1]["isgold"] is True
    for i in range(2, 18):
        assert docs[i].get("isgold", False) is False


def test_assemble_documents_arbitrary_positions(neoqa_bank):
    from src.infer.event.common import assemble_documents

    entry = neoqa_bank[0]
    # Cross-bucket positions
    docs = assemble_documents(entry, [3, 14])
    assert docs[3]["isgold"] is True
    assert docs[14]["isgold"] is True
    assert docs[0].get("isgold", False) is False
    assert docs[6].get("isgold", False) is False


def test_assemble_documents_doesnt_mutate_bank(neoqa_bank):
    """Bank entries are shared across experiments — must not mutate."""
    from src.infer.event.common import assemble_documents
    import copy

    entry = neoqa_bank[0]
    snapshot = copy.deepcopy(entry)
    _ = assemble_documents(entry, [5, 11])
    assert entry == snapshot


# ---------------------------------------------------------------------------
# compute_unmatched_positions (spread mode)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("source_bucket,distance,target_bucket,expected", [
    # gold at [base, base+distance], mirrored to target bucket's [0, distance]
    ("beginning", 1, "midsection", [6, 7]),
    ("beginning", 3, "tail", [12, 15]),
    ("midsection", 2, "beginning", [0, 2]),
    ("midsection", 5, "tail", [12, 17]),
    ("tail", 1, "beginning", [0, 1]),
    ("tail", 4, "midsection", [6, 10]),
])
def test_compute_unmatched_positions(neoqa_bank, source_bucket, distance, target_bucket, expected):
    from src.infer.event.common import (
        BUCKET_CONFIG,
        compute_unmatched_positions,
    )

    template = neoqa_bank[0]["context_template"]
    base = BUCKET_CONFIG[source_bucket]["base"]
    gold_positions = [base, base + distance]
    result = compute_unmatched_positions(template, gold_positions, target_bucket)
    assert result == expected


# ---------------------------------------------------------------------------
# Mode entries: spread
# ---------------------------------------------------------------------------

def test_get_spread_mode_entries_na():
    from src.infer.event.common import get_spread_mode_entries

    entries = get_spread_mode_entries("beginning", 1, ["na"])
    assert len(entries) == 1
    assert entries[0]["mode"] == "na"
    assert entries[0]["label"] == "na"
    assert entries[0]["attention_positions"] == []


def test_get_spread_mode_entries_matched():
    from src.infer.event.common import get_spread_mode_entries

    entries = get_spread_mode_entries("beginning", 2, ["matched"])
    assert len(entries) == 1
    assert entries[0]["mode"] == "matched"
    assert entries[0]["attention_positions"] == [0, 2]


def test_get_spread_mode_entries_unmatched_two_variants():
    """Spread unmatched produces 2 variants — one for each other bucket."""
    from src.infer.event.common import get_spread_mode_entries

    entries = get_spread_mode_entries("beginning", 1, ["unmatched"])
    assert len(entries) == 2
    targets = {e["unmatched_bucket"] for e in entries}
    assert targets == {"midsection", "tail"}


def test_get_spread_mode_entries_all_modes():
    from src.infer.event.common import get_spread_mode_entries

    entries = get_spread_mode_entries("midsection", 3, ["na", "matched", "unmatched"])
    # 1 na + 1 matched + 2 unmatched = 4
    assert len(entries) == 4


# ---------------------------------------------------------------------------
# Mode entries: cross
# ---------------------------------------------------------------------------

def test_get_cross_mode_entries_na():
    from src.infer.event.common import get_cross_mode_entries

    entries = get_cross_mode_entries(("beginning", "midsection"), 0, ["na"], seed=42)
    assert len(entries) == 1
    assert entries[0]["mode"] == "na"
    assert entries[0]["attention_positions"] == []


def test_get_cross_mode_entries_matched():
    from src.infer.event.common import get_cross_mode_entries

    entries = get_cross_mode_entries(("beginning", "midsection"), 0, ["matched"], seed=42)
    assert len(entries) == 1
    assert entries[0]["mode"] == "matched"
    assert entries[0]["attention_positions"] == [0, 6]


def test_get_cross_mode_entries_unmatched_three_variants():
    """Cross unmatched produces exactly 3 variants: gold1 mirror, gold2 mirror, random."""
    from src.infer.event.common import get_cross_mode_entries

    entries = get_cross_mode_entries(
        ("beginning", "midsection"), 0, ["unmatched"], seed=42
    )
    assert len(entries) == 3
    labels = [e["label"] for e in entries]
    assert any("gold1" in lbl for lbl in labels)
    assert any("gold2" in lbl for lbl in labels)
    assert any("random" in lbl for lbl in labels)


def test_cross_random_positions_sorted():
    """NeoQA cross random uses sorted(rng.sample(...)) — positions must be ascending."""
    from src.infer.event.common import get_cross_mode_entries

    entries = get_cross_mode_entries(
        ("beginning", "midsection"), 0, ["unmatched"], seed=42
    )
    random_entry = next(e for e in entries if "random" in e["label"])
    positions = random_entry["attention_positions"]
    assert positions == sorted(positions), (
        f"NeoQA random positions must be sorted, got {positions}"
    )


# ---------------------------------------------------------------------------
# Answer extraction (NeoQA index-based, not text)
# ---------------------------------------------------------------------------

def test_extract_answer_index_simple():
    from src.infer.event.common import extract_answer_index

    options = ["foo", "bar", "baz"]
    # The answer extractor returns the 0-based index
    idx = extract_answer_index("Answer: 1\nThis is bar.", options)
    # Could be 0 (1-indexed → 0 zero-indexed) — must match what production does
    assert idx is not None


def test_extract_answer_matches_production(golden_spread_na):
    """For each golden record, re-running extract_answer_index on model_response
    must yield the stored predicted_answer_idx."""
    from src.infer.event.common import extract_answer_index

    for rec in golden_spread_na:
        if rec["model_response"] and rec["parse_success"]:
            re_extracted = extract_answer_index(rec["model_response"], rec["options"])
            assert re_extracted == rec["predicted_answer_idx"], (
                f"idx={rec['idx']}: re-extracted={re_extracted}, stored={rec['predicted_answer_idx']}"
            )


# ---------------------------------------------------------------------------
# Result record schemas
# ---------------------------------------------------------------------------

def test_build_inference_record_has_required_fields():
    from src.infer.event.common import build_inference_record

    record = build_inference_record(
        idx=0,
        question="Q?",
        options=["a", "b", "c"],
        gold_answer_idx=1,
        model="M",
        temperature=0.0,
        top_p=1.0,
        mode="na",
        gold_positions=[0, 1],
        attention_positions=[],
        attention_to="na",
        bucket_label="b",
        bucket_name="beginning",
        distance=1,
        num_documents=18,
        model_response="...",
        reasoning_content="",
        predicted_answer_idx=2,
        extracted_answer="3",
        parse_success=True,
        local_index=None,
    )
    # Must include all the fields the production records have
    expected_fields = {
        "idx", "question", "options", "gold_answer_idx", "model",
        "model_temperature", "model_top_p", "mode", "gold_positions",
        "gold_positions_1b", "attention_positions", "attention_positions_1b",
        "attention_to", "bucket_label", "bucket_name", "distance",
        "num_documents", "model_response", "reasoning_content",
        "predicted_answer_idx", "extracted_answer", "parse_success",
        "response_length", "reasoning_length", "total_length", "correct",
    }
    assert expected_fields.issubset(set(record.keys()))
    # correct = (predicted_answer_idx == gold_answer_idx)
    assert record["correct"] == (record["predicted_answer_idx"] == record["gold_answer_idx"])
    # 1-based positions
    assert record["gold_positions_1b"] == [p + 1 for p in record["gold_positions"]]


def test_build_inference_record_correct_is_true_when_indices_match():
    from src.infer.event.common import build_inference_record

    record = build_inference_record(
        idx=0, question="Q", options=["a"], gold_answer_idx=1,
        model="M", temperature=0.0, top_p=1.0, mode="na",
        gold_positions=[0, 1], attention_positions=[], attention_to="na",
        bucket_label="b", bucket_name="beginning", distance=1, num_documents=18,
        model_response="", reasoning_content="",
        predicted_answer_idx=1, extracted_answer="2", parse_success=True,
        local_index=None,
    )
    assert record["correct"] is True


def test_build_ablation_record_schema(golden_gold_only):
    """Ablation records have a different (simpler) schema — no bucket/mode fields."""
    from src.infer.event.common import build_ablation_record

    rec = build_ablation_record(
        idx=0, question="Q", options=["a", "b"], gold_answer_idx=1,
        model="M", temperature=0.0, top_p=1.0,
        model_response="", reasoning_content="",
        predicted_answer_idx=1, extracted_answer="2", parse_success=True,
        experiment_type="gold_only_oracle",
    )
    expected = {
        "idx", "question", "options", "gold_answer_idx", "model",
        "model_temperature", "model_top_p", "model_response",
        "reasoning_content", "predicted_answer_idx", "extracted_answer",
        "parse_success", "response_length", "reasoning_length",
        "total_length", "correct", "experiment_type",
    }
    assert expected.issubset(set(rec.keys()))
    # Must NOT have spread/cross fields
    for absent in ["mode", "gold_positions", "attention_positions", "bucket_label"]:
        assert absent not in rec


def test_build_inference_record_matches_golden(golden_spread_na, neoqa_bank):
    """Build a record using the same inputs as a golden record and verify all
    deterministic fields match."""
    from src.infer.event.common import build_inference_record, seeded_shuffle

    for golden in golden_spread_na:
        bank_entry = neoqa_bank[golden["idx"]]
        # Reproduce the shuffled options (same as production)
        shuffled = seeded_shuffle(
            list(bank_entry["options"]), bank_entry["question_id"], 42
        )
        gold_answer = bank_entry["answers"][0]
        try:
            gold_answer_idx = shuffled.index(gold_answer)
        except ValueError:
            gold_answer_idx = bank_entry.get("gold_answer_idx", 0)

        record = build_inference_record(
            idx=golden["idx"],
            question=golden["question"],
            options=shuffled,
            gold_answer_idx=gold_answer_idx,
            model=golden["model"],
            temperature=golden["model_temperature"],
            top_p=golden["model_top_p"],
            mode=golden["mode"],
            gold_positions=golden["gold_positions"],
            attention_positions=golden["attention_positions"],
            attention_to=golden["attention_to"],
            bucket_label=golden["bucket_label"],
            bucket_name=golden["bucket_name"],
            distance=golden["distance"],
            num_documents=golden["num_documents"],
            model_response=golden["model_response"],
            reasoning_content=golden["reasoning_content"],
            predicted_answer_idx=golden["predicted_answer_idx"],
            extracted_answer=golden["extracted_answer"],
            parse_success=golden["parse_success"],
            local_index=None,
        )

        # All fields except size metrics must match exactly
        for field in [
            "idx", "question", "options", "gold_answer_idx",
            "mode", "gold_positions", "gold_positions_1b",
            "attention_positions", "attention_positions_1b", "attention_to",
            "bucket_label", "bucket_name", "distance", "num_documents",
            "predicted_answer_idx", "correct",
        ]:
            assert record[field] == golden[field], (
                f"idx={golden['idx']} field {field!r}: "
                f"new={record[field]!r} golden={golden[field]!r}"
            )

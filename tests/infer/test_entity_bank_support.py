"""Lock in the bank-file support matrix for src/infer/entity/.

| Bank                | spread | cross | gold_only | no_doc |
|---------------------|--------|-------|-----------|--------|
| MuSiQue 2-hop       |   ✅   |  ✅   |    ✅     |   ✅   |
| MuSiQue 3-hop       |   ❌   |  ❌   |    ✅     |   ✅   |  (spread/cross have only 2 gold slots)
| MuSiQue 4-hop       |   ❌   |  ❌   |    ✅     |   ✅   |
| 2Wiki compositional |   ✅   |  ✅   |    ✅     |   ✅   |
| 2Wiki inference     |   ✅   |  ✅   |    ✅     |   ✅   |

The ❌ cells are INTENTIONAL — multihop placement experiments use the
dedicated CLI `src/infer/entity/run_placement.py` (+ `placement.py`), which
supports 3/4 gold docs with index-level configs like b0b1b2, b0b1m2.
Spread/cross hardcode 2 gold positions, so they intentionally reject
multihop banks.

These tests lock that behavior in so future refactors don't silently
start/stop accepting multihop banks for spread/cross.
"""
import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BANKS = {
    "musique_2hop":      PROJECT_ROOT / "dataset" / "processed_musique_bank" / "musique_bank_18docs.jsonl",
    "musique_3hop":      PROJECT_ROOT / "dataset" / "processed_musique_bank" / "musique_bank_3hop_ordered_18docs.jsonl",
    "musique_4hop":      PROJECT_ROOT / "dataset" / "processed_musique_bank" / "musique_bank_4hop_ordered_18docs.jsonl",
    "2wiki_composition": PROJECT_ROOT / "dataset" / "processed_2wiki_bank" / "2wiki_bank_compositional_18docs.jsonl",
    "2wiki_inference":   PROJECT_ROOT / "dataset" / "processed_2wiki_bank" / "2wiki_bank_inference_18docs.jsonl",
}


def _load_first_entry(bank_name: str):
    path = BANKS[bank_name]
    if not path.exists():
        pytest.skip(f"bank not present: {path}")
    with open(path) as f:
        return json.loads(f.readline())


# ===========================================================================
# Positive: 2Wiki banks work just like MuSiQue 2-hop
# ===========================================================================

@pytest.mark.parametrize("bank", ["2wiki_composition", "2wiki_inference"])
def test_2wiki_spread_works(bank):
    from src.infer.entity.common import assemble_documents_spread

    entry = _load_first_entry(bank)
    docs, positions = assemble_documents_spread(entry, "beginning", 1)
    assert len(docs) == 18
    assert positions == [0, 1]
    assert docs[0]["isgold"] is True
    assert docs[1]["isgold"] is True


@pytest.mark.parametrize("bank", ["2wiki_composition", "2wiki_inference"])
def test_2wiki_cross_works(bank):
    from src.infer.entity.common import assemble_documents_cross

    entry = _load_first_entry(bank)
    docs, positions = assemble_documents_cross(entry, ("beginning", "midsection"), 0)
    assert len(docs) == 18
    assert positions == [0, 6]
    assert docs[0]["isgold"] is True
    assert docs[6]["isgold"] is True


@pytest.mark.parametrize("bank", ["2wiki_composition", "2wiki_inference"])
def test_2wiki_gold_only_works(bank):
    from src.infer.entity.common import gold_only_docs

    entry = _load_first_entry(bank)
    docs, positions = gold_only_docs(entry)
    assert len(docs) == 2  # 2Wiki banks have 2 gold docs
    assert all(d["isgold"] is True for d in docs)


@pytest.mark.parametrize("bank", ["2wiki_composition", "2wiki_inference"])
def test_2wiki_no_doc_works(bank):
    from src.infer.entity.common import no_docs

    entry = _load_first_entry(bank)
    docs, positions = no_docs(entry)
    assert docs == []


@pytest.mark.parametrize("bank", ["2wiki_composition", "2wiki_inference"])
def test_2wiki_prompt_builds_end_to_end(bank):
    """Full pipeline: assemble + build prompt → valid prompt string."""
    from src.infer.entity.common import (
        assemble_documents_spread,
        build_musique_prompt,
    )

    entry = _load_first_entry(bank)
    docs, _ = assemble_documents_spread(entry, "beginning", 1)
    prompt = build_musique_prompt(entry["question"], docs, prompt_id=0)
    assert entry["question"] in prompt
    # 18 documents enumerated
    assert "Document 1:" in prompt
    assert "Document 18:" in prompt
    assert "Document 19:" not in prompt


# ===========================================================================
# Negative: MuSiQue 3-hop/4-hop spread/cross fail fast (expected behavior)
# ===========================================================================

@pytest.mark.parametrize("bank", ["musique_3hop", "musique_4hop"])
def test_multihop_spread_raises(bank):
    """Spread doesn't support >2 gold docs — multihop uses src/infer/entity/run_placement.py instead."""
    from src.infer.entity.common import assemble_documents_spread

    entry = _load_first_entry(bank)
    with pytest.raises(ValueError):
        assemble_documents_spread(entry, "beginning", 1)


@pytest.mark.parametrize("bank", ["musique_3hop", "musique_4hop"])
def test_multihop_cross_raises(bank):
    """Cross doesn't support >2 gold docs — multihop uses src/infer/entity/run_placement.py instead."""
    from src.infer.entity.common import assemble_documents_cross

    entry = _load_first_entry(bank)
    with pytest.raises(ValueError):
        assemble_documents_cross(entry, ("beginning", "midsection"), 0)


# ===========================================================================
# Positive: multihop ablations work (no position assumptions)
# ===========================================================================

def test_musique_3hop_gold_only_returns_3_docs():
    from src.infer.entity.common import gold_only_docs

    entry = _load_first_entry("musique_3hop")
    docs, positions = gold_only_docs(entry)
    assert len(docs) == 3
    assert positions == [0, 1, 2]
    assert all(d["isgold"] for d in docs)


def test_musique_4hop_gold_only_returns_4_docs():
    from src.infer.entity.common import gold_only_docs

    entry = _load_first_entry("musique_4hop")
    docs, positions = gold_only_docs(entry)
    assert len(docs) == 4
    assert positions == [0, 1, 2, 3]
    assert all(d["isgold"] for d in docs)


@pytest.mark.parametrize("bank", ["musique_3hop", "musique_4hop"])
def test_multihop_no_doc_works(bank):
    from src.infer.entity.common import no_docs

    entry = _load_first_entry(bank)
    docs, _ = no_docs(entry)
    assert docs == []


@pytest.mark.parametrize("bank", ["musique_3hop", "musique_4hop"])
def test_multihop_gold_only_prompt_has_all_docs(bank):
    """Full pipeline: gold_only assembly → prompt has 3/4 Document blocks."""
    from src.infer.entity.common import build_musique_prompt, gold_only_docs

    entry = _load_first_entry(bank)
    docs, _ = gold_only_docs(entry)
    prompt = build_musique_prompt(entry["question"], docs, prompt_id=0)
    n_expected = len(docs)  # 3 or 4
    for i in range(1, n_expected + 1):
        assert f"Document {i}:" in prompt
    assert f"Document {n_expected + 1}:" not in prompt

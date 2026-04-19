"""End-to-end FakeLLM test for src/infer/entity/run_placement.py.

Runs the CLI's `run(args)` in-process with a fake `call_llm_api` that replays
stored `response_content` from existing production result files. Verifies
that the output JSONL files — after sorting by question_id to normalize the
thread-completion order difference (new uses num_threads=1, production used
num_threads=15) — are byte-identical to production on the deterministic
fields, which is the same contract as the diff helper.

This exercises pieces that `test_placement_golden_replay.py` doesn't touch:
  - argparse → `get_shifts` → filename construction
  - ThreadPoolExecutor loop, resume logic
  - write/flush/reopen cycle

Deterministic: no network, no GPU, no model. Skips gracefully if the
production result directory is absent (e.g. shallow checkout).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.infer.entity import run_placement  # noqa: E402
from src.infer.entity.common import load_bank  # noqa: E402
from src.infer.entity.placement import get_placement_config, get_shifts  # noqa: E402


BANK_3HOP = PROJECT_ROOT / "dataset/processed_musique_bank/musique_bank_3hop_ordered_18docs.jsonl"
BANK_4HOP = PROJECT_ROOT / "dataset/processed_musique_bank/musique_bank_4hop_ordered_18docs.jsonl"
PROD_ROOT = PROJECT_ROOT / "results/musique/multihop/placement"
MODEL_SHORT = "Qwen2.5-7B-Instruct"
MODEL_FULL = "Qwen/Qwen2.5-7B-Instruct"

# (num_hops, config_name, label, modes)
# Keep the matrix small but covering every *kind* of placement: shifting window,
# one-bad-apple, topology, 3hop + 4hop.
TEST_MATRIX = [
    (3, "all_beginning", ["b0b1b2", "b1b2b3", "b2b3b4", "b3b4b5"]),
    (3, "2B_1M", ["b0b1m2"]),
    (3, "topology_T", ["t0t2t4"]),
    (3, "topology_last_sep_B", ["b0b1b5"]),
    (4, "all_midsection", ["m0m1m2m3", "m1m2m3m4", "m2m3m4m5"]),
    (4, "3B_1M", ["b0b1b2m3"]),
    (4, "topology_M", ["m0m2m4m5"]),
]

MODES = ["na", "matched", "unmatched"]


def _load_jsonl(path: Path) -> List[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _build_ordered_responses(
    bank_entries_prefix: List[dict], prod_records: List[dict]
) -> List[Tuple[str, str]]:
    """Build an in-order list of (response, reasoning) responses for the bank prefix.

    With num_threads=1, run_placement submits and completes examples in bank
    order, so we can use a simple iterator keyed by bank position — no need
    to reverse-engineer which question a given prompt is for.
    """
    prod_by_qid = {r["question_id"]: r for r in prod_records}
    ordered: List[Tuple[str, str]] = []
    for entry in bank_entries_prefix:
        prod = prod_by_qid[entry["question_id"]]
        ordered.append(
            (prod.get("response_content", "") or "", prod.get("reasoning", "") or "")
        )
    return ordered


def _make_iterator_fake_llm(ordered_responses: List[Tuple[str, str]]):
    """Closure that pops the next canned response off the iterator per call."""
    it = iter(ordered_responses)

    def _fake(prompt, api_base, model_name, **kwargs):
        return next(it)

    return _fake


DETERMINISTIC_KEYS = {
    "question_id", "question", "gold_answer", "model", "model_temperature",
    "model_top_p", "prompt_id", "enable_thinking", "num_documents",
    "num_gold_docs", "num_distractor_docs", "gold_positions_1b", "gold_indices",
    "config", "mode", "is_answerable_gt",
}


def _iter_cases():
    for num_hops, config_name, labels in TEST_MATRIX:
        for label in labels:
            for mode in MODES:
                yield num_hops, config_name, label, mode


@pytest.fixture(scope="module")
def bank_3hop_entries():
    if not BANK_3HOP.exists():
        pytest.skip(f"3hop bank missing: {BANK_3HOP}")
    return load_bank(BANK_3HOP)


@pytest.fixture(scope="module")
def bank_4hop_entries():
    if not BANK_4HOP.exists():
        pytest.skip(f"4hop bank missing: {BANK_4HOP}")
    return load_bank(BANK_4HOP)


@pytest.mark.parametrize("num_hops,config_name,label,mode", list(_iter_cases()))
def test_run_placement_fakellm_matches_production(
    num_hops, config_name, label, mode,
    bank_3hop_entries, bank_4hop_entries,
    tmp_path, monkeypatch,
):
    prod_file = (
        PROD_ROOT / f"{num_hops}hop" / MODEL_SHORT
        / f"{num_hops}hop_golds_{label}_{mode}.jsonl"
    )
    if not prod_file.exists():
        pytest.skip(f"no production reference: {prod_file}")

    prod_records = _load_jsonl(prod_file)
    if not prod_records:
        pytest.skip(f"empty production file: {prod_file}")

    bank_entries = bank_3hop_entries if num_hops == 3 else bank_4hop_entries
    # Cap to the first 10 bank entries for test speed. The byte-equivalence
    # guarantee is per-record, so 10 is plenty to catch structural bugs.
    SAMPLE_CAP = 10
    prod_qids = {r["question_id"] for r in prod_records}
    num_samples = 0
    for entry in bank_entries:
        if entry["question_id"] not in prod_qids:
            break
        num_samples += 1
        if num_samples >= SAMPLE_CAP:
            break
    # Restrict the prod-record comparison set to those same qids.
    capped_qids = {e["question_id"] for e in bank_entries[:num_samples]}
    prod_records = [r for r in prod_records if r["question_id"] in capped_qids]

    # run_placement iterates all shifts for `all_*` configs within one run()
    # call. Build an iterator that concatenates responses from every shift's
    # production file, in the same shift order run_placement uses, so the
    # fake LLM has enough canned items for the whole sweep.
    all_shift_responses: List[Tuple[str, str]] = []
    for shift in get_shifts(config_name, num_hops):
        shift_label, _ = get_placement_config(config_name, num_hops, shift)
        shift_prod_file = (
            PROD_ROOT / f"{num_hops}hop" / MODEL_SHORT
            / f"{num_hops}hop_golds_{shift_label}_{mode}.jsonl"
        )
        if not shift_prod_file.exists():
            pytest.skip(f"no production reference for shift: {shift_prod_file}")
        shift_prod_records = _load_jsonl(shift_prod_file)
        all_shift_responses.extend(
            _build_ordered_responses(bank_entries[:num_samples], shift_prod_records)
        )

    # Monkeypatch call_llm_api on the run_placement namespace (not common).
    # num_threads=1 below keeps the processing order deterministic so the
    # bank-position iterator aligns with process_one calls across all shifts.
    fake_call = _make_iterator_fake_llm(all_shift_responses)
    monkeypatch.setattr(run_placement, "call_llm_api", fake_call)

    out_dir = tmp_path / f"{num_hops}hop" / MODEL_SHORT
    bank_path = BANK_3HOP if num_hops == 3 else BANK_4HOP

    from argparse import Namespace
    args = Namespace(
        bank_file=str(bank_path),
        output_dir=str(out_dir),
        model=MODEL_SHORT,
        api_url="http://fake",
        num_hops=num_hops,
        config_name=config_name,
        modes=mode,  # run ONLY the mode this test parametrization targets
        num_samples=num_samples,
        prompt_id=0,
        temperature=0.0,
        top_p=1.0,
        max_tokens=3000,
        enable_thinking=False,
        num_threads=1,
        force=True,
    )

    run_placement.run(args)

    # Read the written file
    new_file = out_dir / f"{num_hops}hop_golds_{label}_{mode}.jsonl"
    assert new_file.exists(), f"run_placement did not produce {new_file}"
    new_records = _load_jsonl(new_file)

    # Compare by question_id (order differs: new is bank-order, prod is
    # thread-completion-order).
    new_by_qid = {r["question_id"]: r for r in new_records}
    prod_by_qid = {r["question_id"]: r for r in prod_records}
    assert set(new_by_qid.keys()) == set(prod_by_qid.keys()), (
        f"qid set differs for {num_hops}hop/{label}/{mode}: "
        f"only_new={set(new_by_qid) - set(prod_by_qid)}, "
        f"only_prod={set(prod_by_qid) - set(new_by_qid)}"
    )

    # Production files are mostly the full HF name ("Qwen/Qwen2.5-7B-Instruct")
    # but some legacy placement files stored the short form. The new code
    # always normalizes to the full HF name via get_full_name — matching the
    # established convention across 2hop/2wiki/neoqa result files. We skip
    # `model` in the per-field diff and assert the normalized form separately.
    from src.utils.model_name_mapping import get_full_name
    expected_model = get_full_name(MODEL_SHORT)
    FIELDS_EXCLUDED_FROM_PROD_DIFF = {"model"}

    for qid in sorted(new_by_qid):
        new_rec = new_by_qid[qid]
        prod_rec = prod_by_qid[qid]
        assert new_rec["model"] == expected_model, (
            f"model field not canonicalized for {qid}: "
            f"got {new_rec['model']!r}, expected {expected_model!r}"
        )
        for key in prod_rec.keys():
            if key in FIELDS_EXCLUDED_FROM_PROD_DIFF:
                continue
            assert key in new_rec, (
                f"new record missing key {key!r} for {qid} ({num_hops}hop/{label}/{mode})"
            )
            assert new_rec[key] == prod_rec[key], (
                f"field {key!r} differs for {qid} ({num_hops}hop/{label}/{mode}):\n"
                f"  new:  {new_rec[key]!r}\n"
                f"  prod: {prod_rec[key]!r}"
            )
        # And no extra keys in new.
        extra = set(new_rec.keys()) - set(prod_rec.keys())
        assert not extra, f"new record has extra keys: {extra}"

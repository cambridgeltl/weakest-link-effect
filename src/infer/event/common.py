"""Shared logic for event-based QA inference (NeoQA).

This module consolidates what was previously duplicated across:
    run_neoqa_spread.py           (thin wrapper, subprocess.run builder)
    run_neoqa_cross.py            (thin wrapper, subprocess.run builder)
    build_neoqa_multiatten_prompts.py  (core builder)
    async_neoqa_inference_gold_only.py (ablation, self-contained)
    async_neoqa_inference_no_docs.py   (ablation, self-contained)

Design notes:
- Uses seeded_shuffle from baseline NeoQALoader (self-contained, stdlib only)
- NeoQA uses multiple-choice answers → correct = (predicted_idx == gold_idx)
- Unlike MuSiQue, assemble_documents takes an explicit positions list
  (for spread and cross alike, computed by the mode helpers)
- Option shuffling is deterministic, keyed by (question_id, seed=42)
"""
import copy
import hashlib
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

# Type alias for LLM calls (same shape as entity/common.py)
LLMFn = Callable[[str], Tuple[str, str]]


# ---------------------------------------------------------------------------
# Bucket layout (18-doc context: 3 buckets of 6)
# ---------------------------------------------------------------------------

BUCKET_CONFIG: Dict[str, Dict[str, Any]] = {
    "beginning": {"label": "b", "base": 0, "slots": list(range(0, 6))},
    "midsection": {"label": "m", "base": 6, "slots": list(range(6, 12))},
    "tail": {"label": "t", "base": 12, "slots": list(range(12, 18))},
}

BUCKET_ORDER: List[str] = ["beginning", "midsection", "tail"]

BUCKET_PAIRS: List[Tuple[str, str]] = [
    ("beginning", "midsection"),
    ("beginning", "tail"),
    ("midsection", "tail"),
]

UNMATCHED_TARGETS: Dict[str, List[str]] = {
    "beginning": ["midsection", "tail"],
    "midsection": ["beginning", "tail"],
    "tail": ["beginning", "midsection"],
}


# ---------------------------------------------------------------------------
# Option shuffling (matches baseline NeoQALoader)
# ---------------------------------------------------------------------------

def seeded_shuffle(items: List, seed_string: str, additional_seed_int: Optional[int] = None) -> List:
    """Shuffle a list deterministically using a string seed (md5-hashed).

    Matches the baseline NeoQALoader behavior so that option ordering in
    production results can be exactly reproduced.

    Args:
        items: List of items to shuffle (not mutated).
        seed_string: String seed (typically the question_family_id).
        additional_seed_int: Optional integer to mix into the seed.

    Returns:
        A new shuffled list; the input is left untouched.
    """
    if not isinstance(seed_string, str):
        raise TypeError("Seed must be a string")

    shuffled = items.copy()
    seed_int = int(hashlib.md5(seed_string.encode()).hexdigest(), 16)
    if additional_seed_int is not None:
        seed_int += additional_seed_int

    random.seed(seed_int)
    random.shuffle(shuffled)
    return shuffled


# ---------------------------------------------------------------------------
# Document assembly
# ---------------------------------------------------------------------------

def _resolve_bucket(template: Dict, slot_idx: int) -> Dict:
    for slot in template["slots"]:
        if slot["slot_idx"] == slot_idx:
            return slot
    raise ValueError(f"Slot {slot_idx} not found in context template")


def assemble_documents(entry: Dict, gold_positions: List[int]) -> List[Dict]:
    """Place gold and distractor documents into fixed slots.

    Unlike MuSiQue's assemble_documents_spread/cross which take (bucket, distance)
    or (pair, local_index), this takes the final absolute positions directly.
    The caller (run_inference.py) computes positions from the spread/cross
    configuration.

    Args:
        entry: Bank entry with 'gold_docs', 'distractor_docs', 'context_template'.
        gold_positions: Absolute 0-based slot indices for gold documents.
            Must have len == len(entry['gold_docs']).

    Returns:
        Length-18 list of document dicts. Gold docs have isgold=True.

    Raises:
        ValueError: If positions invalid or insufficient distractors.
    """
    template = entry["context_template"]
    num_slots = template["num_slots"]

    if len(gold_positions) != len(entry["gold_docs"]):
        raise ValueError(
            f"Number of gold positions ({len(gold_positions)}) must equal "
            f"number of gold documents ({len(entry['gold_docs'])})"
        )
    for pos in gold_positions:
        if pos < 0 or pos >= num_slots:
            raise ValueError(f"Gold position {pos} outside 0..{num_slots - 1}")

    # Deepcopy so we don't mutate the bank
    gold_docs = [copy.deepcopy(doc) for doc in entry["gold_docs"]]
    distractor_docs = [copy.deepcopy(doc) for doc in entry["distractor_docs"]]

    documents: List[Optional[Dict]] = [None] * num_slots

    # Place golds
    for i, pos in enumerate(gold_positions):
        doc = gold_docs[i]
        doc["isgold"] = True
        doc["hasanswer"] = True
        documents[pos] = doc

    # Fill remaining slots with distractors in their precomputed order
    distractor_iter = iter(distractor_docs)
    for slot_idx in range(num_slots):
        if documents[slot_idx] is not None:
            continue
        try:
            doc = next(distractor_iter)
        except StopIteration as exc:
            raise ValueError("Ran out of distractor documents") from exc
        doc["isgold"] = False
        doc["hasanswer"] = False
        documents[slot_idx] = doc

    # Add per-slot metadata
    for slot_idx, doc in enumerate(documents):
        slot_meta = _resolve_bucket(template, slot_idx)
        doc["original_retrieval_index"] = slot_idx
        doc["random_word_index"] = slot_meta["bucket"]

    return documents


# ---------------------------------------------------------------------------
# Unmatched-mode position computation
# ---------------------------------------------------------------------------

def compute_unmatched_positions(
    template: Dict, gold_positions: List[int], target_bucket: str
) -> List[int]:
    """Mirror gold positions into another bucket, preserving relative offsets.

    For each gold position, finds its index within its source bucket and maps
    to the same index in the target bucket.

    Args:
        template: context_template with bucket_slots mapping.
        gold_positions: Absolute positions of gold documents.
        target_bucket: Name of the bucket to mirror into.

    Returns:
        List of absolute positions in the target bucket, same length as input.
    """
    bucket_slots: Dict[str, List[int]] = template["bucket_slots"]
    if target_bucket not in bucket_slots:
        raise ValueError(f"Unknown bucket '{target_bucket}'")

    relative_indices: List[int] = []
    for pos in gold_positions:
        slot_meta = _resolve_bucket(template, pos)
        source_bucket = slot_meta["bucket"]
        source_slots = bucket_slots[source_bucket]
        relative_indices.append(source_slots.index(pos))

    target_slots = bucket_slots[target_bucket]
    unmatched = []
    for rel in relative_indices:
        if rel >= len(target_slots):
            raise ValueError(
                f"Target bucket '{target_bucket}' lacks position {rel}"
            )
        unmatched.append(target_slots[rel])
    return unmatched


# ---------------------------------------------------------------------------
# Cross-mode unmatched variants
# ---------------------------------------------------------------------------

def _determine_unused_bucket(pair: Tuple[str, str]) -> str:
    for bucket in BUCKET_ORDER:
        if bucket not in pair:
            return bucket
    raise ValueError(f"Cannot determine unused bucket for pair={pair}")


def build_cross_unmatched_variants(
    pair: Tuple[str, str],
    local_index: int,
    gold_positions: List[int],
    base_seed: int,
) -> List[Dict[str, Any]]:
    """Return 3 unmatched variants for cross-bucket mode.

    Variants:
        1. gold1_mirror: gold1 + mirror slot in unused bucket
        2. gold2_mirror: gold2 + mirror slot in unused bucket
        3. random: 2 random slots in unused bucket (sorted, seeded)

    The random seed is base_seed + 1000 * BUCKET_ORDER.index(unused) + local_index,
    and the chosen positions are SORTED ascending (NeoQA-specific detail).
    """
    unused_bucket = _determine_unused_bucket(pair)
    target_slots = BUCKET_CONFIG[unused_bucket]["slots"]
    if local_index >= len(target_slots):
        raise ValueError(
            f"Local index {local_index} exceeds slots in bucket '{unused_bucket}'"
        )

    mirror_slot = target_slots[local_index]

    variants: List[Dict[str, Any]] = [
        {
            "label": f"unmatched_gold1_{unused_bucket}mirror",
            "positions": [gold_positions[0], mirror_slot],
            "unmatched_bucket": unused_bucket,
        },
        {
            "label": f"unmatched_gold2_{unused_bucket}mirror",
            "positions": [gold_positions[1], mirror_slot],
            "unmatched_bucket": unused_bucket,
        },
    ]

    rng_seed = base_seed + 1000 * BUCKET_ORDER.index(unused_bucket) + local_index
    rng = random.Random(rng_seed)
    if len(target_slots) < 2:
        raise ValueError(f"Bucket '{unused_bucket}' has too few slots for random unmatched")
    random_positions = sorted(rng.sample(target_slots, 2))
    variants.append(
        {
            "label": f"unmatched_random_{unused_bucket}_seed{rng_seed}",
            "positions": random_positions,
            "unmatched_bucket": unused_bucket,
        }
    )
    return variants


# ---------------------------------------------------------------------------
# Mode entry generation
# ---------------------------------------------------------------------------

def get_spread_mode_entries(
    bucket_name: str, distance: int, modes: List[str]
) -> List[Dict[str, Any]]:
    """Return mode entries for one (bucket, distance) spread configuration.

    Each entry has:
        mode: "na" / "matched" / "unmatched"
        label: filename-safe label for this variant
        attention_positions: 0-based slot indices to attend to
        unmatched_bucket: target bucket (only for unmatched entries)
    """
    base = BUCKET_CONFIG[bucket_name]["base"]
    gold_positions = [base, base + distance]
    entries: List[Dict[str, Any]] = []

    for mode in modes:
        if mode == "na":
            entries.append(
                {"mode": "na", "label": "na", "attention_positions": [], "unmatched_bucket": None}
            )
        elif mode == "matched":
            entries.append(
                {
                    "mode": "matched",
                    "label": "matched",
                    "attention_positions": list(gold_positions),
                    "unmatched_bucket": None,
                }
            )
        elif mode == "unmatched":
            for target_bucket in UNMATCHED_TARGETS[bucket_name]:
                target_label = BUCKET_CONFIG[target_bucket]["label"]
                target_base = BUCKET_CONFIG[target_bucket]["base"]
                # NeoQA spread unmatched: [target_base + 0, target_base + distance]
                unmatched_positions = [target_base, target_base + distance]
                entries.append(
                    {
                        "mode": "unmatched",
                        "label": f"unmatched{target_label}",
                        "attention_positions": unmatched_positions,
                        "unmatched_bucket": target_bucket,
                    }
                )
        else:
            raise ValueError(f"Unsupported mode '{mode}'")
    return entries


def get_cross_mode_entries(
    pair: Tuple[str, str], local_index: int, modes: List[str], seed: int = 42
) -> List[Dict[str, Any]]:
    """Return mode entries for one (bucket_pair, local_index) cross configuration."""
    gold_positions = [
        BUCKET_CONFIG[pair[0]]["slots"][local_index],
        BUCKET_CONFIG[pair[1]]["slots"][local_index],
    ]
    entries: List[Dict[str, Any]] = []

    for mode in modes:
        if mode == "na":
            entries.append(
                {"mode": "na", "label": "na", "attention_positions": [], "unmatched_bucket": None}
            )
        elif mode == "matched":
            entries.append(
                {
                    "mode": "matched",
                    "label": "matched",
                    "attention_positions": list(gold_positions),
                    "unmatched_bucket": None,
                }
            )
        elif mode == "unmatched":
            variants = build_cross_unmatched_variants(
                pair, local_index, gold_positions, base_seed=seed
            )
            for v in variants:
                entries.append(
                    {
                        "mode": "unmatched",
                        "label": v["label"],
                        "attention_positions": v["positions"],
                        "unmatched_bucket": v["unmatched_bucket"],
                    }
                )
        else:
            raise ValueError(f"Unsupported mode '{mode}'")
    return entries


# ---------------------------------------------------------------------------
# Answer extraction (re-export from utils for convenience)
# ---------------------------------------------------------------------------

# Import the canonical extractor so tests and inference code use the same implementation
from src.utils.neoqa_answer_extraction import extract_answer_index  # noqa: E402


# ---------------------------------------------------------------------------
# Result record construction
# ---------------------------------------------------------------------------

def _compute_lengths(model_response: str, reasoning_content: str) -> Tuple[int, int, int]:
    resp_len = len(model_response or "")
    reasoning_len = len(reasoning_content or "")
    return resp_len, reasoning_len, resp_len + reasoning_len


def build_inference_record(
    *,
    idx: int,
    question: str,
    options: List[str],
    gold_answer_idx: int,
    model: str,
    temperature: float,
    top_p: float,
    mode: str,
    gold_positions: List[int],
    attention_positions: List[int],
    attention_to: str,
    bucket_label: str,
    bucket_name: str,
    distance: int,
    num_documents: int,
    model_response: str,
    reasoning_content: str,
    predicted_answer_idx: Optional[int],
    extracted_answer: Optional[str],
    parse_success: bool,
    local_index: Optional[int] = None,
) -> Dict[str, Any]:
    """Build a record for spread/cross experiments, matching production schema."""
    resp_len, reasoning_len, total_len = _compute_lengths(model_response, reasoning_content)
    correct = (predicted_answer_idx == gold_answer_idx) if predicted_answer_idx is not None else False

    record: Dict[str, Any] = {
        "idx": idx,
        "question": question,
        "options": options,
        "gold_answer_idx": gold_answer_idx,
        "model": model,
        "model_temperature": temperature,
        "model_top_p": top_p,
        "mode": mode,
        "gold_positions": gold_positions,
        "gold_positions_1b": [p + 1 for p in gold_positions],
        "attention_positions": attention_positions,
        "attention_positions_1b": [p + 1 for p in attention_positions],
        "attention_to": attention_to,
        "bucket_label": bucket_label,
        "bucket_name": bucket_name,
        "distance": distance,
        "num_documents": num_documents,
        "model_response": model_response,
        "reasoning_content": reasoning_content,
        "predicted_answer_idx": predicted_answer_idx,
        "extracted_answer": extracted_answer,
        "parse_success": parse_success,
        "response_length": resp_len,
        "reasoning_length": reasoning_len,
        "total_length": total_len,
        "correct": correct,
    }
    if local_index is not None:
        record["local_index"] = local_index
    return record


def build_ablation_record(
    *,
    idx: int,
    question: str,
    options: List[str],
    gold_answer_idx: int,
    model: str,
    temperature: float,
    top_p: float,
    model_response: str,
    reasoning_content: str,
    predicted_answer_idx: Optional[int],
    extracted_answer: Optional[str],
    parse_success: bool,
    experiment_type: str,
) -> Dict[str, Any]:
    """Build a record for gold_only / no_doc ablations (slimmer schema)."""
    resp_len, reasoning_len, total_len = _compute_lengths(model_response, reasoning_content)
    correct = (predicted_answer_idx == gold_answer_idx) if predicted_answer_idx is not None else False
    return {
        "idx": idx,
        "question": question,
        "options": options,
        "gold_answer_idx": gold_answer_idx,
        "model": model,
        "model_temperature": temperature,
        "model_top_p": top_p,
        "model_response": model_response,
        "reasoning_content": reasoning_content,
        "predicted_answer_idx": predicted_answer_idx,
        "extracted_answer": extracted_answer,
        "parse_success": parse_success,
        "response_length": resp_len,
        "reasoning_length": reasoning_len,
        "total_length": total_len,
        "correct": correct,
        "experiment_type": experiment_type,
    }

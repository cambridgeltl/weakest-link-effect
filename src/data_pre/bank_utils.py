"""Shared utilities for document bank preprocessing.

Provides the core algorithms used across NeoQA, MuSiQue, and 2Wiki
bank-generation scripts:

- Length-balanced document pairing
- Distractor selection with fallback
- Context template generation (18-doc bucket layout)
"""

import random
from typing import Callable, Dict, List, Sequence, Tuple, TypeVar

T = TypeVar("T")


def get_document_length(text: str) -> int:
    """Return the word count of a plain text string.

    Callers extract text from dataset-specific structures before calling.
    """
    return len(text.split())


def find_balanced_document_pairs(
    items: Sequence[T],
    get_length_fn: Callable[[T], int],
    target_length: int,
    num_pairs: int,
    tolerance: int = 300,
) -> List[Tuple[T, T]]:
    """Find pairs of items whose combined lengths approximate a target.

    Uses a greedy algorithm: sorts items by length, then for each item
    finds the best unused partner within tolerance.

    Args:
        items: Sequence of items to pair.
        get_length_fn: Returns the word-count length of one item.
        target_length: Desired combined length for each pair.
        num_pairs: Maximum number of pairs to return.
        tolerance: Maximum allowed deviation from target_length.

    Returns:
        List of (item_a, item_b) tuples, length <= num_pairs.
    """
    if len(items) < num_pairs * 2:
        return []

    item_lengths = [(item, get_length_fn(item)) for item in items]
    item_lengths.sort(key=lambda x: x[1])

    pairs: List[Tuple[T, T]] = []
    used_indices: set = set()

    for i, (item1, len1) in enumerate(item_lengths):
        if len(pairs) >= num_pairs:
            break
        if i in used_indices:
            continue

        best_match = None
        best_diff = float("inf")

        for j, (item2, len2) in enumerate(item_lengths[i + 1 :], i + 1):
            if j in used_indices:
                continue

            combined_length = len1 + len2
            diff = abs(combined_length - target_length)

            if diff < best_diff and diff <= tolerance:
                best_match = j
                best_diff = diff

        if best_match is not None:
            pairs.append((item1, item_lengths[best_match][0]))
            used_indices.add(i)
            used_indices.add(best_match)

    return pairs


def select_balanced_distractors(
    candidates: Sequence[T],
    num_needed: int,
    target_length: int,
    get_length_fn: Callable[[T], int],
    id_fn: Callable[[T], str],
    tolerance: int = 300,
) -> List[T]:
    """Select length-balanced distractors from a candidate pool.

    Pairs candidates via find_balanced_document_pairs, unpacks pairs
    into individual items, falls back to sequential pairing when not
    enough balanced pairs are found, and shuffles the result.

    Args:
        candidates: Pool of candidate distractor items.
        num_needed: Exact number of individual distractors to return.
        target_length: Desired combined length per pair (typically the
            combined gold document length).
        get_length_fn: Returns word-count length of one item.
        id_fn: Returns a unique string ID for deduplication during
            fallback (e.g., ``lambda d: d.get("article_id")`` for NeoQA).
        tolerance: Maximum allowed deviation from target_length.

    Returns:
        List of exactly num_needed items (or fewer if pool is too small),
        shuffled randomly.
    """
    num_pairs = num_needed // 2

    if len(candidates) < num_needed:
        print(
            f"Warning: Only {len(candidates)} distractors available, "
            f"need {num_needed}"
        )
        return list(candidates[:num_needed])

    distractor_pairs = find_balanced_document_pairs(
        candidates, get_length_fn, target_length, num_pairs, tolerance
    )

    # Fallback to sequential pairing if not enough balanced pairs found
    if len(distractor_pairs) < num_pairs:
        print(
            f"Info: Only {len(distractor_pairs)} pairs found within "
            f"tolerance {tolerance}, creating {num_pairs} total pairs"
        )
        used_ids: set = set()
        for pair in distractor_pairs:
            used_ids.add(id_fn(pair[0]))
            used_ids.add(id_fn(pair[1]))

        remaining = [c for c in candidates if id_fn(c) not in used_ids]

        while len(distractor_pairs) < num_pairs and len(remaining) >= 2:
            distractor_pairs.append((remaining[0], remaining[1]))
            remaining = remaining[2:]

        print(f"      After fallback: {len(distractor_pairs)} pairs created")

    # Unpack pairs into individual items
    selected: List[T] = []
    for pair in distractor_pairs:
        selected.append(pair[0])
        selected.append(pair[1])

    print(
        f"      Unpacked to {len(selected)} individual documents "
        f"(expected: {num_needed})"
    )

    # Fill remainder if somehow still short
    if len(selected) < num_needed:
        print(
            f"Warning: Only got {len(selected)} documents, "
            f"need {num_needed}! Adding more..."
        )
        used_ids = set(id_fn(d) for d in selected)
        remaining = [c for c in candidates if id_fn(c) not in used_ids]
        selected.extend(remaining[: num_needed - len(selected)])

    random.shuffle(selected)
    return selected[:num_needed]


def build_context_template(num_docs: int = 18) -> Dict:
    """Return slot/bucket metadata for an 18-document layout.

    Partitions 18 slots into 3 equal buckets of 6 (beginning, midsection,
    tail).  Each slot gets a display_idx (1-based), bucket name, and
    local bucket_position.

    Args:
        num_docs: Total number of document slots. Must be 18.

    Returns:
        Dict with ``num_slots``, ``slots``, ``bucket_slots``,
        ``bucket_offsets``.

    Raises:
        ValueError: If num_docs is not 18.
    """
    if num_docs != 18:
        raise ValueError(f"Unsupported num_docs={num_docs}. Must be 18.")

    bucket_layout = {
        "beginning": list(range(0, 6)),
        "midsection": list(range(6, 12)),
        "tail": list(range(12, 18)),
    }

    slots = []
    for bucket, slot_indices in bucket_layout.items():
        for bucket_position, slot_idx in enumerate(slot_indices):
            slots.append(
                {
                    "slot_idx": slot_idx,
                    "display_idx": slot_idx + 1,
                    "bucket": bucket,
                    "bucket_position": bucket_position,
                }
            )

    slots.sort(key=lambda x: x["slot_idx"])

    return {
        "num_slots": num_docs,
        "slots": slots,
        "bucket_slots": bucket_layout,
        "bucket_offsets": {
            bucket: slot_indices[0]
            for bucket, slot_indices in bucket_layout.items()
        },
    }

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

BUCKET_ORDER: List[str] = ["beginning", "midsection", "tail"]


def build_attention_instruction(doc_positions: Sequence[int]) -> Optional[str]:
    """Generate attention instruction text for specified document positions."""
    if not doc_positions:
        return None
    doc_refs = [f"Document {pos + 1}" for pos in doc_positions]
    if len(doc_refs) == 1:
        doc_list = doc_refs[0]
    else:
        doc_list = " and ".join(doc_refs)
    return f"Please pay special attention to {doc_list} when answering the question."


def compute_spread_unmatched_positions(
    slot_map: Dict[str, List[int]],
    distance: int,
    target_bucket: str,
) -> List[int]:
    """Mirror gold positions within another bucket for spread experiments."""
    target_slots = slot_map[target_bucket]
    relative_positions = [0, distance]
    unmatched_positions = []
    for rel in relative_positions:
        if rel >= len(target_slots):
            raise ValueError(f"Distance {distance} out of range for bucket '{target_bucket}'")
        unmatched_positions.append(target_slots[rel])
    return unmatched_positions


def determine_unused_bucket(pair: Tuple[str, str]) -> str:
    """Return the bucket that is not in the given pair."""
    for bucket in BUCKET_ORDER:
        if bucket not in pair:
            return bucket
    raise ValueError(f"Unable to determine unused bucket for pair={pair}")


def build_cross_unmatched_variants(
    bucket_slots: Dict[str, List[int]],
    pair: Tuple[str, str],
    local_index: int,
    gold_positions: List[int],
    seed: int,
) -> Tuple[str, List[Dict[str, object]]]:
    """Build unmatched variants for cross-bucket experiments."""
    unused_bucket = determine_unused_bucket(pair)
    target_slots = bucket_slots[unused_bucket]
    if local_index >= len(target_slots):
        raise ValueError(f"Local index {local_index} exceeds slots in bucket '{unused_bucket}'")

    mirror_slot = target_slots[local_index]
    variants: List[Dict[str, object]] = [
        {
            "cli_tag": f"gold1_mirror_{unused_bucket}",
            "filename_suffix": f"unmatched_gold1_{unused_bucket}mirror",
            "positions": [gold_positions[0], mirror_slot],
        },
        {
            "cli_tag": f"gold2_mirror_{unused_bucket}",
            "filename_suffix": f"unmatched_gold2_{unused_bucket}mirror",
            "positions": [gold_positions[1], mirror_slot],
        },
    ]

    rng_seed = seed + 1000 * BUCKET_ORDER.index(unused_bucket) + local_index
    rng = random.Random(rng_seed)
    if len(target_slots) < 2:
        raise ValueError(f"Bucket '{unused_bucket}' does not have enough slots for random unmatched.")
    random_positions = rng.sample(target_slots, 2)
    variants.append(
        {
            "cli_tag": f"random_{unused_bucket}_seed{rng_seed}",
            "filename_suffix": f"unmatched_random_{unused_bucket}_seed{rng_seed}",
            "positions": random_positions,
        }
    )

    return unused_bucket, variants


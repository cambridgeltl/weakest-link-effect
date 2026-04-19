"""Placement logic for multihop (3/4-hop) entity QA inference.

This module centralizes what was previously duplicated in
src/infer_multihop/inference.py. It re-uses the low-level primitives from
entity/common.py (BUCKET_CONFIG, build_musique_prompt, extract_answer,
call_llm_api, load_bank) and only adds the multihop-specific placement table
and result-record schema.

Record schema preservation:
- The output JSONL records match the OLD multihop schema exactly
  (gold_indices, config, mode, reasoning, gold_positions_1b, ...), so existing
  production results under results/musique/multihop/placement/ remain directly
  comparable and src/analyze/musique/analyze_multihop_weakest_link.py keeps
  working unchanged.

Future multihop datasets (HotpotQA, MultiRC) plug in by adding a new bank
loader + registering their question/answer/gold-doc accessors. The placement
table below is dataset-agnostic.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple

from src.evaluate.metrics import compute_exact
from src.infer.entity.common import BUCKET_CONFIG, build_attention_instruction


PlacementConfig = List[Tuple[str, int]]  # list of (bucket_name, local_idx)

ALL_BUCKETS: List[str] = ["beginning", "midsection", "tail"]

# Empty-bucket priority for unmatched mode (tail > midsection > beginning).
# Preserved from old src/infer_multihop/inference.py.
UNMATCHED_PRIORITY: List[str] = ["tail", "midsection", "beginning"]


# ---------------------------------------------------------------------------
# Placement config table
# ---------------------------------------------------------------------------

def get_placement_config(
    config_name: str, num_hops: int, shift: int = 0
) -> Tuple[str, PlacementConfig]:
    """Return (label, gold_config) for a named placement + optional shift.

    `label` is the filename descriptor (e.g. "b0b1m2", "t0t2t4").
    `gold_config` is a list of (bucket, local_idx) tuples, in gold order G1..Gk.

    Returns ("", []) if the config_name is invalid for the given num_hops —
    matches old behavior where `run_inference` skips unknown configs.
    """
    configs: PlacementConfig = []
    label = ""

    if num_hops == 3:
        if config_name == "all_beginning":
            idxs = [0 + shift, 1 + shift, 2 + shift]
            configs = [("beginning", i) for i in idxs]
            label = f"b{idxs[0]}b{idxs[1]}b{idxs[2]}"
        elif config_name == "all_midsection":
            idxs = [0 + shift, 1 + shift, 2 + shift]
            configs = [("midsection", i) for i in idxs]
            label = f"m{idxs[0]}m{idxs[1]}m{idxs[2]}"
        elif config_name == "all_tail":
            idxs = [0 + shift, 1 + shift, 2 + shift]
            configs = [("tail", i) for i in idxs]
            label = f"t{idxs[0]}t{idxs[1]}t{idxs[2]}"
        elif config_name == "2B_1M":
            configs = [("beginning", 0), ("beginning", 1), ("midsection", 2)]
            label = "b0b1m2"
        elif config_name == "2B_1T":
            configs = [("beginning", 0), ("beginning", 1), ("tail", 2)]
            label = "b0b1t2"
        elif config_name == "2M_1T":
            configs = [("midsection", 0), ("midsection", 1), ("tail", 2)]
            label = "m0m1t2"
        elif config_name == "topology_B":
            configs = [("beginning", 0), ("beginning", 2), ("beginning", 4)]
            label = "b0b2b4"
        elif config_name == "topology_M":
            configs = [("midsection", 0), ("midsection", 2), ("midsection", 4)]
            label = "m0m2m4"
        elif config_name == "topology_T":
            configs = [("tail", 0), ("tail", 2), ("tail", 4)]
            label = "t0t2t4"
        elif config_name == "topology_last_sep_B":
            configs = [("beginning", 0), ("beginning", 1), ("beginning", 5)]
            label = "b0b1b5"
        elif config_name == "topology_last_sep_M":
            configs = [("midsection", 0), ("midsection", 1), ("midsection", 5)]
            label = "m0m1m5"
        elif config_name == "topology_last_sep_T":
            configs = [("tail", 0), ("tail", 1), ("tail", 5)]
            label = "t0t1t5"

    elif num_hops == 4:
        if config_name == "all_beginning":
            idxs = [0 + shift, 1 + shift, 2 + shift, 3 + shift]
            configs = [("beginning", i) for i in idxs]
            label = "".join(f"b{i}" for i in idxs)
        elif config_name == "all_midsection":
            idxs = [0 + shift, 1 + shift, 2 + shift, 3 + shift]
            configs = [("midsection", i) for i in idxs]
            label = "".join(f"m{i}" for i in idxs)
        elif config_name == "all_tail":
            idxs = [0 + shift, 1 + shift, 2 + shift, 3 + shift]
            configs = [("tail", i) for i in idxs]
            label = "".join(f"t{i}" for i in idxs)
        elif config_name == "3B_1M":
            configs = [
                ("beginning", 0), ("beginning", 1), ("beginning", 2),
                ("midsection", 3),
            ]
            label = "b0b1b2m3"
        elif config_name == "3B_1T":
            configs = [
                ("beginning", 0), ("beginning", 1), ("beginning", 2),
                ("tail", 3),
            ]
            label = "b0b1b2t3"
        elif config_name == "3M_1T":
            configs = [
                ("midsection", 0), ("midsection", 1), ("midsection", 2),
                ("tail", 3),
            ]
            label = "m0m1m2t3"
        elif config_name == "topology_B":
            configs = [
                ("beginning", 0), ("beginning", 2),
                ("beginning", 4), ("beginning", 5),
            ]
            label = "b0b2b4b5"
        elif config_name == "topology_M":
            configs = [
                ("midsection", 0), ("midsection", 2),
                ("midsection", 4), ("midsection", 5),
            ]
            label = "m0m2m4m5"
        elif config_name == "topology_T":
            configs = [
                ("tail", 0), ("tail", 2),
                ("tail", 4), ("tail", 5),
            ]
            label = "t0t2t4t5"
        elif config_name == "topology_last_sep_B":
            configs = [
                ("beginning", 0), ("beginning", 1),
                ("beginning", 2), ("beginning", 5),
            ]
            label = "b0b1b2b5"
        elif config_name == "topology_last_sep_M":
            configs = [
                ("midsection", 0), ("midsection", 1),
                ("midsection", 2), ("midsection", 5),
            ]
            label = "m0m1m2m5"
        elif config_name == "topology_last_sep_T":
            configs = [
                ("tail", 0), ("tail", 1),
                ("tail", 2), ("tail", 5),
            ]
            label = "t0t1t2t5"

    return label, configs


def get_shifts(config_name: str, num_hops: int) -> List[int]:
    """Return the list of shift values for a placement config.

    Only `all_*` configs use shifted windows (for shifting-baseline experiments).
    3hop: 4 shifts (window at positions 0,1,2,3 → [0-2]..[3-5]).
    4hop: 3 shifts (window at positions 0,1,2 → [0-3]..[2-5]).
    All other configs: single run (shift=0).
    """
    if not config_name.startswith("all_"):
        return [0]
    if num_hops == 3:
        return list(range(4))
    if num_hops == 4:
        return list(range(3))
    raise ValueError(f"Unsupported num_hops={num_hops}")


# ---------------------------------------------------------------------------
# Document assembly (num_hops-agnostic)
# ---------------------------------------------------------------------------

def assemble_documents_placement(
    entry: Dict,
    num_hops: int,
    gold_config: PlacementConfig,
) -> Tuple[List[Dict], List[int]]:
    """Place gold docs at specific (bucket, local_idx) slots, fill with distractors.

    Args:
        entry: Bank entry with `gold_docs` (len == num_hops) + `distractor_docs`.
        num_hops: Number of gold documents (3 or 4).
        gold_config: List of (bucket_name, local_idx) tuples for G1..Gk.

    Returns:
        (documents, gold_global_indices) — length-18 list of docs + gold idx list.
    """
    if len(gold_config) != num_hops:
        raise ValueError(
            f"Expected {num_hops} gold positions, got {len(gold_config)}"
        )
    if len(entry["gold_docs"]) != num_hops:
        raise ValueError(
            f"Entry has {len(entry['gold_docs'])} gold docs, expected {num_hops}"
        )

    num_slots = 18
    documents: List[Optional[Dict]] = [None] * num_slots
    gold_indices: List[int] = []

    for i, (bucket, local_idx) in enumerate(gold_config):
        global_idx = BUCKET_CONFIG[bucket]["slots"][local_idx]
        if documents[global_idx] is not None:
            raise ValueError(f"Gold collision at slot {global_idx}")
        doc = copy.deepcopy(entry["gold_docs"][i])
        doc["isgold"] = True
        doc["original_retrieval_index"] = global_idx
        doc["random_word_index"] = bucket
        documents[global_idx] = doc
        gold_indices.append(global_idx)

    distractors = copy.deepcopy(entry["distractor_docs"])
    dist_iter = iter(distractors)
    for slot in range(num_slots):
        if documents[slot] is not None:
            continue
        try:
            doc = next(dist_iter)
        except StopIteration:
            raise ValueError(f"Not enough distractors to fill {num_slots} slots")
        doc["isgold"] = False
        doc["original_retrieval_index"] = slot
        for b_name, b_cfg in BUCKET_CONFIG.items():
            if slot in b_cfg["slots"]:
                doc["random_word_index"] = b_name
                break
        documents[slot] = doc

    # Narrow Optional[Dict] -> Dict
    return [d for d in documents if d is not None], gold_indices


# ---------------------------------------------------------------------------
# Unmatched attention positions for placement
# ---------------------------------------------------------------------------

def pick_unmatched_target_bucket(gold_config: PlacementConfig) -> Optional[str]:
    """Pick the empty bucket for unmatched attention (priority T > M > B).

    Returns None if all three buckets are occupied (no valid target).
    """
    occupied = {c[0] for c in gold_config}
    for bucket in UNMATCHED_PRIORITY:
        if bucket not in occupied:
            return bucket
    return None


def compute_placement_unmatched_positions(
    gold_config: PlacementConfig, target_bucket: str
) -> List[int]:
    """Mirror gold local indices into the target bucket (preserves local shape)."""
    local_idxs = [c[1] for c in gold_config]
    target_base = BUCKET_CONFIG[target_bucket]["slots"][0]
    return [target_base + li for li in local_idxs]


def build_attention_for_mode(
    mode: str,
    gold_indices: List[int],
    gold_config: PlacementConfig,
) -> Optional[str]:
    """Compute the attention instruction text for one (mode, gold_config) combo.

    mode in {"na", "matched", "unmatched"}:
      - "na": no instruction
      - "matched": attention on the gold global indices
      - "unmatched": attention on an empty-bucket mirror of the local shape
    """
    if mode == "na":
        return None
    if mode == "matched":
        return build_attention_instruction(gold_indices)
    if mode == "unmatched":
        target_bucket = pick_unmatched_target_bucket(gold_config)
        if target_bucket is None:
            return None
        target_globals = compute_placement_unmatched_positions(
            gold_config, target_bucket
        )
        return build_attention_instruction(target_globals)
    raise ValueError(f"Unsupported mode '{mode}'")


# ---------------------------------------------------------------------------
# Result record (preserves old multihop schema)
# ---------------------------------------------------------------------------

def build_placement_record(
    *,
    example: Dict,
    model: str,
    temperature: float,
    top_p: float,
    prompt_id: int,
    enable_thinking: bool,
    documents: List[Dict],
    gold_indices: List[int],
    num_gold_docs: int,
    num_distractor_docs: int,
    response_content: str,
    reasoning_content: str,
    pred_dict: Dict[str, Any],
    config: str,
    mode: str,
) -> Dict[str, Any]:
    """Assemble a multihop-placement result record.

    Schema is byte-compatible with old src/infer_multihop/inference.py output,
    except `correct` is computed via src.evaluate.metrics.compute_exact.
    """
    model_answer = str(pred_dict.get("answer_content", "")).strip()
    gold_answer = example["answers"][0]
    return {
        "question_id": example.get("question_id", example.get("id")),
        "question": example["question"],
        "gold_answer": gold_answer,
        "model": model,
        "model_temperature": temperature,
        "model_top_p": top_p,
        "prompt_id": prompt_id,
        "enable_thinking": enable_thinking,
        "num_documents": len(documents),
        "num_gold_docs": num_gold_docs,
        "num_distractor_docs": num_distractor_docs,
        "gold_positions_1b": [p + 1 for p in gold_indices],
        "model_answer": model_answer,
        "reasoning": reasoning_content,
        "response_content": response_content,
        "is_answerable_pred": bool(pred_dict.get("is_answerable", True)),
        "is_answerable_gt": True,
        "correct": compute_exact(gold_answer, model_answer),
        "config": config,
        "mode": mode,
        "gold_indices": gold_indices,
    }

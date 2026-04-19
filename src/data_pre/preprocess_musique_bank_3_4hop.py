#!/usr/bin/env python3
"""
Preprocess MuSiQue dataset for 3-hop and 4-hop ordered experiments.
Preserves the reasoning chain order (G1 -> G2 -> ... -> Gk) and selects 18 total documents.
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List

from datasets import load_dataset

from bank_utils import (
    build_context_template,
    get_document_length,
    select_balanced_distractors as _select_balanced_distractors,
)


def _musique_para_length(paragraph: Dict) -> int:
    """Word count of a MuSiQue paragraph."""
    return get_document_length(paragraph.get("paragraph_text", ""))


def select_balanced_distractors(
    distractor_paragraphs: List[Dict],
    num_distractors: int,
    target_combined_length: int,
    tolerance: int = 400,
) -> List[Dict]:
    """Select MuSiQue distractors using balanced pairing (tolerance=400)."""
    return _select_balanced_distractors(
        distractor_paragraphs,
        num_needed=num_distractors,
        target_length=target_combined_length,
        get_length_fn=_musique_para_length,
        id_fn=lambda p: str(p.get("idx")),
        tolerance=tolerance,
    )


def create_document_dict(paragraph: Dict, is_gold: bool, position_index: int = 0) -> Dict:
    return {
        "title": paragraph.get("title", ""),
        "text": paragraph.get("paragraph_text", ""),
        "id": f"para_{paragraph.get('idx')}",
        "score": 1.0,
        "hasanswer": is_gold,
        "isgold": is_gold,
        "original_retrieval_index": position_index,
        "random_word_index": "beginning",
        "doc_metadata": {
            "paragraph_idx": paragraph.get("idx"),
            "title": paragraph.get("title", ""),
            "is_supporting": is_gold,
        },
    }


def create_ordered_bank_entry(example: Dict, num_hops: int) -> Dict:
    decomposition = example.get("question_decomposition", [])
    if len(decomposition) != num_hops:
        raise ValueError(f"Expected {num_hops} reasoning steps, found {len(decomposition)}")

    paragraphs = example.get("paragraphs", [])
    idx_to_para = {p.get("idx"): p for p in paragraphs}
    
    # Order gold docs based on decomposition
    gold_docs = []
    for step in decomposition:
        p_idx = step.get("paragraph_support_idx")
        if p_idx not in idx_to_para:
            raise ValueError(f"Paragraph idx {p_idx} not found in example {example.get('id')}")
        para = idx_to_para[p_idx]
        gold_docs.append(create_document_dict(para, is_gold=True, position_index=len(gold_docs)))

    distractor_paragraphs = [p for p in paragraphs if not p.get("is_supporting", False)]
    num_distractors = 18 - num_hops
    
    # Calculate target length for distraction balancing
    # For simplicity, use the average gold document length * 2 (mimicking the pair logic)
    avg_gold_len = sum(_musique_para_length(idx_to_para[step.get("paragraph_support_idx")]) for step in decomposition) / num_hops
    target_pair_len = int(avg_gold_len * 2)

    selected_distractors = select_balanced_distractors(
        distractor_paragraphs,
        num_distractors=num_distractors,
        target_combined_length=target_pair_len
    )

    distractor_docs = [
        create_document_dict(p, is_gold=False, position_index=i)
        for i, p in enumerate(selected_distractors)
    ]

    example_id = example.get("id", "")
    musique_ids = []
    if "__" in example_id:
        musique_ids = example_id.split("__", 1)[1].split("_")

    return {
        "question": example.get("question", ""),
        "answers": [example.get("answer", "")],
        "options": [],
        "gold_answer_idx": 0,
        "gold_docs": gold_docs,
        "distractor_docs": distractor_docs,
        "metadata": {
            "id": example_id,
            "musique_source_ids": musique_ids,
            "num_documents": 18,
            "format": "musique_bank_ordered",
            "dataset": f"MuSiQue-{num_hops}hop",
            "num_gold_docs": num_hops,
            "gold_doc_indices": list(range(num_hops)),
            "reasoning_chain": [step.get("question") for step in decomposition]
        },
        "context_template": build_context_template(18),
        "question_id": example_id,
    }


def main():
    parser = argparse.ArgumentParser(description="Ordered MuSiQue bank generator")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)

    print("Loading dataset...")
    dataset = load_dataset("Shahar6000/MoreDocsSameLen", split="train")

    for num_hops in [3, 4]:
        output_file = Path(args.output_dir) / f"musique_bank_{num_hops}hop_ordered_18docs.jsonl"
        print(f"\nProcessing {num_hops}-hop examples...")
        
        filtered_examples = []
        seen_source_ids = set()
        for ex in dataset:
            paras = ex.get("paragraphs", [])
            num_gold = sum(1 for p in paras if p.get("is_supporting", False))
            if num_gold == num_hops and len(paras) == 20:
                source_id = ex.get("id", "").split("__")[-1]
                if source_id not in seen_source_ids:
                    seen_source_ids.add(source_id)
                    filtered_examples.append(ex)

        print(f"Found {len(filtered_examples)} unique {num_hops}-hop examples.")
        
        written = 0
        with open(output_file, "w", encoding="utf-8") as fout:
            for ex in filtered_examples:
                try:
                    entry = create_ordered_bank_entry(ex, num_hops)
                    fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    written += 1
                except Exception as e:
                    print(f"Error at {ex.get('id')}: {e}")

        print(f"✅ Wrote {written} entries to {output_file}")


if __name__ == "__main__":
    main()

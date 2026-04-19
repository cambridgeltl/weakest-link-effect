#!/usr/bin/env python3
"""
Preprocess MuSiQue dataset (from MoreDocsSameLen) to create document bank format similar to NeoQA.

This script:
1. Loads the MuSiQue dataset from Hugging Face (Shahar6000/MoreDocsSameLen)
2. Filters for questions with 2 gold documents and 18 distractors (20 total paragraphs)
3. Selects 16 distractors based on token count similarity to gold documents
4. Converts paragraphs to document format compatible with NeoQA structure
5. Outputs in the same format as multiatten_bank_18docs.jsonl

The output format matches the NeoQA multiatten bank:
    {
        "question": str,
        "answers": list[str],
        "options": list[str] (if available),
        "gold_answer_idx": int (if available),
        "gold_docs": [... two doc dicts ...],
        "distractor_docs": [... 16 distractor doc dicts ...],
        "metadata": {...},
        "context_template": {... slot/bucket definitions ...}
    }
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List

from collections import defaultdict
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
    tolerance: int = 300,
) -> List[Dict]:
    """Select MuSiQue distractors using balanced pairing logic."""
    return _select_balanced_distractors(
        distractor_paragraphs,
        num_needed=num_distractors,
        target_length=target_combined_length,
        get_length_fn=_musique_para_length,
        id_fn=lambda p: str(p.get("idx")),
        tolerance=tolerance,
    )


def create_document_dict(paragraph: Dict, is_gold: bool, position_index: int = 0) -> Dict:
    """
    Create a document dictionary from a paragraph, matching NeoQA format.
    """
    doc_dict = {
        "title": paragraph.get("title", ""),
        "text": paragraph.get("paragraph_text", ""),
        "id": f"para_{paragraph.get('idx', position_index)}",
        "score": 1.0,
        "hasanswer": is_gold,
        "isgold": is_gold,
        "original_retrieval_index": position_index,
        "random_word_index": "beginning",  # Will be set based on position later
        "doc_metadata": {
            "paragraph_idx": paragraph.get("idx", position_index),
            "title": paragraph.get("title", ""),
            "is_supporting": paragraph.get("is_supporting", False),
        },
    }
    return doc_dict


def create_document_bank_entry(example: Dict, num_docs: int = 18) -> Dict:
    """
    Construct a reusable entry containing gold and distractor documents.
    
    Args:
        example: Example from MuSiQue dataset
        num_docs: Total docs (18: 2 gold + 16 distractors)
    
    Returns:
        Entry dict with golds, ordered distractors, metadata, template.
    """
    paragraphs = example.get("paragraphs", [])
    
    # Separate gold and distractor paragraphs
    gold_paragraphs = [p for p in paragraphs if p.get("is_supporting", False)]
    distractor_paragraphs = [p for p in paragraphs if not p.get("is_supporting", False)]
    
    if len(gold_paragraphs) != 2:
        raise ValueError(
            f"Expected 2 gold paragraphs, found {len(gold_paragraphs)} for question {example.get('id', 'unknown')}"
        )
    
    num_distractors = num_docs - 2  # 16 distractors
    if len(distractor_paragraphs) < num_distractors:
        raise ValueError(
            f"Not enough distractor paragraphs: need {num_distractors}, have {len(distractor_paragraphs)}"
        )
    
    # Calculate target length based on gold paragraphs
    gold_combined_length = sum(_musique_para_length(p) for p in gold_paragraphs)
    
    # Select 16 balanced distractors
    selected_distractors = select_balanced_distractors(
        distractor_paragraphs,
        num_distractors=num_distractors,
        target_combined_length=gold_combined_length,
        tolerance=300,
    )
    
    # Create document dicts
    # Gold documents are marked with isgold=True and hasanswer=True
    gold_docs = [
        create_document_dict(p, is_gold=True, position_index=i)
        for i, p in enumerate(gold_paragraphs)
    ]
    # Distractor documents are marked with isgold=False and hasanswer=False
    distractor_docs = [
        create_document_dict(p, is_gold=False, position_index=i)
        for i, p in enumerate(selected_distractors)
    ]
    
    # Gold document indices: positions 0 and 1 in gold_docs list
    # These will be inserted into the final document list at positions determined by inference code
    gold_doc_indices = [0, 1]  # Indices within the gold_docs list
    
    # Extract MuSiQue source IDs from the ID field
    example_id = example.get("id", "")
    musique_ids = []
    if "__" in example_id:
        id_parts = example_id.split("__", 1)
        if len(id_parts) > 1:
            musique_ids = id_parts[1].split("_")
    
    # Build entry
    # MuSiQue uses single string answer (not multiple choice like NeoQA)
    answer_str = example.get("answer", "")
    
    entry = {
        "question": example.get("question", ""),
        "answers": [answer_str],  # List format to match NeoQA structure
        "options": [],  # MuSiQue doesn't have multiple choice options
        "gold_answer_idx": 0,  # Not applicable for open-ended answers, but kept for format consistency
        "gold_docs": gold_docs,
        "distractor_docs": distractor_docs,
        "metadata": {
            "id": example_id,
            "rewritten_question": example.get("rewritten_question", ""),
            "has_answer": example.get("has_answer", False),
            "musique_source_ids": musique_ids,
            "num_documents": num_docs,
            "format": "musique_bank",
            "dataset": "MuSiQue",
            "answer_type": "open_ended",  # MuSiQue uses open-ended answers, not multiple choice
            "gold_doc_indices": gold_doc_indices,  # Indices [0, 1] within gold_docs list
            "num_gold_docs": 2,
            "num_distractor_docs": num_distractors,
        },
        "context_template": build_context_template(num_docs),
    }
    
    return entry


def main():
    parser = argparse.ArgumentParser(
        description="Create document bank from MuSiQue dataset (MoreDocsSameLen)"
    )
    parser.add_argument(
        "--dataset_name",
        default="Shahar6000/MoreDocsSameLen",
        help="Hugging Face dataset name (MoreDocsSameLen contains MuSiQue data)",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to process",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory to write the bank JSONL file",
    )
    parser.add_argument(
        "--num_docs",
        type=int,
        default=18,
        help="Number of documents the bank should support (default: 18)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for distractor shuffling",
    )

    args = parser.parse_args()

    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    output_file = Path(output_dir) / f"musique_bank_{args.num_docs}docs.jsonl"

    random.seed(args.seed)

    print("=" * 80)
    print("MUSIQUE DOCUMENT BANK")
    print("=" * 80)
    print(f"Dataset: {args.dataset_name} (split: {args.split})")
    print(f"Output file: {output_file}")
    print(f"Document count: {args.num_docs}")
    print("=" * 80)

    # Load dataset
    print("Loading dataset...")
    dataset = load_dataset(args.dataset_name, split=args.split)
    print(f"Loaded {len(dataset)} examples")

    # Filter for questions with 2 gold + 18 distractors (20 total)
    print("\nFiltering for questions with 2 gold + 18 distractors...")
    filtered_examples = []
    seen_source_ids = set()  # Track unique MuSiQue sources to deduplicate
    
    for ex in dataset:
        paragraphs = ex.get("paragraphs", [])
        num_gold = sum(1 for p in paragraphs if p.get("is_supporting", False))
        num_distractors = len(paragraphs) - num_gold
        if num_gold == 2 and num_distractors == 18 and len(paragraphs) == 20:
            # Extract MuSiQue source ID to deduplicate
            example_id = ex.get("id", "")
            if "__" in example_id:
                id_parts = example_id.split("__", 1)
                if len(id_parts) > 1:
                    # Use the part after "__" as the unique source identifier
                    source_id = id_parts[1]
                    if source_id not in seen_source_ids:
                        seen_source_ids.add(source_id)
                        filtered_examples.append(ex)
            else:
                # Fallback: use full ID if no "__" separator
                if example_id not in seen_source_ids:
                    seen_source_ids.add(example_id)
                    filtered_examples.append(ex)

    print(f"Found {len(filtered_examples)} unique examples with 2 gold + 18 distractors (deduplicated from {len([x for x in dataset if len(x.get('paragraphs', [])) == 20 and sum(1 for p in x.get('paragraphs', []) if p.get('is_supporting', False)) == 2])} total)")

    # Process each example
    written = 0
    errors = 0

    with open(output_file, "w", encoding="utf-8") as fout:
        for idx, example in enumerate(filtered_examples):
            if idx % 100 == 0:
                print(f"Processing example {idx}/{len(filtered_examples)}")

            try:
                entry = create_document_bank_entry(example, args.num_docs)
            except ValueError as exc:
                print(f"  Skipping example {example.get('id', 'unknown')}: {exc}")
                errors += 1
                continue

            # Include question_id at top-level for convenience
            entry["question_id"] = example.get("id", "")

            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
            written += 1

    print("-" * 80)
    print(f"✅ Completed. Wrote {written} entries to {output_file}")
    if errors > 0:
        print(f"⚠️  Skipped {errors} examples due to errors")


if __name__ == "__main__":
    main()


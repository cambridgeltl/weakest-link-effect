#!/usr/bin/env python3
"""Generate a reusable document bank for multi-attention spread experiments.

This script mirrors the selection logic from `neoqa_utils.py`
but stores, for each question, the gold documents and the ordered distractor
documents separately. A lightweight `context_template` describes how the
18-document layout is partitioned into beginning/midsection/tail buckets, so
inference code can insert gold documents into arbitrary slots without
regenerating data.

Output format (one JSON object per line):
    {
        "question": str,
        "answers": list[str],
        "options": list[str],
        "gold_answer_idx": int,
        "gold_docs": [... two doc dicts ...],
        "distractor_docs": [... ordered distractor dicts ...],
        "metadata": {... original NeoQA metadata ...},
        "context_template": {... slot/bucket definitions ...}
    }

Usage example:
    python preprocess_neoqa_bank.py \
        --data_path ~/code/weakest-link-effect/dataset/neoqa_context-ablation \
        --output_dir ~/code/weakest-link-effect/dataset/processed_neoqa_multiatten_bank \
        --num_docs 18
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List

# Ensure sibling module is importable without package installs.
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in os.sys.path:
    os.sys.path.append(str(CURRENT_DIR))

from bank_utils import build_context_template  # noqa: E402
from neoqa_utils import (  # noqa: E402
    create_single_document_dict,
    identify_gold_and_distractor_documents,
    load_context_ablation_data,
    select_balanced_distractors_from_pairs,
)


def create_document_bank_entry(
    question_instances: List[Dict],
    num_docs: int,
) -> Dict:
    """Construct a reusable entry containing gold and distractor documents.

    Identifies 2 golds; selects balanced distractors to match combined gold length.
    Pulls question/options from 82-doc instance for consistency.

    Args:
        question_instances: List of instances across doc counts.
        num_docs: Total docs (determines num_distractors = num_docs - 2).

    Returns:
        Entry dict with golds, ordered distractors, metadata, template.

    Raises:
        ValueError: If !=2 golds or insufficient distractors.
    """
    gold_documents, distractor_documents = identify_gold_and_distractor_documents(
        question_instances
    )

    if len(gold_documents) != 2:
        raise ValueError(
            f"Expected 2 gold documents, found {len(gold_documents)} for question"
        )

    num_distractors = num_docs - 2
    if len(distractor_documents) < num_distractors:
        raise ValueError(
            "Not enough distractor documents available: "
            f"need {num_distractors}, have {len(distractor_documents)}"
        )

    # Balanced selection matches the paired logic used in the fixed datasets.
    gold_combined_length = 0
    for doc in gold_documents:
        gold_dict = create_single_document_dict(doc, is_gold=True)
        gold_combined_length += len(gold_dict["text"].split())  # Token count via words

    # Select distractors to approximate gold total length (tolerance=300)
    selected_distractors = select_balanced_distractors_from_pairs(
        distractor_documents,
        num_distractors=num_distractors,
        target_combined_length=gold_combined_length,
        tolerance=300,
    )

    # Prepare document dicts. We keep selection order; inference will assign slots.
    gold_docs = [create_single_document_dict(doc, is_gold=True) for doc in gold_documents]
    distractor_docs = [
        create_single_document_dict(doc, is_gold=False) for doc in selected_distractors
    ]

    # Use the 82-document instance to pull question, options, metadata.
    eighty_two_instance = next(
        inst for inst in question_instances if inst.get("num_documents") == 82
    )

    entry = {
        "question": eighty_two_instance.get("question", ""),
        "answers": [eighty_two_instance.get("gold_answer", "")],
        "options": eighty_two_instance.get("options", []),
        "gold_answer_idx": eighty_two_instance.get("gold_answer_idx", 0),
        "gold_docs": gold_docs,
        "distractor_docs": distractor_docs,
        "metadata": {
            "category": eighty_two_instance.get("category", ""),
            "question_id": eighty_two_instance.get("question_id", ""),
            "parent_question_id": eighty_two_instance.get("parent_question_id"),
            "question_family_id": eighty_two_instance.get("question_family_id", ""),
            "timeline_id": eighty_two_instance.get("timeline_id", ""),
            "answerable": eighty_two_instance.get("answerable", ""),
            "instance_id": eighty_two_instance.get("instance_id", ""),
            "date": eighty_two_instance.get("date", ""),
            "num_documents": num_docs,
            "format": "untied_multiatten_bank",
        },
        "context_template": build_context_template(num_docs),
    }

    return entry


def main():
    parser = argparse.ArgumentParser(
        description="Create document bank for multi-attention spread experiments"
    )
    parser.add_argument(
        "--data_path",
        default="~/code/weakest-link-effect/dataset/neoqa_context-ablation",
        help="Path to the context-ablation dataset",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory to write the bank JSONL file",
    )
    parser.add_argument(
        "--num_docs",
        type=int,
        choices=[6, 18],
        default=18,
        help="Number of documents the bank should support",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for distractor shuffling",
    )

    args = parser.parse_args()

    data_path = os.path.expanduser(args.data_path)
    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    output_file = Path(output_dir) / f"multiatten_bank_{args.num_docs}docs.jsonl"

    random.seed(args.seed)

    print("=" * 80)
    print("NEOQA MULTI-ATTENTION DOCUMENT BANK")
    print("=" * 80)
    print(f"Data path: {data_path}")
    print(f"Output file: {output_file}")
    print(f"Document count: {args.num_docs}")
    print("=" * 80)

    question_groups, _ = load_context_ablation_data(data_path)

    total_questions = len(question_groups)
    written = 0

    with open(output_file, "w", encoding="utf-8") as fout:
        for idx, (question_id, instances) in enumerate(question_groups.items()):
            if idx % 50 == 0:
                print(f"Processing question {idx}/{total_questions}")

            try:
                entry = create_document_bank_entry(instances, args.num_docs)
            except ValueError as exc:
                print(f"  Skipping question {question_id}: {exc}")
                continue

            # Include question_id at top-level for convenience.
            entry["question_id"] = question_id

            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
            written += 1

    print("-" * 80)
    print(f"✅ Completed. Wrote {written} entries to {output_file}")


if __name__ == "__main__":
    main()



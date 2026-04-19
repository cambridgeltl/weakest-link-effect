#!/usr/bin/env python3
"""
Preprocess 2WikiMultiHopQA dataset to create document bank format for MFAI experiments.

This script handles the 2-hop question types (comparison, compositional, inference).
Each type is saved to a separate output file.

Source: baseline/long-context-multihop/data/base/2wiki_2ndhalfvalid_adtldocs.json

Output format matches the MuSiQue bank format used by the MFAI inference pipeline:
    {
        "question": str,
        "answers": list[str],
        "gold_docs": [... two doc dicts ...],
        "distractor_docs": [... 16 distractor doc dicts ...],
        "metadata": {...},
        "context_template": {... slot/bucket definitions ...},
        "question_id": str
    }
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List

from bank_utils import (
    build_context_template,
    get_document_length,
    select_balanced_distractors as _select_balanced_distractors,
)


# ──────────────────────── Utility functions ────────────────────────

def _twowiki_doc_length(doc: Dict) -> int:
    """Word count of a 2Wiki document."""
    return get_document_length(doc["text"])


def select_balanced_distractors(
    distractor_docs: List[Dict],
    num_distractors: int,
    target_combined_length: int,
    tolerance: int = 500,
) -> List[Dict]:
    """Select 2Wiki distractors using balanced pairing (tolerance=500)."""
    return _select_balanced_distractors(
        distractor_docs,
        num_needed=num_distractors,
        target_length=target_combined_length,
        get_length_fn=_twowiki_doc_length,
        id_fn=lambda d: d["id"],
        tolerance=tolerance,
    )


# ──────────────────────── Document creation ────────────────────────

def create_document_dict(title: str, paragraph_text: str, is_gold: bool, position_index: int) -> Dict:
    """Create a document dictionary matching the MFAI bank format."""
    return {
        "title": title,
        "text": paragraph_text,
        "id": f"2wiki_doc_{position_index}",
        "score": 1.0,
        "hasanswer": is_gold,
        "isgold": is_gold,
        "original_retrieval_index": position_index,
        "random_word_index": "beginning",
        "doc_metadata": {
            "title": title,
            "is_supporting": is_gold,
        },
    }


# ──────────────────────── Entry creation ────────────────────────

def convert_2wiki_docs(raw_doc_dict: Dict, is_gold: bool) -> List[Dict]:
    """
    Convert 2Wiki format {title: [t1,t2,...], paragraph: [p1,p2,...]}
    into a list of individual document dicts.
    """
    titles = raw_doc_dict["title"]
    paragraphs = raw_doc_dict["paragraph"]
    docs = []
    for i, (title, para) in enumerate(zip(titles, paragraphs)):
        docs.append(create_document_dict(title, para, is_gold, i))
    return docs


def create_bank_entry(idx: int, data: Dict, num_docs: int = 18) -> Dict:
    """
    Build a bank entry for a single 2-hop question (2 gold + 16 distractors).
    """
    question = data["question"][str(idx)]
    answer = data["answer"][str(idx)]
    qtype = data["type"][str(idx)]
    qid = data["_id"][str(idx)]

    # Convert raw docs to individual document dicts
    gold_docs = convert_2wiki_docs(data["gold_docs"][str(idx)], is_gold=True)
    all_distractor_docs = convert_2wiki_docs(data["distractor_docs"][str(idx)], is_gold=False)

    num_gold = len(gold_docs)
    num_distractors = num_docs - num_gold  # 18 - 2 = 16

    # Calculate target length for balanced pairing
    gold_combined_length = sum(_twowiki_doc_length(d) for d in gold_docs)

    # Select balanced distractors
    selected_distractors = select_balanced_distractors(
        all_distractor_docs,
        num_distractors=num_distractors,
        target_combined_length=gold_combined_length,
        tolerance=500,
    )

    return {
        "question": question,
        "answers": [answer],
        "options": [],
        "gold_answer_idx": 0,
        "gold_docs": gold_docs,
        "distractor_docs": selected_distractors,
        "metadata": {
            "_id": qid,
            "type": qtype,
            "dataset": "2WikiMultiHopQA",
            "num_documents": num_docs,
            "format": "2wiki_bank",
            "answer_type": "open_ended",
            "num_gold_docs": num_gold,
            "num_distractor_docs": len(selected_distractors),
            "gold_doc_indices": list(range(num_gold)),
        },
        "context_template": build_context_template(num_docs),
        "question_id": qid,
    }


# ──────────────────────── Main ────────────────────────

TWO_HOP_TYPES = ["comparison", "compositional", "inference"]


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess 2WikiMultiHopQA 2-hop questions into MFAI bank format"
    )
    parser.add_argument(
        "--input_path",
        default="baseline/long-context-multihop/data/base/2wiki_2ndhalfvalid_adtldocs.json",
        help="Path to the 2Wiki JSON data file",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory to write the bank JSONL files",
    )
    parser.add_argument(
        "--num_docs",
        type=int,
        default=18,
        help="Total number of documents per entry (default: 18)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for distractor shuffling",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)

    print("=" * 80)
    print("2WikiMultiHopQA — 2-Hop Document Bank Preprocessor")
    print("=" * 80)
    print(f"Input: {args.input_path}")
    print(f"Output dir: {args.output_dir}")
    print(f"Document count: {args.num_docs}")
    print("=" * 80)

    # Load data
    print("\nLoading dataset...")
    with open(args.input_path, "r") as f:
        data = json.load(f)
    n = len(data["question"])
    print(f"Loaded {n} total questions")

    # Group question indices by type
    type_indices = {t: [] for t in TWO_HOP_TYPES}
    for i in range(n):
        qtype = data["type"][str(i)]
        if qtype in TWO_HOP_TYPES:
            type_indices[qtype].append(i)

    # Process each type
    for qtype in TWO_HOP_TYPES:
        indices = type_indices[qtype]
        output_file = Path(args.output_dir) / f"2wiki_bank_{qtype}_{args.num_docs}docs.jsonl"

        print(f"\n{'─' * 60}")
        print(f"Processing type: {qtype} ({len(indices)} questions)")
        print(f"Output: {output_file}")

        written = 0
        errors = 0

        with open(output_file, "w", encoding="utf-8") as fout:
            for count, idx in enumerate(indices):
                if count % 500 == 0:
                    print(f"  Processing {count}/{len(indices)}...")

                try:
                    entry = create_bank_entry(idx, data, args.num_docs)
                    fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    written += 1
                except Exception as e:
                    print(f"  Error at question {idx} (_id={data['_id'][str(idx)]}): {e}")
                    errors += 1

        print(f"  ✅ Wrote {written} entries to {output_file}")
        if errors > 0:
            print(f"  ⚠️  Skipped {errors} questions due to errors")

    print(f"\n{'=' * 80}")
    print("Done!")


if __name__ == "__main__":
    main()

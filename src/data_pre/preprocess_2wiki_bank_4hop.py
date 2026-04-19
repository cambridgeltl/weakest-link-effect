#!/usr/bin/env python3
"""
Preprocess 2WikiMultiHopQA dataset — 4-hop (bridge_comparison) questions.

Keeps all 4 gold documents separate: 4 gold + 14 distractors = 18 docs.
This mirrors the approach in preprocess_musique_bank_3_4hop.py.

Source: baseline/long-context-multihop/data/base/2wiki_2ndhalfvalid_adtldocs.json

Output: dataset/processed_2wiki_bank/2wiki_bank_bridge_comparison_18docs.jsonl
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


def create_bank_entry_4hop(idx: int, data: Dict, num_docs: int = 18) -> Dict:
    """
    Build a bank entry for a single 4-hop bridge_comparison question.
    Keeps all 4 gold docs separate: 4 gold + 14 distractors = 18 docs.
    """
    question = data["question"][str(idx)]
    answer = data["answer"][str(idx)]
    qtype = data["type"][str(idx)]
    qid = data["_id"][str(idx)]

    # Convert raw docs
    gold_docs = convert_2wiki_docs(data["gold_docs"][str(idx)], is_gold=True)
    all_distractor_docs = convert_2wiki_docs(data["distractor_docs"][str(idx)], is_gold=False)

    num_gold = len(gold_docs)  # 4
    num_distractors = num_docs - num_gold  # 18 - 4 = 14

    # Calculate target length for balanced pairing
    # Use average gold doc length * 2 (for pair matching)
    avg_gold_len = sum(_twowiki_doc_length(d) for d in gold_docs) / num_gold
    target_pair_len = int(avg_gold_len * 2)

    # Select balanced distractors
    selected_distractors = select_balanced_distractors(
        all_distractor_docs,
        num_distractors=num_distractors,
        target_combined_length=target_pair_len,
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
            "format": "2wiki_bank_4hop",
            "answer_type": "open_ended",
            "num_gold_docs": num_gold,
            "num_distractor_docs": len(selected_distractors),
            "gold_doc_indices": list(range(num_gold)),
        },
        "context_template": build_context_template(num_docs),
        "question_id": qid,
    }


# ──────────────────────── Main ────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess 2WikiMultiHopQA 4-hop (bridge_comparison) into MFAI bank format"
    )
    parser.add_argument(
        "--input_path",
        default="baseline/long-context-multihop/data/base/2wiki_2ndhalfvalid_adtldocs.json",
        help="Path to the 2Wiki JSON data file",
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
    print("2WikiMultiHopQA — 4-Hop (bridge_comparison) Document Bank Preprocessor")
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

    # Filter for bridge_comparison type
    bridge_indices = [
        i for i in range(n) if data["type"][str(i)] == "bridge_comparison"
    ]
    print(f"Found {len(bridge_indices)} bridge_comparison questions")

    output_file = Path(args.output_dir) / f"2wiki_bank_bridge_comparison_{args.num_docs}docs.jsonl"

    written = 0
    errors = 0

    with open(output_file, "w", encoding="utf-8") as fout:
        for count, idx in enumerate(bridge_indices):
            if count % 500 == 0:
                print(f"  Processing {count}/{len(bridge_indices)}...")

            try:
                entry = create_bank_entry_4hop(idx, data, args.num_docs)
                fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
                written += 1
            except Exception as e:
                print(f"  Error at question {idx} (_id={data['_id'][str(idx)]}): {e}")
                errors += 1

    print(f"\n✅ Wrote {written} entries to {output_file}")
    if errors > 0:
        print(f"⚠️  Skipped {errors} questions due to errors")

    print(f"\n{'=' * 80}")
    print("Done!")


if __name__ == "__main__":
    main()

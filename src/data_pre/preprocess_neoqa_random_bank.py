#!/usr/bin/env python3
"""Generate a document bank for multi-attention experiments with cross-timeline distractors.

This script selects gold documents for each question and then picks distractors from 
DIFFERENT timelines to ensure that the context contains unrelated background information.
It maintains the length-balancing logic to ensure fair comparison.

Output format (one JSON object per line):
    {
        "question": str,
        "answers": list[str],
        "options": list[str],
        "gold_answer_idx": int,
        "gold_docs": [... two doc dicts ...],
        "distractor_docs": [... ordered distractor dicts ...],
        "metadata": {... original NeoQA metadata, format="random_bank" ...},
        "context_template": {... slot/bucket definitions ...}
    }
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple, Set
from collections import defaultdict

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
    _neoqa_doc_length as get_document_length,
)

def get_global_distractor_pool(question_groups: Dict[str, List[Dict]]) -> Dict[str, List[Dict]]:
    """Build a global pool of distractor documents grouped by timeline_id."""
    pool = defaultdict(list)
    seen_article_ids = set()
    
    print("Building global distractor pool...")
    for question_id, instances in question_groups.items():
        gold_docs, distractor_docs = identify_gold_and_distractor_documents(instances)
        # Note: In NeoQA context-ablation, distractors for one question 
        # might be gold docs for another, but we only want to use them as distractors
        # if they are from a DIFFERENT timeline.
        
        # We can treat ALL documents as potential distractors for questions in OTHER timelines.
        # To be safe and consistent with the original pool, we use any doc in the 82-doc instances.
        eighty_two_instance = next(
            (inst for inst in instances if inst.get("num_documents") == 82), None
        )
        if not eighty_two_instance:
            continue
            
        timeline_id = eighty_two_instance.get("timeline_id", "unknown")
        for doc in eighty_two_instance.get("news_articles", []):
            article_id = doc.get("article_id")
            if article_id not in seen_article_ids:
                pool[timeline_id].append(doc)
                seen_article_ids.add(article_id)
                
    print(f"Pool built with {len(pool)} timelines and {len(seen_article_ids)} unique documents.")
    return pool

def create_random_bank_entry(
    question_id: str,
    instances: List[Dict],
    global_pool: Dict[str, List[Dict]],
    num_docs: int,
) -> Dict:
    """Construct an entry with gold docs from current timeline and distractors from OTHER timelines."""
    # Identify gold docs for this specific question
    gold_documents, _ = identify_gold_and_distractor_documents(instances)
    if len(gold_documents) != 2:
        raise ValueError(f"Expected 2 gold docs, found {len(gold_documents)}")

    # Get metadata from 82-doc instance
    eighty_two_instance = next(
        inst for inst in instances if inst.get("num_documents") == 82
    )
    current_timeline = eighty_two_instance.get("timeline_id")
    
    # Collect distractors from all timelines EXCEPT the current one
    alien_distractors = []
    for timeline_id, docs in global_pool.items():
        if timeline_id != current_timeline:
            alien_distractors.extend(docs)
            
    num_needed = num_docs - 2
    if len(alien_distractors) < num_needed:
        raise ValueError(f"Not enough alien distractors: need {num_needed}, have {len(alien_distractors)}")

    # Calculate combined gold length for balancing
    gold_combined_length = get_document_length(gold_documents[0]) + get_document_length(gold_documents[1])
    
    # Select balanced distractors from the alien pool
    selected_distractors = select_balanced_distractors_from_pairs(
        alien_distractors,
        num_distractors=num_needed,
        target_combined_length=gold_combined_length,
        tolerance=300,
    )

    # Prepare document dicts (removing entity IDs happen inside create_single_document_dict)
    gold_docs = [create_single_document_dict(doc, is_gold=True) for doc in gold_documents]
    distractor_docs = [
        create_single_document_dict(doc, is_gold=False) for doc in selected_distractors
    ]

    entry = {
        "question": eighty_two_instance.get("question", ""),
        "answers": [eighty_two_instance.get("gold_answer", "")],
        "options": eighty_two_instance.get("options", []),
        "gold_answer_idx": eighty_two_instance.get("gold_answer_idx", 0),
        "gold_docs": gold_docs,
        "distractor_docs": distractor_docs,
        "metadata": {
            "category": eighty_two_instance.get("category", ""),
            "question_id": question_id,
            "parent_question_id": eighty_two_instance.get("parent_question_id"),
            "question_family_id": eighty_two_instance.get("question_family_id", ""),
            "timeline_id": current_timeline,
            "answerable": eighty_two_instance.get("answerable", ""),
            "instance_id": eighty_two_instance.get("instance_id", ""),
            "date": eighty_two_instance.get("date", ""),
            "num_documents": num_docs,
            "format": "random_bank",
        },
        "context_template": build_context_template(num_docs),
        "question_id": question_id,
    }
    return entry

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="~/code/weakest-link-effect/dataset/neoqa_context-ablation")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_docs", type=int, choices=[6, 18], default=18)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    data_path = os.path.expanduser(args.data_path)
    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    output_file = Path(output_dir) / f"neoqa_random_bank_{args.num_docs}docs.jsonl"

    # Load data
    question_groups, _ = load_context_ablation_data(data_path)
    
    # Build global document pool
    global_pool = get_global_distractor_pool(question_groups)
    
    total_questions = len(question_groups)
    written = 0
    print(f"Processing {total_questions} questions...")
    
    with open(output_file, "w", encoding="utf-8") as fout:
        for idx, (question_id, instances) in enumerate(question_groups.items()):
            if idx % 50 == 0:
                print(f"  {idx}/{total_questions}")
            
            try:
                entry = create_random_bank_entry(question_id, instances, global_pool, args.num_docs)
                fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
                written += 1
            except ValueError as e:
                print(f"  Skipping {question_id}: {e}")
                
    print(f"Done. Wrote {written} entries to {output_file}")

if __name__ == "__main__":
    main()

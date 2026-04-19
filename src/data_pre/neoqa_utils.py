"""NeoQA-specific utilities for document bank preprocessing.

Provides functions for loading the NeoQA context-ablation dataset,
identifying gold/distractor documents, entity ID removal, and
document dict creation. Used by the NeoQA bank and random bank scripts.
"""

import re
from collections import defaultdict
from typing import Dict, List, Tuple

from datasets import load_from_disk

from bank_utils import (
    get_document_length,
    select_balanced_distractors,
)

_ENTITY_ID_RE = re.compile(r'\{([^|]+)\|(?:[A-Z]+(?:-\d+)?,?)+\}')


def remove_entity_ids(text: str) -> str:
    """Remove entity IDs from text, matching the official NeoQA baseline.

    Converts ``{Drenvale Institute|ORGANIZATION-1}`` to
    ``Drenvale Institute``.
    """
    return _ENTITY_ID_RE.sub(r'\1', text)


def load_context_ablation_data(data_path: str) -> Tuple[Dict[str, List[Dict]], List[Dict]]:
    """Load the context-ablation dataset and organize by question_id."""
    print(f"Loading context-ablation dataset from {data_path}")
    dataset = load_from_disk(data_path)

    # Filter for answerable-sufficient questions
    answerable_sufficient = [
        ex for ex in dataset['test']
        if ex.get("answerable") == "answerable-sufficient"
    ]

    print(f"Found {len(answerable_sufficient)} answerable-sufficient instances")

    # Group by question_id
    question_groups = defaultdict(list)
    for instance in answerable_sufficient:
        question_id = instance.get("question_id")
        question_groups[question_id].append(instance)

    print(f"Found {len(question_groups)} unique questions")

    return dict(question_groups), answerable_sufficient


def get_gold_documents_from_2doc_instance(two_doc_instance: Dict) -> List[str]:
    """Extract article IDs from the 2-document instance (these are the gold documents)."""
    news_articles = two_doc_instance.get("news_articles", [])
    gold_article_ids = [article.get("article_id") for article in news_articles]
    return gold_article_ids


def get_all_documents_from_82doc_instance(eighty_two_doc_instance: Dict) -> List[Dict]:
    """Get all documents from the 82-document instance."""
    return eighty_two_doc_instance.get("news_articles", [])


def identify_gold_and_distractor_documents(question_instances: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """For a given question, identify gold and distractor documents.

    Returns (gold_documents, distractor_documents).
    """
    two_doc_instance = None
    eighty_two_doc_instance = None

    for instance in question_instances:
        if instance.get("num_documents") == 2:
            two_doc_instance = instance
        elif instance.get("num_documents") == 82:
            eighty_two_doc_instance = instance

    if not two_doc_instance or not eighty_two_doc_instance:
        print("Warning: Missing required instances for question")
        return [], []

    gold_article_ids = get_gold_documents_from_2doc_instance(two_doc_instance)
    all_documents = get_all_documents_from_82doc_instance(eighty_two_doc_instance)

    gold_documents = []
    distractor_documents = []

    for doc in all_documents:
        article_id = doc.get("article_id")
        if article_id in gold_article_ids:
            gold_documents.append(doc)
        else:
            distractor_documents.append(doc)

    return gold_documents, distractor_documents


def _neoqa_doc_length(doc: Dict) -> int:
    """Word count of a NeoQA article (passages joined)."""
    return get_document_length(" ".join(doc.get("passages", [])))


def create_single_document_dict(doc: Dict, is_gold: bool = False, position_index: int = 0) -> Dict:
    """Create a single document dictionary with entity preprocessing applied."""
    doc_text = " ".join(doc.get("passages", []))
    doc_title = doc.get('headline', '')

    processed_title = remove_entity_ids(doc_title)
    processed_text = remove_entity_ids(doc_text)

    single_doc = {
        "title": processed_title,
        "text": processed_text,
        "id": doc.get('article_id', ''),
        "score": 1.0,
        "hasanswer": is_gold,
        "isgold": is_gold,
        "original_retrieval_index": position_index,
        "random_word_index": "beginning",
        "doc_metadata": {
            "article_id": doc.get("article_id", ""),
            "headline": doc.get("headline", ""),
            "date": doc.get("date", ""),
            "event_id": doc.get("event_id", ""),
            "num_passages": len(doc.get("passages", []))
        }
    }
    return single_doc


def select_balanced_distractors_from_pairs(
    distractor_documents: List[Dict],
    num_distractors: int,
    target_combined_length: int,
    tolerance: int = 300,
) -> List[Dict]:
    """Select NeoQA distractors using balanced pairing logic.

    Thin wrapper around ``bank_utils.select_balanced_distractors``
    with NeoQA-specific length and ID extraction.
    """
    return select_balanced_distractors(
        distractor_documents,
        num_needed=num_distractors,
        target_length=target_combined_length,
        get_length_fn=_neoqa_doc_length,
        id_fn=lambda d: d.get("article_id", ""),
        tolerance=tolerance,
    )

#!/usr/bin/env python3
"""
NeoQA-style prompting utilities for multiple choice questions

This module provides functions to format prompts in NeoQA style with:
- News articles formatting
- Multiple choice options in [1] format
- Answer extraction instructions
"""

import pathlib
from typing import List, Optional
from pydantic.dataclasses import dataclass


# NeoQA prompt templates live under src/infer/prompts/neoqa/.
# Moved from src/utils/prompt_temp/mcq/ for consistency with src/infer/prompts/musique.json.
PROMPTS_ROOT = (pathlib.Path(__file__).parent.parent / "infer" / "prompts" / "neoqa").resolve()

@dataclass(frozen=True)
class Document:
    title: str
    text: str
    date: str = None
    id: Optional[str] = None
    score: Optional[float] = None
    hasanswer: Optional[bool] = None
    isgold: Optional[bool] = None
    original_retrieval_index: Optional[int] = None
    random_word_index: Optional[str] = None
    date: Optional[str] = None  # Date of the news article


def format_documents_neoqa(documents: List[Document]) -> str:
    """
    Format documents in NeoQA style for news articles section, including dates.
    
    Args:
        documents: List of Document objects
        include_dates: If True and dates are available, include dates in NeoQA format.
                      If False, use simple Title\\nText format.
        
    Returns:
        Formatted string of news articles
    """
    if not documents:
        return (
            "No news articles are provided for this question. "
            "Answer using prior knowledge and the answer options only."
        )

    formatted_articles = []
    for doc in documents:
        # Format: <article>\n<title>Title</title>\n<date>Date</date>\n<text>Text</text>\n</article>
        article = f"<article>\n<title>{doc.title}</title>\n<date>{doc.date}</date>\n<text>{doc.text}</text>\n</article>"

        formatted_articles.append(article)
    
    return "\n\n".join(formatted_articles)


def format_options_neoqa(options: List[str]) -> str:
    """
    Format answer options in NeoQA style [1] format.
    
    Args:
        options: List of option texts
        
    Returns:
        Formatted string of options
    """
    formatted_options = []
    for idx, option in enumerate(options, start=1):
        formatted_options.append(f"[{idx}] {option}")
    
    return "\n".join(formatted_options)


def get_neoqa_prompt(
    question: str,
    documents: List[Document],
    options: List[str],
    task_instruction: str = "last-line-instructions-1",
    attention_instruction: Optional[str] = None,
    question_date: Optional[str] = None  # Date when the question is asked
) -> str:
    """
    Generate NeoQA-style prompt for multiple choice questions.
    
    Args:
        question: The question text
        documents: List of Document objects
        options: List of answer options
        task_instruction: Type of prompt (e.g., "last-line-instructions-1", "last-line-instructions-2", "last-line-instructions-5")
        attention_instruction: Optional attention instruction to add
        question_date: Optional date when the question is asked.
                      Only included if provided AND the template has a {date} placeholder.
        
    Returns:
        Formatted prompt string
    """
    if not question:
        raise ValueError(f"Provided `question` must be truthy, got: {question}")
    if not options:
        raise ValueError(f"Provided `options` must be truthy, got: {options}")
    
    task_instruction_file = f"{task_instruction}.txt"
    
    # Load prompt template
    prompt_template_path = PROMPTS_ROOT / task_instruction_file
    with open(prompt_template_path) as f:
        prompt_template = f.read().rstrip("\n")
    
    
    # Format documents and options
    formatted_articles = format_documents_neoqa(documents)
    formatted_options = format_options_neoqa(options)
    
    # If attention instruction is provided, add it before the News Articles section
    if attention_instruction:
        prompt_template = prompt_template.replace(
            "News Articles:",
            f"{attention_instruction}\n\nNews Articles:"
        )
    
    # Check if template uses {{PLACEHOLDER}} format (double braces) or {placeholder} format
    uses_double_braces = "{{NEWS_ARTICLES}}" in prompt_template or "{{QUESTION}}" in prompt_template
    has_date_placeholder = "{{DATE}}" in prompt_template or "{date}" in prompt_template
    
    # Fill in the template - handle both {{PLACEHOLDER}} and {placeholder} formats
    if uses_double_braces:
        # Template uses {{PLACEHOLDER}} format (original NeoQA style)
        date_str = question_date if (has_date_placeholder and question_date) else ""
        prompt = prompt_template.replace("{{NEWS_ARTICLES}}", formatted_articles)
        prompt = prompt.replace("{{QUESTION}}", question)
        prompt = prompt.replace("{{ANSWERS}}", formatted_options)
        if has_date_placeholder:
            prompt = prompt.replace("{{DATE}}", date_str)
        
        # Also handle lowercase format for compatibility (in case template mixes formats)
        prompt = prompt.replace("{news_articles}", formatted_articles)
        prompt = prompt.replace("{question}", question)
        prompt = prompt.replace("{answer_options}", formatted_options)
        if has_date_placeholder:
            prompt = prompt.replace("{date}", date_str)
    else:
        # Template uses {placeholder} format (current templates)
        if has_date_placeholder:
            date_str = question_date if question_date else ""
            prompt = prompt_template.format(
                news_articles=formatted_articles,
                question=question,
                answer_options=formatted_options,
                date=date_str
            )
        else:
            # Template doesn't have date placeholder - format without date
            prompt = prompt_template.format(
                news_articles=formatted_articles,
                question=question,
                answer_options=formatted_options
            )
    
    return prompt


def get_neoqa_prompt_with_attention(
    question: str,
    documents: List[Document],
    options: List[str],
    attention_to: str,  # "beginning", "midsection", "tail", or "na"
    task_instruction: str = "basic",
    question_date: Optional[str] = None  # Date when the question is asked
) -> str:
    """
    Generate NeoQA-style prompt with optional attention instruction.
    
    Args:
        question: The question text
        documents: List of Document objects
        options: List of answer options
        attention_to: Position to attend to ("beginning", "midsection", "tail", or "na")
        task_instruction: Type of prompt ("basic", "cot", or "detailed")
        
    Returns:
        Formatted prompt string
    """
    # Generate attention instruction if needed
    attention_instruction = None
    if attention_to != "na":
        attention_instruction = (
            f"The answer is in the {attention_to} part of the news articles. "
            f"Use the information from the {attention_to} part of the news articles as the main reference."
        )
    
    return get_neoqa_prompt(
        question=question,
        documents=documents,
        options=options,
        task_instruction=task_instruction,
        attention_instruction=attention_instruction,
        question_date=question_date
    )


# Model-specific prompt type mapping (from local_model.md)

# ours:, mapping using short names
# "Qwen3-8B-think": "last-line-instructions-5", BUT for now we use "last-line-instructions-1"
MODEL_PROMPT_MAPPING = {  
    "Qwen3-8B": "last-line-instructions-1",
    "Qwen2.5-7B-Instruct": "last-line-instructions-2",
    "Qwen2.5-14B-Instruct": "last-line-instructions-1",
    "Phi-3-mini-instruct": "last-line-instructions-1",
    "Llama-3.1-8B-Instruct": "last-line-instructions-2",
    "Ministral-8B-Instruct": "last-line-instructions-1",
    "Qwen3-4B-Thinking": "last-line-instructions-2-no-reasoning",
    "Qwen3-4B-Instruct": "last-line-instructions-3",
}

# deprecated, this is NeoQA's default prompt type mapping
# MODEL_PROMPT_MAPPING = {
#     "Qwen/Qwen3-8B": "detailed",  # prompt-5
#     "Qwen/Qwen2.5-7B-Instruct": "detailed",  # prompt-5
#     "Qwen/Qwen2.5-14B-Instruct": "detailed",  # prompt-5
#     "Qwen/Qwen2.5-32B-Instruct": "basic",  # prompt-1
#     "microsoft/Phi-3-mini-128k-instruct": "detailed",  # prompt-5
#     "microsoft/Phi-3-small-128k-instruct": "basic",  # prompt-1
#     "microsoft/Phi-3-medium-128k-instruct": "detailed",  # prompt-5
#     "microsoft/Phi-3.5-MoE-instruct": "detailed",  # prompt-5
#     "microsoft/Phi-4": "basic",  # prompt-1 (assumed)
# }


def get_model_task_instruction(model_name: str) -> str:
    """
    Get the recommended prompt type for a given model.
    
    Args:
        model_name: Hugging Face model name/path
        
    Returns:
        Prompt type ("basic", "cot", or "detailed")
    """
    return MODEL_PROMPT_MAPPING.get(model_name, "last-line-instructions-1") #previous default was "basic"


if __name__ == "__main__":
    # Test the prompt generation
    test_docs = [
        Document(
            title="Test Article 1",
            text="This is the content of the first test article.",
            random_word_index="beginning"
        ),
        Document(
            title="Test Article 2",
            text="This is the content of the second test article.",
            random_word_index="midsection"
        ),
        Document(
            title="Test Article 3",
            text="This is the content of the third test article.",
            random_word_index="tail"
        )
    ]
    
    test_options = [
        "Option 1",
        "Option 2",
        "Option 3",
        "Unanswerable"
    ]
    
    test_question = "What is the main topic of the articles?"
    
    print("Testing NeoQA prompt generation:")
    print("=" * 80)
    
    # Test basic prompt
    prompt = get_neoqa_prompt_with_attention(
        question=test_question,
        documents=test_docs,
        options=test_options,
        attention_to="na",
        task_instruction="last-line-instructions-1"
    )
    print("Basic Prompt (no attention):")
    print(prompt[:500] + "..." if len(prompt) > 500 else prompt)
    print("\n" + "=" * 80)
    
    # Test with attention
    prompt_with_attention = get_neoqa_prompt_with_attention(
        question=test_question,
        documents=test_docs,
        options=test_options,
        attention_to="beginning",
        task_instruction="last-line-instructions-1"
    )
    print("\nPrompt with attention to beginning:")
    print(prompt_with_attention[:500] + "..." if len(prompt_with_attention) > 500 else prompt_with_attention)


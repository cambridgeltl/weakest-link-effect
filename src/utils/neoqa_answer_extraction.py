#!/usr/bin/env python3
"""
NeoQA-style answer extraction utility (LastLineOutputParser equivalent)

This module provides functions to extract answers from model outputs in NeoQA format.
Supports multiple answer formats:
- "Answer: 1"
- "Answer: [1]"
- "Answer: option_text"
"""

import re
from typing import Optional, List


def extract_last_line_answer(model_output: str) -> Optional[str]:
    """
    Extract answer from model output, looking for "Answer:" in the response.
    For reasoning models (like DeepSeek-R1), finds the LAST occurrence of "Answer:"
    since the first may be part of the reasoning process.
    
    Supports formats:
    - "Answer: 1"
    - "Answer: [1]"
    - "Answer: option_text"
    
    Args:
        model_output: The full model response text
        
    Returns:
        Extracted answer string or None if not found
    """
    if not model_output:
        return None
    
    # Find ALL "Answer:" occurrences - for reasoning models, we want the LAST one
    # (the first might be part of the reasoning process)
    all_matches = list(re.finditer(r'[Aa]nswer:\s*([^\n]+)', model_output))
    if all_matches:
        # Use the last match (the final answer)
        answer_match = all_matches[-1]
        answer_part = answer_match.group(1).strip()
        return answer_part
    
    return None


def parse_answer_to_index(answer_str: str, options: List[str]) -> Optional[int]:
    """
    Parse the extracted answer string to a 0-based index.
    
    Supports formats:
    - "[1] option text" - Extract number first, verify with text if available
    - "1" or "[1]" - Just the number
    - "option text" - Match by text
    
    Args:
        answer_str: The extracted answer (e.g., "1", "[1]", "[1] option text", or "option_text")
        options: List of answer options
        
    Returns:
        0-based index of the answer, or None if parsing fails
    """
    if not answer_str:
        return None
    
    answer_str = answer_str.strip()
    
    # Pattern 1: "[N] option text" format - extract number and verify with text
    pattern1_match = re.match(r'\[(\d+)\]\s*(.+)', answer_str)
    if pattern1_match:
        answer_num = int(pattern1_match.group(1))
        answer_idx = answer_num - 1
        option_text = pattern1_match.group(2).strip()
        
        # Verify index is valid
        if 0 <= answer_idx < len(options):
            # If option text is provided, try to match it
            if option_text and len(option_text) > 3:
                option_text_lower = option_text.lower()
                expected_option = options[answer_idx].lower()
                
                # Check if the provided text matches the expected option
                # Allow partial matches for longer options
                if option_text_lower in expected_option or expected_option in option_text_lower:
                    return answer_idx
                # Also check word overlap
                option_words = set(word for word in option_text_lower.split() if len(word) > 2)
                expected_words = set(word for word in expected_option.split() if len(word) > 2)
                if option_words and expected_words and len(option_words & expected_words) >= min(2, len(option_words)):
                    return answer_idx
            
            # If no text match but index is valid, return it
            return answer_idx
    
    # Pattern 2: Try to extract number from patterns like "1", "[1]", "(1)", etc.
    number_match = re.search(r'[\[\(]?(\d+)[\]\)]?', answer_str)
    if number_match:
        answer_num = int(number_match.group(1))
        # Convert from 1-based to 0-based index
        answer_idx = answer_num - 1
        if 0 <= answer_idx < len(options):
            return answer_idx
    
    # Pattern 3: If no number found, try to match with option text
    answer_lower = answer_str.lower().strip()
    for idx, option in enumerate(options):
        option_lower = option.lower().strip()
        
        # Exact match
        if option_lower == answer_lower:
            return idx
        
        # Check if answer is contained in option or vice versa
        if answer_lower in option_lower or option_lower in answer_lower:
            # Only match if the overlap is substantial
            overlap = min(len(answer_lower), len(option_lower))
            if overlap > len(answer_lower) * 0.8 or overlap > len(option_lower) * 0.8:
                return idx
        
        # Word-based matching for longer options
        if len(answer_lower) > 5 and len(option_lower) > 5:
            answer_words = set(word for word in answer_lower.split() if len(word) > 2)
            option_words = set(word for word in option_lower.split() if len(word) > 2)
            if answer_words and option_words:
                overlap_ratio = len(answer_words & option_words) / max(len(answer_words), len(option_words))
                if overlap_ratio > 0.7:
                    return idx
    
    return None


def extract_answer_index(model_output: str, options: List[str]) -> Optional[int]:
    """
    Extract and parse answer from model output to get 0-based index.
    
    This is the main function that combines extraction and parsing.
    
    Args:
        model_output: The full model response text
        options: List of answer options
        
    Returns:
        0-based index of the predicted answer, or None if extraction/parsing fails
    """
    # Extract answer string from last line
    answer_str = extract_last_line_answer(model_output)
    if not answer_str:
        return None
    
    # Parse to index
    return parse_answer_to_index(answer_str, options)


def normalize_answer(s: str) -> str:
    """
    Normalize answer text for comparison.
    
    Args:
        s: Answer text to normalize
        
    Returns:
        Normalized answer text
    """
    import string
    import regex
    
    def remove_articles(text):
        return regex.sub(r"\b(a|an|the)\b", " ", text)
    
    def white_space_fix(text):
        return " ".join(text.split())
    
    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    
    def lower(text):
        return text.lower()
    
    return white_space_fix(remove_articles(remove_punc(lower(s))))


# Backward compatibility aliases
LastLineOutputParser = extract_last_line_answer
parse_neoqa_answer = extract_answer_index


# Backward compatibility: canonical versions now live in src.evaluate.metrics
try:
    from src.evaluate.metrics import normalize_answer as _normalize_answer_canonical
except ImportError:
    pass


if __name__ == "__main__":
    # Test cases
    test_cases = [
        ("Let me think about this step by step...\n\nAnswer: 3", ["Option 1", "Option 2", "Option 3"], 2),
        ("Based on the articles, the answer is:\nAnswer: [2]", ["A", "B", "C"], 1),
        ("Answer: Unanswerable", ["Yes", "No", "Unanswerable"], 2),
        ("The correct choice is option 1.\nAnswer: 1", ["First", "Second"], 0),
    ]
    
    print("Testing NeoQA answer extraction:")
    for i, (output, options, expected_idx) in enumerate(test_cases):
        result = extract_answer_index(output, options)
        status = "✓" if result == expected_idx else "✗"
        print(f"{status} Test {i+1}: Expected {expected_idx}, Got {result}")
        if result != expected_idx:
            print(f"   Output: {output}")
            print(f"   Options: {options}")


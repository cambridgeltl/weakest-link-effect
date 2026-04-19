"""Model name mapping utilities for consistent directory and analysis naming.

This module provides a two-level mapping system:
1. DIRECTORY_TO_CANONICAL: Maps any directory name format → canonical short name
2. SHORT_NAME_TO_FULL: Maps canonical short name → full HuggingFace name (for inference)

Flow: directory_name → canonical_short_name → full_HF_name

Example:
    "microsoft_Phi-3-mini-128k-instruct" → "Phi-3-mini" → "microsoft/Phi-3-mini-128k-instruct"
"""

from pathlib import Path
from typing import Optional, Union


# Mapping from directory names to canonical short names
# Flow: directory_name → canonical_short_name → full_HF_name
# 
# DIRECTORY_TO_CANONICAL: Maps any directory name format to canonical short name
# SHORT_NAME_TO_FULL: Maps canonical short name to full HuggingFace name (for inference)
#
# Example flow:
#   "microsoft_Phi-3-mini-128k-instruct" → "Phi-3-mini" → "microsoft/Phi-3-mini-128k-instruct"
#   "Phi-3-mini" → "Phi-3-mini" → "microsoft/Phi-3-mini-128k-instruct"

FULL_NAME_TO_SHORT = {
    # Format: "directory_name": "canonical_short_name"
    # Maps any directory name format (old/new) to the canonical short name
    # Canonical short names are: Phi-3-mini, Qwen2.5-7B, R1-Qwen3-8B
    
    # Full HuggingFace names (with slashes) → canonical short names
    'microsoft/Phi-3-mini-128k-instruct': "Phi-3-mini",
    "microsoft/Phi-3-small-128k-instruct": "Phi-3-small",
    "microsoft/Phi-3-medium-128k-instruct": "Phi-3-medium",

    "Qwen/Qwen3-8B": "Qwen3-8B",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-14B-Instruct": "Qwen2.5-14B-Instruct",
    "Qwen/Qwen2.5-32B-Instruct": "Qwen2.5-32B-Instruct",
    "qwen2.5-72b-instruct": "Qwen2.5-72B-Instruct",  # DashScope cloud API model name
    "Qwen/Qwen3-4B-Instruct-2507": "Qwen3-4B-Instruct",
    "Qwen/Qwen3-4B-Thinking-2507": "Qwen3-4B-Thinking",

    "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B-Instruct",
    "mistralai/Ministral-8B-Instruct-2410": "Ministral-8B-Instruct",
    "meta-llama/Meta-Llama-3-8B-Instruct": "Llama-3-8B-Instruct",
    
    "internlm/internlm3-8b-instruct": "InternLM3-8B-Instruct",
    "zai-org/glm-4-9b-chat-hf": "GLM-4-9B-chat-Instruct",
    "tiiuae/Falcon3-7B-Instruct": "Falcon3-7B-Instruct",
}

# Mapping from canonical short names to full HuggingFace model names (for server/inference)
SHORT_NAME_TO_FULL = {
    # Format: "canonical_short_name": "org/model-name"
    # Maps canonical short names to full HuggingFace identifiers needed for model loading

    # Must Do:
    'Qwen3-8B': 'Qwen/Qwen3-8B', # done, may need to check -> this has "think" mode, in think-mode, it is "Qwen3-8B-think"
    'Qwen2.5-7B-Instruct': 'Qwen/Qwen2.5-7B-Instruct', # done
    'Qwen2.5-14B-Instruct': 'Qwen/Qwen2.5-14B-Instruct', # done
    'Llama-3.1-8B-Instruct': 'meta-llama/Llama-3.1-8B-Instruct', # on-going
    'Ministral-8B-Instruct': 'mistralai/Ministral-8B-Instruct-2410', # starting
    "Llama-3-8B-Instruct": "meta-llama/Meta-Llama-3-8B-Instruct",


    # Should Do:
    'Qwen2.5-32B-Instruct': 'Qwen/Qwen2.5-32B-Instruct', 
    'Qwen2.5-72B-Instruct': 'qwen2.5-72b-instruct',  # DashScope cloud API (not HF)
    'Qwen3-4B-Thinking': 'Qwen/Qwen3-4B-Thinking-2507',
    'Qwen3-4B-Instruct': 'Qwen/Qwen3-4B-Instruct-2507',
    'Phi-3-mini-instruct': 'microsoft/Phi-3-mini-128k-instruct',


    # Could Do:
    'Phi-3-medium-instruct': 'microsoft/Phi-3-medium-128k-instruct',
    'Phi-3-small-instruct': 'microsoft/Phi-3-small-128k-instruct',


    # Won't Do:
    'InternLM3-8B-Instruct': 'internlm/internlm3-8b-instruct',
    'GLM-4-9B-chat': 'zai-org/glm-4-9b-chat-hf',
    'Falcon3-7B-Instruct': 'tiiuae/Falcon3-7B-Instruct',
}

def get_short_name(full_name: str) -> str:
    """Get canonical short name from full HuggingFace model name.
    
    Args:
        full_name: Full HuggingFace model name (e.g., "microsoft/phi-3-mini-128k-instruct")
        
    Returns:
        Canonical short name (e.g., "Phi-3-mini")
    """
    if full_name in FULL_NAME_TO_SHORT:
        return FULL_NAME_TO_SHORT[full_name]
    
    if full_name in SHORT_NAME_TO_FULL:
        return full_name
    
    # If no match found, raise error
    raise KeyError(
        f"Unknown model name: {full_name}). "
        f"Add to FULL_NAME_TO_SHORT mapping in model_name_mapping.py"
    )


def get_full_name(short_name: str) -> str:
    """Get full HuggingFace model name from any name format.
    
    Flow: any_name → canonical_short_name → full_HF_name
    
    This function:
    1. Normalizes any directory name to canonical short name
    2. Maps canonical short name to full HuggingFace name (with org/ prefix)
    
    Args:
        short_name: Any model name format (e.g., "Phi-3-mini", "microsoft_Phi-3-mini-128k-instruct")
        
    Returns:
        Full HuggingFace model name (e.g., "microsoft/Phi-3-mini-128k-instruct") needed for inference
        
    Raises:
        KeyError: If name cannot be mapped to a known canonical short name
        
    Example:
        >>> get_full_model_name("Phi-3-mini")
        "microsoft/Phi-3-mini-128k-instruct"
        >>> get_full_model_name("microsoft_Phi-3-mini-128k-instruct")  # Old directory name
        "microsoft/Phi-3-mini-128k-instruct"
    """

    if short_name in SHORT_NAME_TO_FULL:
        return SHORT_NAME_TO_FULL[short_name]
    
    if short_name in FULL_NAME_TO_SHORT:
        return short_name

    # If no match found, raise error
    raise KeyError(
        f"Unknown model name: {short_name}). "
        f"Add to SHORT_NAME_TO_FULL mapping in model_name_mapping.py"
    )


def extract_model_name_from_path(results_root: Path) -> str:
    """Extract canonical model name from results directory path.
    
    Handles both nested structures (e.g., model/model/) and flat structures.
    
    Args:
        results_root: Path to results directory that contains bucket_pair subdirectories (e.g., 
            results/multiatten_spread/Phi-3-mini (new) or results/multiatten_spread/microsoft_Phi-3-mini-128k-instruct (old)
            or results/multiatten_spread/Qwen2.5-7B (new) or results/multiatten_spread/Qwen_Qwen2.5-7B-Instruct (old))
            
    Returns:
        Canonical short model name for analysis directory (e.g., "Phi-3-mini", "Qwen2.5-7B")
    """
    # Check if we have a nested structure (model/model/)
    # This happens when the directory name matches its parent
    if results_root.name == results_root.parent.name:
        # Nested structure: use parent name (which is the model name)
        model_dir_name = results_root.parent.name
    else:
        # Flat structure: use parent name (which is the model name)
        # But we need to check if parent is actually the model or the experiment type
        # If parent is "multiatten_spread" or "multiatten_cross", then current is model
        parent_name = results_root.parent.name
        if parent_name in ("multiatten_spread", "multiatten_cross", "multiatten_adjacent"):
            # Current directory is the model name
            model_dir_name = results_root.name
        else:
            # Parent is the model name
            model_dir_name = parent_name
    
    return get_short_name(model_dir_name)


def get_analysis_dir(model_name_or_path: Union[str, Path], base_dir: str = "results_analysis") -> Path:
    """Get analysis directory path for a model.
    
    Args:
        model_name_or_path: Either a model name string or a Path to results directory
        base_dir: Base directory for analysis (default: "results_analysis")
        
    Returns:
        Path to analysis directory (uses canonical short name)
    """
    if isinstance(model_name_or_path, Path):
        model_name = get_short_name(extract_model_name_from_path(model_name_or_path))
    else:
        model_name = get_short_name(model_name_or_path)
    
    return Path(base_dir) / model_name

#!/usr/bin/env python3
"""
Extract and aggregate attention data from model predictions.

This script extracts attention weights and aggregates them either:
- Layer-wise: [layers, num_spans] (mean over heads)
- Head-wise: [num_spans, num_heads] (mean over valid layers)

Usage:
  # Spread experiment: matched correct but na incorrect
  # Results saved to: --out-dir/matched_over_na/beginning/
  python -m src.att_heatmap.extract_attention_data \
    --mode both \
    --matched-result results/.../beginning/gold_at_b_dist1_matched.jsonl \
    --na-result results/.../beginning/gold_at_b_dist1_na.jsonl \
    --analysis-type matched_over_na \
    --bucket beginning \
    --model Qwen/Qwen2.5-7B-Instruct \
    --out-dir results_analysis/attn \
    --bank-file dataset/processed_neoqa_bank/neoqa_bank_18docs.jsonl \
    --sample-size 1 --dtype bf16

  # Spread experiment: matched AND unmatched correct but na incorrect
  # Results saved to: --out-dir/both_over_na/beginning/
  python -m src.att_heatmap.extract_attention_data \
    --mode both \
    --matched-result results/.../beginning/gold_at_b_dist1_matched.jsonl \
    --unmatched-result results/.../beginning/gold_at_b_dist1_unmatchedm.jsonl \
    --na-result results/.../beginning/gold_at_b_dist1_na.jsonl \
    --analysis-type both_over_na \
    --bucket beginning \
    --model Qwen/Qwen2.5-7B-Instruct \
    --out-dir results_analysis/attn \
    --bank-file dataset/processed_neoqa_bank/neoqa_bank_18docs.jsonl \
    --sample-size 1 --dtype bf16

  # Cross experiment: matched correct but na incorrect
  # Results saved to: --out-dir/matched_over_na/beginning_midsection/
  # (bucket can be auto-detected from records, or explicitly provided)
  python -m src.att_heatmap.extract_attention_data \
    --mode both \
    --matched-result results/.../beginning_midsection/idx0/gold_pair_bm_idx0_matched.jsonl \
    --na-result results/.../beginning_midsection/idx0/gold_pair_bm_idx0_na.jsonl \
    --analysis-type matched_over_na \
    --bucket beginning_midsection \
    --model Qwen/Qwen2.5-7B-Instruct \
    --out-dir results_analysis/attn \
    --bank-file dataset/processed_neoqa_bank/neoqa_bank_18docs.jsonl \
    --sample-size 20 --dtype bf16

"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import Counter, defaultdict

import numpy as np
import torch
import os
import sys
import pathlib
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.backends.cuda import sdp_kernel

# Add paths for importing from infer module
SRC_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_BANK_FILE = SRC_ROOT / "dataset" / "processed_neoqa_bank" / "neoqa_bank_18docs.jsonl"
INFER_NEOQA_DIR = SRC_ROOT / "src" / "infer" / "neoqa"
INFER_MUSIQUE_DIR = SRC_ROOT / "src" / "infer" / "musique"
for _d in (INFER_NEOQA_DIR, INFER_MUSIQUE_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
if str(SRC_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(SRC_ROOT / "src"))

try:
    from .span_extractor import extract_context_spans, detect_document_count, to_one_based_doc_indices
except ImportError:
    try:
        from src.att_heatmap.span_extractor import extract_context_spans, detect_document_count, to_one_based_doc_indices
    except ImportError:
        from span_extractor import extract_context_spans, detect_document_count, to_one_based_doc_indices

# Import functions from build_neoqa_multiatten_prompts and async_neoqa_inference_multi_atten
try:
    from build_neoqa_multiatten_prompts import assemble_documents, load_document_bank, seeded_shuffle
    from async_neoqa_inference_multi_atten import get_neoqa_prompt_with_multi_attention
    from utils.neoqa_prompting import Document, get_model_task_instruction
except ImportError:
    # Fallback if imports fail
    assemble_documents = None
    load_document_bank = None
    seeded_shuffle = None
    get_neoqa_prompt_with_multi_attention = None
    Document = None
    get_model_task_instruction = None

try:
    from debug_musique_spread_cross import (
        build_musique_prompt,
        assemble_documents_spread,
        assemble_documents_cross,
    )
    from musique_attention import build_attention_instruction
except ImportError:
    build_musique_prompt = None
    assemble_documents_spread = None
    assemble_documents_cross = None
    build_attention_instruction = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["layer", "head", "both"], default="both",
                   help="Aggregation mode: 'layer' for layer-wise only, 'head' for head-wise only, 'both' for both (default)")
    p.add_argument("--matched-result", type=str, default=None,
                   help="Path to matched result JSONL file")
    p.add_argument("--unmatched-result", type=str, default=None,
                   help="Path to unmatched result JSONL file")
    p.add_argument("--na-result", type=str, default=None,
                   help="Path to NA (no attention) result JSONL file")
    p.add_argument("--bucket", type=str, default=None,
                   help="Bucket name for output subfolder. For spread: beginning/midsection/tail (or b/m/t). "
                        "For cross: pair like beginning_midsection/beginning_tail/midsection_tail. "
                        "If not provided, will be auto-detected from records.")
    p.add_argument("--model", required=True, help="HF model name or path")
    p.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="bf16", help="Precision")
    p.add_argument("--sample-size", type=int, default=20, help="Num examples to sample")
    p.add_argument("--seed", type=int, default=42, help="Sampling seed")
    p.add_argument("--out-dir", required=True, help="Output directory")
    p.add_argument(
        "--index-file",
        type=str,
        default=None,
        help="Optional path to indices to include (txt/json/npy). Filters examples by idx.",
    )
    
    # Layer-wise specific options
    p.add_argument("--normalize", action="store_true",
                   help="[layer mode] Normalize each layer's attention vector to sum to 1")
    p.add_argument("--span-aggregation", choices=["sum", "mean"], default="mean",
                   help="[layer mode] How to aggregate token attention inside each span")
    
    # Head-wise specific options
    p.add_argument("--valid-layers", type=str, default="1-26",
                   help="[head mode] Layer range to include (format: start-end, e.g., 1-26)")
    
    # Common options
    p.add_argument("--topk-percent", type=float, default=None,
                   help="If set, only aggregate top-K%% of tokens by attention within each span")
    p.add_argument("--analysis-type", type=str, choices=["matched_over_na", "unmatched_over_na", "both_over_na", "na_over_matched", "matched_vs_na"],
                   help="Analysis type (requires corresponding result files):\n"
                        "  - matched_over_na: matched correct AND na incorrect\n"
                        "    Files needed: --matched-result matched.jsonl --na-result na.jsonl\n"
                        "  - unmatched_over_na: unmatched correct AND na incorrect\n"
                        "    Files needed: --unmatched-result unmatched.jsonl --na-result na.jsonl\n"
                        "  - both_over_na: matched correct AND unmatched correct AND na incorrect\n"
                        "    Files needed: --matched-result matched.jsonl --unmatched-result unmatched.jsonl --na-result na.jsonl\n"
                        "  - na_over_matched: na correct AND matched incorrect\n"
                        "    Files needed: --na-result na.jsonl --matched-result matched.jsonl\n"
                        "  - matched_vs_na: priority-based sampling (excludes matched-wrong+na-right).\n"
                        "    Priority: 1) matched correct + na incorrect (all), 2) both correct, 3) both incorrect.\n"
                        "    Files needed: --matched-result matched.jsonl --na-result na.jsonl")
    p.add_argument("--pair-filter", type=str, default=None,
                   help="[Deprecated] Use --analysis-type instead. Legacy filter for record pairs.")
    p.add_argument("--bank-file", type=str, default=None,
                   help="Path to document bank JSONL file (defaults to dataset/processed_neoqa_bank/neoqa_bank_18docs.jsonl)")
    p.add_argument("--enable-thinking", action="store_true",
                   help="Enable thinking mode for reasoning models (default: False)")
    p.add_argument("--debug-prompt", action="store_true",
                   help="Print prompt after chat template application for debugging (first example only)")
    
    return p.parse_args()


def load_records(paths: List[str]) -> List[Dict]:
    """Load JSONL records from one or more files into a flat list."""
    records = []
    for p in paths:
        with Path(p).open() as f:
            for line in f:
                records.append(json.loads(line))
    return records


def select_device_and_dtype(dtype_str: str):
    """Select precision and device mapping for model loading."""
    if dtype_str == "bf16":
        dtype = torch.bfloat16
    elif dtype_str == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.float32
    return dtype, "auto"


def run_model_with_attn(
    model, tokenizer, prompt: str, target_token_idx: int
) -> Optional[Tuple[List[torch.Tensor], List[int]]]:
    """Return attentions list (per layer) for the target token plus input_ids.
    
    Uses KV cache to avoid quadratic memory growth.
    """
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to(model.device)
    seq_len = input_ids.shape[-1]
    if seq_len == 0:
        return None, []
    tgt_idx = max(0, min(target_token_idx, seq_len - 1))
    prefix_len = tgt_idx

    original_impl = getattr(model.config, "_attn_implementation", "sdpa")
    with torch.no_grad():
        past_key_values = None
        if prefix_len > 0:
            prefix = input_ids[:, :prefix_len]
            prefix_out = model(
                input_ids=prefix,
                use_cache=True,
                output_attentions=False,
            )
            past_key_values = getattr(prefix_out, "past_key_values", None)
        target_token = input_ids[:, tgt_idx:tgt_idx + 1]
        # Flip to eager only for the 1-token target pass so output_attentions=True
        # actually returns attention weights. Eager on a single query token is
        # O(L), not O(L^2), so memory stays manageable. Always restore the
        # original implementation in the finally block so subsequent samples
        # don't leak eager state back into the prefix pass.
        model.set_attn_implementation("eager")
        try:
            out = model(
                input_ids=target_token,
                past_key_values=past_key_values,
                use_cache=True,
                output_attentions=True,
            )
        finally:
            model.set_attn_implementation(original_impl)
    if out.attentions is None:
        raise RuntimeError(
            "Model returned None attentions even after switching to eager. "
            "Check that attn_implementation toggle took effect."
        )
    trimmed_attns = [
        layer_attn[:, :, 0, : prefix_len + 1].detach().cpu()
        for layer_attn in out.attentions
    ]
    return trimmed_attns, input_ids[0].tolist()


def aggregate_layer_span_attention(
    attentions: List[torch.Tensor],
    token_spans: List[Tuple[int, int]],
    *,
    normalize: bool = False,
    aggregation: str = "mean",
    topk_percent: Optional[float] = None,
) -> np.ndarray:
    """Return [layers, num_spans] attention, optionally using top-K% tokens only."""
    layer_mats = []
    for layer_attn in attentions:
        # layer_attn shape: (1, heads, seq) → mean over heads
        row = layer_attn[0].mean(dim=0)
        seq_len = row.shape[-1]
        row_sum = row.sum().item() + 1e-12
        denom = row_sum if normalize else 1.0
        doc_bins = []
        for s, e in token_spans:
            s_clamped = max(0, min(s, seq_len))
            e_clamped = max(0, min(e, seq_len))
            span_len = max(0, e_clamped - s_clamped)
            if span_len == 0:
                doc_bins.append(0.0)
                continue
            
            span_vals = row[s_clamped:e_clamped]
            
            if topk_percent is not None:
                k = max(1, int(span_len * topk_percent / 100.0))
                topk_vals, _ = torch.topk(span_vals, k=min(k, span_len))
                span_mass = topk_vals.sum().item() / denom
                effective_len = k
            else:
                span_mass = span_vals.sum().item() / denom
                effective_len = span_len
            
            if aggregation == "mean":
                doc_bins.append(span_mass / effective_len)
            elif aggregation == "sum":
                doc_bins.append(span_mass)
            else:
                raise ValueError(f"Unknown aggregation '{aggregation}'")
        layer_mats.append(doc_bins)
    return np.asarray(layer_mats, dtype=np.float32)  # [layers, num_spans]


def aggregate_per_head_span_attention(
    attentions: List[torch.Tensor],
    token_spans: List[Tuple[int, int]],
    valid_layers: Tuple[int, int],
    topk_percent: Optional[float] = None,
) -> Optional[np.ndarray]:
    """Return [num_spans, num_heads] attention, averaging across valid layers."""
    layer_start, layer_end = valid_layers
    valid_attns = attentions[layer_start:layer_end+1]
    
    if not valid_attns:
        return None
    
    num_heads = valid_attns[0].shape[1]
    num_spans = len(token_spans)
    
    head_span_attn = np.zeros((num_spans, num_heads), dtype=np.float32)
    
    for layer_attn in valid_attns:
        # layer_attn: (1, heads, seq_len)
        for h in range(num_heads):
            head_row = layer_attn[0, h, :]  # [seq_len]
            seq_len = head_row.shape[0]
            
            for span_idx, (s, e) in enumerate(token_spans):
                s_clamped = max(0, min(s, seq_len))
                e_clamped = max(0, min(e, seq_len))
                span_len = max(0, e_clamped - s_clamped)
                
                if span_len == 0:
                    continue
                
                span_vals = head_row[s_clamped:e_clamped]
                
                if topk_percent is not None:
                    k = max(1, int(span_len * topk_percent / 100.0))
                    topk_vals, _ = torch.topk(span_vals, k=min(k, span_len))
                    span_mean = topk_vals.mean().item()
                else:
                    span_mean = span_vals.mean().item()
                
                head_span_attn[span_idx, h] += span_mean
    
    # Average across layers
    head_span_attn /= len(valid_attns)
    
    return head_span_attn


def apply_chat_template_to_prompt(
    prompt: str,
    tokenizer: AutoTokenizer,
    model_name: str,
    enable_thinking: bool = False,
    verbose: bool = False,
) -> str:
    """Apply chat template to a prompt, matching NeoQA baseline approach.
    
    Args:
        prompt: Raw prompt text
        tokenizer: Tokenizer with chat template support
        model_name: Model name for reasoning model detection
        enable_thinking: Whether to enable thinking mode
        verbose: Whether to print verbose messages (only print once per batch)
        
    Returns:
        Formatted prompt string with chat template applied
    """
    if tokenizer is None or not hasattr(tokenizer, 'apply_chat_template') or tokenizer.chat_template is None:
        if verbose:
            print(f"⚠️  Warning: No tokenizer or chat template available - using raw prompts without chat template")
        return prompt
    
    # Convert prompt to messages format
    messages = [{"role": "user", "content": prompt}]
    
    # Validate enable_thinking: only reasoning models support thinking mode
    is_reasoning_model = "qwen3-8b" in model_name.lower() or "phi-4-reasoning" in model_name.lower()
    
    if enable_thinking and not is_reasoning_model:
        if verbose:
            print(f"⚠️  Warning: --enable-thinking is only supported for reasoning models (Qwen3-8B, Phi-4-reasoning)")
            print(f"   Model '{model_name}' is not a reasoning model. Ignoring --enable-thinking flag.")
        enable_thinking = False
    elif enable_thinking and verbose:
        print(f"  Using enable_thinking=True (reasoning mode enabled)")
    
    try:
        # Apply chat template (return string, not tokens)
        if enable_thinking:
            formatted_prompt = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,  # Return formatted string, not tokenized
                enable_thinking=True
            )
        else:
            formatted_prompt = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False  # Return formatted string, not tokenized
            )
            if is_reasoning_model:
                formatted_prompt = formatted_prompt.rstrip() + "\n</no_think>"
        if verbose:
            print(f"✅ Chat template applied successfully (enable_thinking={enable_thinking})")
        return formatted_prompt
    except Exception as e:
        if verbose:
            print(f"⚠️  Warning: Could not apply chat template: {e}")
            print("   Using raw prompt without chat template")
        return prompt


def _get_experiment_key(rec: Dict) -> str:
    """Generate a unique key for an experiment configuration.
    
    This key identifies records from the same experimental setup,
    allowing us to match records across different modes (matched, unmatched, na).
    
    For spread: bucket_name + distance
    For cross: bucket_name (pair) + local_index
    
    Args:
        rec: Record with metadata
        
    Returns:
        Experiment key string
    """
    bucket_name = rec.get("bucket_name", "")
    distance = rec.get("distance")
    local_index = rec.get("local_index")
    
    # Cross experiment: use bucket_name (which is actually a pair like "beginning_midsection") + local_index
    if local_index is not None:
        return f"cross_{bucket_name}_idx{local_index}"
    
    # Spread experiment: use bucket_name + distance
    if distance is not None:
        return f"spread_{bucket_name}_dist{distance}"
    
    # Fallback: just use bucket_name
    return f"unknown_{bucket_name}"


def _match_records_by_experiment(records_list: List[List[Dict]]) -> Dict[str, Dict[int, Dict]]:
    """Match records across multiple files by experiment configuration and idx.
    
    Args:
        records_list: List of record lists, one per input file
        
    Returns:
        Dict mapping (experiment_key, idx) to Dict mapping file_index to record
        {"exp_key_idx": {0: rec_from_file0, 1: rec_from_file1, ...}}
    """
    matched = {}
    
    # First, collect all records by (experiment_key, idx)
    all_by_key_idx = {}
    for file_idx, records in enumerate(records_list):
        for rec in records:
            exp_key = _get_experiment_key(rec)
            rec_idx = rec.get("idx")
            if rec_idx is None:
                continue
            
            key = f"{exp_key}_idx{rec_idx}"
            if key not in all_by_key_idx:
                all_by_key_idx[key] = {}
            all_by_key_idx[key][file_idx] = rec
    
    # Only keep keys where all files have a record
    for key, file_rec_dict in all_by_key_idx.items():
        if len(file_rec_dict) == len(records_list):
            matched[key] = file_rec_dict
    
    return matched


def _multi_condition_filter_pass(
    base_rec: Dict,
    compare_records_dict: Dict[str, Dict],
    filter_str: str,
) -> bool:
    """Check if records pass multi-condition filter.
    
    Format: '<bucket>:<mode1>_<correctness1>,<mode2>_<correctness2>,...'
    Examples:
      - 'beginning:matched_correct,unmatched_correct,na_incorrect'
      - 'beginning:matched_correct,na_incorrect'  (only 1 compare)
    
    Args:
        base_rec: Base record (from --matched-result, mode is typically 'matched')
        compare_records_dict: Dict mapping labels to compare records (e.g., {'unmatched': rec, 'na': rec})
        filter_str: Filter string
    
    Returns:
        True if all conditions are met, False otherwise
    """
    if ":" not in filter_str:
        return False
    
    bucket_part, conditions_part = filter_str.split(":", 1)
    target_bucket = bucket_part.strip()
    
    # Check base bucket
    base_bucket = base_rec.get("bucket_name", "")
    if base_bucket != target_bucket:
        return False
    
    # Parse conditions: <mode>_<correctness>
    conditions = [c.strip() for c in conditions_part.split(",")]
    
    if len(conditions) == 0:
        return False
    
    # Check each condition
    for condition in conditions:
        if "_correct" not in condition and "_incorrect" not in condition:
            continue
        
        # Extract mode and correctness
        if condition.endswith("_correct"):
            mode = condition[:-8]  # Remove "_correct"
            should_be_correct = True
        elif condition.endswith("_incorrect"):
            mode = condition[:-10]  # Remove "_incorrect"
            should_be_correct = False
        else:
            continue
        
        # Find record: base (matched) or compare
        if mode == "matched" or mode == "inputs":
            rec = base_rec
        else:
            # Look for compare record by label
            rec = compare_records_dict.get(mode)
        
        if rec is None:
            return False
        
        if rec.get("correct") != should_be_correct:
            return False
    
    return True


def _pair_filter_pass(base_rec: Dict, compare_rec: Dict, pair_filter: str) -> bool:
    """Check if a record pair passes the correctness and/or bucket filter.
    
    Filter format options:
    1. Correctness only: '<inputs>_over_<compare>' or 'compare_over_<inputs>'
       - 'inputs_over_compare': base correct AND compare incorrect
       - 'compare_over_inputs': compare correct AND base incorrect
       
    2. Bucket + Correctness: '<bucket>_<correctness>_over_<bucket>_<correctness>'
       - Examples:
         - 'beginning_correct_over_midsection_incorrect'
         - 'beginning_correct_over_beginning_incorrect'
         - 'tail_incorrect_over_midsection_correct'
       
    3. Bucket only (for single record): '<bucket>_<correctness>'
       - Examples: 'beginning_correct', 'midsection_incorrect'
       - This filters base_rec only (compare_rec is ignored)
    
    Args:
        base_rec: Base record (from --matched-result or other result files)
        compare_rec: Compare record (from other result files)
        pair_filter: Filter string
        
    Returns:
        True if the pair passes the filter, False otherwise
    """
    if not pair_filter:
        return True
    
    # Get bucket names and correctness
    base_bucket = base_rec.get("bucket_name", "")
    compare_bucket = compare_rec.get("bucket_name", "") if compare_rec else ""
    base_correct = bool(base_rec.get("correct"))
    compare_correct = bool(compare_rec.get("correct")) if compare_rec else False
    
    # Parse filter format
    if "_over_" in pair_filter:
        # Format: '<left>_over_<right>'
        left, right = pair_filter.split("_over_", 1)
        
        # Check if it's bucket-based filter
        if "_correct" in left or "_incorrect" in left:
            # Bucket + correctness format
            # Parse left side
            if left.endswith("_correct"):
                left_bucket = left[:-8]  # Remove "_correct"
                left_correct = True
            elif left.endswith("_incorrect"):
                left_bucket = left[:-10]  # Remove "_incorrect"
                left_correct = False
            else:
                raise ValueError(f"Invalid filter format '{pair_filter}': left side must end with '_correct' or '_incorrect'")
            
            # Parse right side
            if right.endswith("_correct"):
                right_bucket = right[:-8]
                right_correct = True
            elif right.endswith("_incorrect"):
                right_bucket = right[:-10]
                right_correct = False
            else:
                raise ValueError(f"Invalid filter format '{pair_filter}': right side must end with '_correct' or '_incorrect'")
            
            # Check if left refers to base or compare
            if left_bucket.lower() == "compare":
                # left refers to compare, right refers to base
                return (compare_bucket == right_bucket and compare_correct == right_correct and
                        base_correct == (not right_correct))  # base should be opposite
            else:
                # left refers to base, right refers to compare
                return (base_bucket == left_bucket and base_correct == left_correct and
                        compare_bucket == right_bucket and compare_correct == right_correct)
        else:
            # Simple correctness filter (backward compatible)
            if left.lower() == "compare":
                return compare_correct and not base_correct
            return base_correct and not compare_correct
    else:
        # Format: '<bucket>_<correctness>' (single record filter)
        if pair_filter.endswith("_correct"):
            bucket = pair_filter[:-8]
            return base_bucket == bucket and base_correct
        elif pair_filter.endswith("_incorrect"):
            bucket = pair_filter[:-10]
            return base_bucket == bucket and not base_correct
        else:
            raise ValueError(f"Invalid filter format '{pair_filter}': must contain '_over_' or end with '_correct'/'_incorrect'")


def rebuild_prompt_from_metadata(
    rec: Dict,
    bank_entries: List[Dict],
    model_name: str,
    seed: int = 42,
) -> Optional[str]:
    """Rebuild prompt from result record metadata using the same builder functions.
    
    Args:
        rec: Result record with metadata (question, options, gold_positions, etc.)
        bank_entries: List of bank entries indexed by 'idx'
        model_name: Model name for task instruction
        seed: Random seed for options shuffling
        
    Returns:
        Rebuilt prompt string, or None if reconstruction fails
    """
    if assemble_documents is None or get_neoqa_prompt_with_multi_attention is None:
        return None
    
    # Get entry index
    entry_idx = rec.get("idx")
    if entry_idx is None or entry_idx >= len(bank_entries):
        return None
    
    entry = bank_entries[entry_idx]
    
    # Extract metadata from record
    question = rec.get("question", "")
    options = rec.get("options", [])
    gold_positions = rec.get("gold_positions", [])
    
    if not question or not options or len(gold_positions) != 2:
        return None
    
    # Get attention positions (convert from 1-based to 0-based if needed)
    attention_positions = rec.get("attention_positions", [])
    if not attention_positions:
        # Try attention_positions_1b and convert to 0-based
        attention_positions_1b = rec.get("attention_positions_1b", [])
        if attention_positions_1b:
            attention_positions = [pos - 1 for pos in attention_positions_1b]
    
    # Build attention_to list (1-based document indices)
    if attention_positions:
        attention_to = [str(pos + 1) for pos in attention_positions]
    else:
        # Check attention_to field
        attention_to_str = rec.get("attention_to", "")
        if attention_to_str and attention_to_str != "na":
            # Parse string like "12" or "1,2" into ["1", "2"]
            attention_to = list(attention_to_str.replace(",", ""))
        else:
            attention_to = ["na"]
    
    # Rebuild documents using assemble_documents
    try:
        documents = assemble_documents(entry, gold_positions)
    except Exception as e:
        print(f"Warning: Failed to assemble documents for idx {entry_idx}: {e}")
        return None
    
    # Convert to Document objects
    if Document is None:
        return None
    
    document_objs = [
        Document(
            title=doc.get("title", ""),
            text=doc.get("text", ""),
            id=doc.get("id", ""),
            score=doc.get("score", 1.0),
            hasanswer=doc.get("hasanswer", False),
            isgold=doc.get("isgold", False),
            original_retrieval_index=doc.get("original_retrieval_index", d_idx),
            random_word_index=doc.get("random_word_index", "beginning"),
            date=doc.get("doc_metadata", {}).get("date", "") or doc.get("date", ""),
        )
        for d_idx, doc in enumerate(documents)
    ]
    
    # Get task instruction
    if get_model_task_instruction is None:
        return None
    task_instruction = get_model_task_instruction(model_name)
    
    # Get question date from metadata
    metadata = entry.get("metadata", {})
    question_date = metadata.get("date", "") or entry.get("date", "")
    
    # Rebuild prompt using the same function
    try:
        prompt_text = get_neoqa_prompt_with_multi_attention(
            question=question,
            documents=document_objs,
            options=options,  # Options should already be shuffled in the record
            attention_to=attention_to,
            task_instruction=task_instruction,
            date=question_date,
            model_name=model_name,
            skip_reasoning=False,
        )
        return prompt_text
    except Exception as e:
        print(f"Warning: Failed to rebuild prompt for idx {entry_idx}: {e}")
        return None


def parse_bucket_from_config(config: Optional[str]) -> Optional[str]:
    """Infer MuSiQue bucket or bucket pair from the config label."""
    if not config:
        return None
    bucket_map = {"b": "beginning", "m": "midsection", "t": "tail"}
    spread_match = re.match(r"gold_at_([bmt])_dist\d+", config)
    if spread_match:
        label = spread_match.group(1)
        return bucket_map.get(label)
    cross_match = re.match(r"gold_pair_([bmt]{2})_idx\d+", config)
    if cross_match:
        pair = cross_match.group(1)
        if len(pair) == 2:
            left = bucket_map.get(pair[0])
            right = bucket_map.get(pair[1])
            if left and right:
                return f"{left}_{right}"
    return None


def build_musique_bank_index(bank_entries: List[Dict]) -> Dict[str, Dict]:
    """Build lookup from question_id to bank entry for MuSiQue datasets."""
    index: Dict[str, Dict] = {}
    for entry in bank_entries:
        question_id = entry.get("question_id")
        if not question_id:
            continue
        doc_lookup = {}
        for doc in entry.get("gold_docs", []) + entry.get("distractor_docs", []):
            doc_id = doc.get("id")
            if doc_id is not None:
                doc_lookup[str(doc_id)] = doc
        entry["_doc_lookup"] = doc_lookup
        index[str(question_id)] = entry
    return index


def rebuild_musique_prompt_from_bank(
    rec: Dict,
    bank_lookup: Dict[str, Dict],
) -> Optional[str]:
    """Reconstruct MuSiQue prompt text using stored ctx ordering and bank docs."""
    if build_musique_prompt is None:
        return None
    question = rec.get("question", "")
    if not question:
        return None
    question_id = rec.get("question_id") or rec.get("metadata", {}).get("question_id")
    if not question_id:
        return None
    entry = bank_lookup.get(str(question_id))
    if not entry:
        return None
    documents = _documents_from_ctxs(rec.get("ctxs"), entry) or _documents_from_config(rec, entry)
    if not documents:
        return None
    attention_positions = rec.get("attention_positions")
    if not attention_positions:
        attention_positions_1b = rec.get("attention_positions_1b")
        if attention_positions_1b:
            attention_positions = [int(pos) - 1 for pos in attention_positions_1b]
        else:
            attention_positions = []
    attention_instruction = None
    if build_attention_instruction and attention_positions:
        attention_instruction = build_attention_instruction(attention_positions)
    prompt_id = rec.get("prompt_id", 0)
    enable_thinking = bool(rec.get("enable_thinking"))
    try:
        return build_musique_prompt(
            question,
            documents,
            prompt_id=prompt_id,
            attention_instruction=attention_instruction,
            enable_thinking=enable_thinking,
        )
    except Exception as exc:
        print(f"Warning: Failed to rebuild MuSiQue prompt for question_id={question_id}: {exc}")
        return None


def _documents_from_ctxs(ctxs: Optional[List[Dict]], entry: Dict) -> Optional[List[Dict]]:
    if not ctxs:
        return None
    doc_lookup = entry.get("_doc_lookup", {})
    documents = []
    for ctx in ctxs:
        doc_id = ctx.get("id")
        source_doc = doc_lookup.get(str(doc_id))
        if source_doc is None:
            return None
        documents.append(
            {
                "title": source_doc.get("title", ctx.get("title", "")),
                "text": source_doc.get("text", ""),
            }
        )
    return documents


def _documents_from_config(rec: Dict, entry: Dict) -> Optional[List[Dict]]:
    config = rec.get("config", "")
    bucket_map = {"b": "beginning", "m": "midsection", "t": "tail"}
    spread_match = re.match(r"gold_at_([bmt])_dist(\d+)", config)
    if spread_match and assemble_documents_spread is not None:
        bucket_label = spread_match.group(1)
        distance = int(spread_match.group(2))
        bucket_name = bucket_map.get(bucket_label)
        if not bucket_name:
            return None
        docs, _ = assemble_documents_spread(entry, bucket_name, distance)
        return [{"title": doc.get("title", ""), "text": doc.get("text", "")} for doc in docs]
    cross_match = re.match(r"gold_pair_([bmt]{2})_idx(\d+)", config)
    if cross_match and assemble_documents_cross is not None:
        pair_label = cross_match.group(1)
        local_index = int(cross_match.group(2))
        if len(pair_label) != 2:
            return None
        bucket_pair = tuple(bucket_map.get(ch) for ch in pair_label)
        if None in bucket_pair:
            return None
        docs, _ = assemble_documents_cross(entry, bucket_pair, local_index)
        return [{"title": doc.get("title", ""), "text": doc.get("text", "")} for doc in docs]
    return None


def load_simple_jsonl_bank(bank_file_path: Path) -> List[Dict]:
    """Fallback JSONL loader when baseline utilities are unavailable."""
    entries = []
    with bank_file_path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def main() -> None:
    args = parse_args()

    # Build output subdirectory - will be finalized after loading records
    base_out_dir = Path(args.out_dir)

    # Load model and tokenizer.
    # SDPA for the prefix pass (memory-efficient, no attention materialization);
    # the target-token pass with output_attentions=True has its own math-kernel
    # fallback in run_model_with_attn, so we don't need global eager here.
    dtype, device_map = select_device_and_dtype(args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        device_map=device_map,
        attn_implementation="sdpa",
    )
    model.eval()

    # Collect result files based on analysis type
    result_files = {}
    if args.matched_result:
        result_files["matched"] = args.matched_result
    if args.unmatched_result:
        result_files["unmatched"] = args.unmatched_result
    if args.na_result:
        result_files["na"] = args.na_result
    
    # Validate analysis-type requirements
    if args.analysis_type:
        required_modes = {
            "matched_over_na": ["matched", "na"],
            "unmatched_over_na": ["unmatched", "na"],
            "both_over_na": ["matched", "unmatched", "na"],
            "na_over_matched": ["na", "matched"],
            "matched_vs_na": ["matched", "na"],
        }
        required = required_modes.get(args.analysis_type, [])
        missing = [mode for mode in required if mode not in result_files]
        
        if missing:
            raise ValueError(
                f"--analysis-type {args.analysis_type} requires modes {required}, "
                f"but missing: {missing}. Please provide the required result files:\n"
                f"  - matched: --matched-result\n"
                f"  - unmatched: --unmatched-result\n"
                f"  - na: --na-result"
            )
    
    if not result_files:
        raise ValueError("At least one result file must be provided (--matched-result, --unmatched-result, or --na-result)")
    
    # Load all records from all files
    all_records_by_file = []
    file_modes = []
    for mode, file_path in result_files.items():
        records = load_records([file_path])
        # MuSiQue result JSONLs store attention_positions in 1-based form
        # (src/infer/entity/run_inference.py does [p + 1 for p in entry["attention_positions"]]
        # at storage time), while NeoQA stores them 0-based. Normalize to 0-based
        # here so the rest of the pipeline (prompt rebuild, metadata, plotters)
        # can treat attention_positions and gold_positions with the same convention.
        if "/musique/" in str(file_path).lower():
            for rec in records:
                apos = rec.get("attention_positions")
                if apos and all(isinstance(p, int) and p >= 1 for p in apos):
                    rec["attention_positions"] = [p - 1 for p in apos]
        all_records_by_file.append(records)
        file_modes.append(mode)
        print(f"Loaded {len(records)} records from {file_path} (mode: {mode})")
    
    print(f"Loaded files with modes: {file_modes}")
    
    # Match records by experiment configuration and sample per experiment
    mode_to_records: Dict[str, List[Dict]] = {mode: [] for mode in file_modes}
    rng = random.Random(args.seed)
    selected_experiment_count = 0
    
    if len(all_records_by_file) > 1:
        matched_experiments = _match_records_by_experiment(all_records_by_file)
        print(f"Matched {len(matched_experiments)} experiments across {len(all_records_by_file)} files")
        
        # Apply analysis-type filter
        if args.analysis_type:
            if args.analysis_type == "matched_vs_na":
                priority_buckets = {1: [], 2: [], 3: []}
                excluded_count = 0
                
                for exp_key, file_records in matched_experiments.items():
                    mode_to_rec = {file_modes[file_idx]: rec for file_idx, rec in file_records.items()}
                    matched_rec = mode_to_rec.get("matched")
                    na_rec = mode_to_rec.get("na")
                    
                    if not matched_rec or not na_rec:
                        continue
                    
                    m_correct = bool(matched_rec.get("correct"))
                    n_correct = bool(na_rec.get("correct"))
                    
                    if not m_correct and n_correct:
                        excluded_count += 1
                    elif m_correct and not n_correct:
                        priority_buckets[1].append((exp_key, file_records))
                    elif m_correct and n_correct:
                        priority_buckets[2].append((exp_key, file_records))
                    else:
                        priority_buckets[3].append((exp_key, file_records))
                
                print(f"  matched_vs_na priority buckets:")
                print(f"    Priority 1 (matched correct, na incorrect): {len(priority_buckets[1])}")
                print(f"    Priority 2 (both correct):                  {len(priority_buckets[2])}")
                print(f"    Priority 3 (both incorrect):                {len(priority_buckets[3])}")
                print(f"    Excluded (matched incorrect, na correct):   {excluded_count}")
                
                selected_items = []
                remaining = args.sample_size
                
                for priority in [1, 2, 3]:
                    bucket = priority_buckets[priority]
                    rng.shuffle(bucket)
                    take = min(len(bucket), remaining)
                    selected_items.extend(bucket[:take])
                    remaining -= take
                    if remaining <= 0:
                        break
                
                selected_experiment_count = len(selected_items)
                print(f"  Selected {selected_experiment_count} experiments (requested {args.sample_size})")
                
                for _, file_records in selected_items:
                    for file_idx, rec in file_records.items():
                        mode = file_modes[file_idx]
                        mode_to_records[mode].append(rec)
            else:
                filtered_experiments = {}
                for exp_key, file_records in matched_experiments.items():
                    mode_to_rec = {file_modes[file_idx]: rec for file_idx, rec in file_records.items()}
                    matched_rec = mode_to_rec.get("matched")
                    unmatched_rec = mode_to_rec.get("unmatched")
                    na_rec = mode_to_rec.get("na")
                    
                    passes = False
                    if args.analysis_type == "matched_over_na":
                        passes = (matched_rec and matched_rec.get("correct") and
                                  na_rec and not na_rec.get("correct"))
                    elif args.analysis_type == "unmatched_over_na":
                        passes = (unmatched_rec and unmatched_rec.get("correct") and
                                  na_rec and not na_rec.get("correct"))
                    elif args.analysis_type == "both_over_na":
                        matched_ok = matched_rec and matched_rec.get("correct")
                        unmatched_ok = unmatched_rec and unmatched_rec.get("correct")
                        na_incorrect = na_rec and not na_rec.get("correct")
                        passes = matched_ok and unmatched_ok and na_incorrect
                    elif args.analysis_type == "na_over_matched":
                        passes = (na_rec and na_rec.get("correct") and
                                  matched_rec and not matched_rec.get("correct"))
                    
                    if passes:
                        filtered_experiments[exp_key] = file_records
                
                print(f"Filtered to {len(filtered_experiments)} experiments matching {args.analysis_type}")
                matched_experiments = filtered_experiments
        
        if not matched_experiments:
            print("No experiments satisfied the requested filters; exiting.")
            return
        
        if args.analysis_type != "matched_vs_na":
            experiment_items = list(matched_experiments.items())
            rng.shuffle(experiment_items)
            selected_items = experiment_items[: args.sample_size]
            selected_experiment_count = len(selected_items)
            
            for _, file_records in selected_items:
                for file_idx, rec in file_records.items():
                    mode = file_modes[file_idx]
                    mode_to_records[mode].append(rec)
    else:
        selected_records = all_records_by_file[0] if all_records_by_file else []
        rng.shuffle(selected_records)
        mode = file_modes[0]
        mode_to_records[mode] = selected_records[: args.sample_size]
        selected_experiment_count = len(mode_to_records[mode])

    print(f"Selected {selected_experiment_count} experiment(s) for aggregation (requested up to {args.sample_size}).")
    
    # Auto-detect bucket from records if not provided
    bucket_name = args.bucket
    reference_record = None
    if not bucket_name:
        for rec_list in mode_to_records.values():
            if rec_list:
                reference_record = rec_list[0]
                break
    if not bucket_name and reference_record is not None:
        detected_bucket = reference_record.get("bucket_name", "")
        if detected_bucket:
            bucket_name = detected_bucket
            print(f"Auto-detected bucket: {bucket_name}")
    
    # Build final output directory structure: {analysis-type}/{bucket}/
    subfolder_parts = []
    if args.analysis_type:
        subfolder_parts.append(args.analysis_type)
    
    if bucket_name:
        # Normalize bucket name (b/m/t -> beginning/midsection/tail)
        # For cross experiments, bucket_name is already a pair like "beginning_midsection"
        bucket_map = {"b": "beginning", "m": "midsection", "t": "tail"}
        if "_" not in bucket_name:  # Single bucket (spread)
            normalized_bucket = bucket_map.get(bucket_name.lower(), bucket_name.lower())
        else:  # Pair bucket (cross), keep as is
            normalized_bucket = bucket_name.lower()
        subfolder_parts.append(normalized_bucket)
    elif reference_record is not None:
        derived_bucket = parse_bucket_from_config(reference_record.get("config"))
        if derived_bucket:
            bucket_name = derived_bucket
            subfolder_parts.append(derived_bucket)
    
    # Create final output directory
    if subfolder_parts:
        out_dir = base_out_dir / "/".join(subfolder_parts)
    else:
        out_dir = base_out_dir
    
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out_dir}")

    # Load bank file (either user-provided or default) if available
    bank_entries = None
    bank_file_path: Optional[Path] = None
    if args.bank_file:
        bank_file_path = Path(args.bank_file)
    else:
        bank_file_path = DEFAULT_BANK_FILE
    
    bank_loader = load_document_bank
    if bank_file_path and bank_loader is None:
        bank_loader = load_simple_jsonl_bank
        if args.bank_file:
            print("Info: Using simple JSONL loader for bank file fallback.")
    
    if bank_file_path and bank_loader:
        if bank_file_path.exists():
            bank_entries = bank_loader(bank_file_path)
            print(f"Loaded {len(bank_entries)} entries from bank file: {bank_file_path}")
        elif args.bank_file:
            raise FileNotFoundError(f"Bank file not found: {bank_file_path}")
        else:
            print(f"Warning: Default bank file not found at {bank_file_path}; prompt reconstruction disabled.")
    elif args.bank_file and bank_file_path:
        print("Warning: --bank-file specified but no loader is available; continuing without prompt reconstruction.")
    
    musique_bank_lookup: Dict[str, Dict] = {}
    if bank_entries:
        musique_bank_lookup = build_musique_bank_index(bank_entries)
    
    doc_offset = None
    num_docs_detected = None
    gold_positions_list: List[Tuple[int, int]] = []
    attention_positions_by_mode: Dict[str, List[int]] = defaultdict(list)
    mode_example_counts: Dict[str, int] = defaultdict(int)
    
    # Parse valid layers for head mode (always needed if head mode is enabled)
    valid_layers = None
    if args.mode in ["head", "both"]:
        layer_start, layer_end = map(int, args.valid_layers.split("-"))
        valid_layers = (layer_start, layer_end)
    
    # Chat template logging controls
    chat_template_applied = False
    if tokenizer is not None and hasattr(tokenizer, 'apply_chat_template') and tokenizer.chat_template is not None:
        print(f"Applying chat template to prompts (enable_thinking={args.enable_thinking})...")
        chat_template_applied = True
    first_prompt_verbose = False
    first_prompt_debugged = False
    
    layer_data_by_mode: Dict[str, Dict[str, np.ndarray]] = {}
    head_data_by_mode: Dict[str, Dict[str, np.ndarray]] = {}
    
    for mode, records in mode_to_records.items():
        if not records:
            continue
        
        print(f"\nProcessing mode '{mode}' with {len(records)} candidate examples...")
        per_example_layer: List[np.ndarray] = []
        per_example_head: List[np.ndarray] = []
        processed_examples = 0
        
        for idx, rec in enumerate(records):
            prompt = rec.get("prompt") or rec.get("raw_prompt") or ""
            if not prompt and bank_entries is not None:
                prompt = rebuild_prompt_from_metadata(rec, bank_entries, args.model, args.seed)
            if not prompt and musique_bank_lookup:
                prompt = rebuild_musique_prompt_from_bank(rec, musique_bank_lookup)
            
            if not prompt:
                print(f"Warning: Skipping record {rec.get('idx', idx)} in mode '{mode}' - no prompt available")
                continue
            
            verbose_flag = chat_template_applied and not first_prompt_verbose
            prompt = apply_chat_template_to_prompt(
                prompt,
                tokenizer,
                args.model,
                args.enable_thinking,
                verbose=verbose_flag,
            )
            if verbose_flag:
                first_prompt_verbose = True
            
            if args.debug_prompt and not first_prompt_debugged:
                print("\n" + "=" * 80)
                print(f"DEBUG: Prompt after chat template application (mode={mode})")
                print("=" * 80)
                print(prompt)
                print("=" * 80 + "\n")
                first_prompt_debugged = True
            
            spans = extract_context_spans(prompt, tokenizer, num_docs=18)
            token_spans = [
                spans.task_token_span,
                spans.attention_token_span,
                spans.question_token_span,
                spans.answer_options_token_span,
                *spans.doc_token_spans,
            ]
            
            total_doc_spans = len(spans.doc_token_spans)
            detected_doc_count = detect_document_count(prompt, num_docs=total_doc_spans)
            if total_doc_spans == 0:
                print(f"Warning: No document spans detected in mode '{mode}' for record idx={rec.get('idx')}")
            if num_docs_detected is None:
                num_docs_detected = total_doc_spans
            elif num_docs_detected != total_doc_spans:
                print(
                    f"Warning: Found {total_doc_spans} document spans in mode '{mode}' "
                    f"but previous runs had {num_docs_detected}. Using first value."
                )
            
            if doc_offset is None:
                doc_offset = len(token_spans) - total_doc_spans
            
            gpos = rec.get("gold_positions") or []
            if len(gpos) >= 2:
                gold_positions_list.append((int(gpos[0]), int(gpos[1])))
            
            apos = rec.get("attention_positions")
            if not apos:
                apos_1b = rec.get("attention_positions_1b")
                if apos_1b:
                    apos = [int(p) - 1 for p in apos_1b]
            if apos:
                attention_positions_by_mode[mode].extend(int(p) for p in apos)
            
            attns, _ = run_model_with_attn(model, tokenizer, prompt, spans.answer_token_idx)
            if attns is None:
                continue
            
            processed_examples += 1
            
            if args.mode in ["layer", "both"]:
                layer_mat = aggregate_layer_span_attention(
                    attns,
                    token_spans,
                    normalize=args.normalize,
                    aggregation=args.span_aggregation,
                    topk_percent=args.topk_percent,
                )
                per_example_layer.append(layer_mat)
            
            if args.mode in ["head", "both"]:
                head_mat = aggregate_per_head_span_attention(
                    attns,
                    token_spans,
                    valid_layers,
                    topk_percent=args.topk_percent,
                )
                if head_mat is not None:
                    per_example_head.append(head_mat)
            
            del attns
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            
            if processed_examples % 5 == 0 or processed_examples == len(records):
                print(f"  Processed {processed_examples}/{len(records)} examples for mode '{mode}'", flush=True)
        
        if processed_examples == 0:
            print(f"Warning: No valid examples processed for mode '{mode}'")
            continue
        
        mode_example_counts[mode] = processed_examples
        
        if per_example_layer:
            layer_mats = np.stack(per_example_layer, axis=0)
            layer_mean = layer_mats.mean(axis=0)
            if layer_mats.shape[0] > 1:
                layer_se = layer_mats.std(axis=0, ddof=1) / math.sqrt(layer_mats.shape[0])
            else:
                layer_se = np.zeros_like(layer_mean)
            layer_data_by_mode[mode] = {"mean": layer_mean, "se": layer_se}
        
        if per_example_head:
            head_mats = np.stack(per_example_head, axis=0)
            head_mean = head_mats.mean(axis=0)
            head_data_by_mode[mode] = {"mean": head_mean}
    
    has_layer_data = bool(layer_data_by_mode)
    has_head_data = bool(head_data_by_mode)
    
    if not has_layer_data and not has_head_data:
        print("No examples processed; check inputs.")
        return
    
    # Determine most common gold positions
    gold_idxs = None
    if gold_positions_list:
        most_common_gold = Counter(gold_positions_list).most_common(1)[0][0]
        gold_idxs = most_common_gold
    elif "matched" in layer_data_by_mode and doc_offset is not None:
        doc_means = layer_data_by_mode["matched"]["mean"][:, doc_offset:]
        last_layer = doc_means[-1]
        top2 = np.argsort(-last_layer)[:2]
        gold_idxs = (int(top2[0]), int(top2[1]))
    
    # Determine attention focus per mode
    attention_summary = {}
    for mode, positions in attention_positions_by_mode.items():
        if positions:
            pos_counts = Counter(positions)
            ordered = [int(p) for p, _ in pos_counts.most_common()]
            attention_summary[mode] = ordered
        else:
            attention_summary[mode] = []
    
    doc_offset_value = doc_offset if doc_offset is not None else 4
    num_documents_value = num_docs_detected if num_docs_detected is not None else 18
    
    # Save metadata
    comparison_bits = []
    if bucket_name:
        comparison_bits.append(bucket_name)
    if args.analysis_type:
        comparison_bits.append(args.analysis_type)
    comparison_label = " | ".join(comparison_bits)
    # Infer dataset from input result paths: /results/neoqa/... -> NeoQA, /results/musique/... -> MuSiQue.
    dataset_label = ""
    for path in result_files.values():
        p = str(path).lower()
        if "/neoqa/" in p or "\\neoqa\\" in p:
            dataset_label = "NeoQA"
            break
        if "/musique/" in p or "\\musique\\" in p:
            dataset_label = "MuSiQue"
            break
        if "/2wiki/" in p or "\\2wiki\\" in p:
            dataset_label = "2Wiki"
            break
    metadata_common = {
        "gold_positions": list(gold_idxs) if gold_idxs else [],
        "doc_offset": doc_offset_value,
        "num_documents": num_documents_value,
        "num_examples": {mode: int(count) for mode, count in mode_example_counts.items()},
        "attention_positions": attention_summary,
        "modes": sorted([mode for mode, count in mode_example_counts.items() if count > 0]),
        "bucket": bucket_name or "",
        "analysis_type": args.analysis_type or "",
        "comparison_label": comparison_label,
        "dataset": dataset_label,
    }
    metadata_common["gold_positions_one_based"] = to_one_based_doc_indices(metadata_common["gold_positions"])
    
    modes_list = metadata_common["modes"]
    reference_mode = None
    diff_pairs: List[List[str]] = []
    if args.analysis_type == "matched_over_na":
        if "matched" in modes_list and "na" in modes_list:
            reference_mode = "matched"
            diff_pairs = [["matched", "na"]]
    elif args.analysis_type == "unmatched_over_na":
        if "unmatched" in modes_list and "na" in modes_list:
            reference_mode = "unmatched"
            diff_pairs = [["unmatched", "na"]]
    elif args.analysis_type == "both_over_na":
        if "matched" in modes_list and "na" in modes_list:
            reference_mode = "matched"
            diff_pairs.append(["matched", "na"])
        if "unmatched" in modes_list and "na" in modes_list:
            diff_pairs.append(["unmatched", "na"])
    if reference_mode is None:
        if "matched" in modes_list:
            reference_mode = "matched"
        elif modes_list:
            reference_mode = modes_list[0]
    if not diff_pairs and reference_mode:
        diff_pairs = [[reference_mode, mode] for mode in modes_list if mode != reference_mode]
    metadata_common["reference_mode"] = reference_mode
    metadata_common["diff_pairs"] = diff_pairs

    if has_layer_data:
        layer_metadata = metadata_common.copy()
        layer_metadata["analysis_mode"] = "layer"
        metadata_file = out_dir / "attention_metadata.json"
        with open(metadata_file, "w") as f:
            json.dump(layer_metadata, f, indent=2)
    
    if has_head_data:
        head_metadata = metadata_common.copy()
        head_metadata["analysis_mode"] = "head"
        if valid_layers is not None:
            layer_start, layer_end = valid_layers
            head_metadata["valid_layers"] = f"{layer_start}-{layer_end}"
        metadata_file = out_dir / "head_analysis_metadata.json"
        with open(metadata_file, "w") as f:
            json.dump(head_metadata, f, indent=2)
    
    # Save layer-wise data files
    for mode, stats in layer_data_by_mode.items():
        mean_path = out_dir / f"layer_span_mean_{mode}.npy"
        se_path = out_dir / f"layer_span_se_{mode}.npy"
        np.save(mean_path, stats["mean"])
        np.save(se_path, stats["se"])
    
    # Save head-wise data files
    for mode, stats in head_data_by_mode.items():
        mean_path = out_dir / f"head_span_mean_{mode}.npy"
        np.save(mean_path, stats["mean"])
    
    # Save matched-vs-other diffs when possible
    if "matched" in layer_data_by_mode:
        matched_mean = layer_data_by_mode["matched"]["mean"]
        for mode, stats in layer_data_by_mode.items():
            if mode == "matched":
                continue
            diff = matched_mean - stats["mean"]
            np.save(out_dir / f"layer_span_mean_diff_matched_vs_{mode}.npy", diff)
    
    if "matched" in head_data_by_mode:
        matched_head_mean = head_data_by_mode["matched"]["mean"]
        for mode, stats in head_data_by_mode.items():
            if mode == "matched":
                continue
            diff = matched_head_mean - stats["mean"]
            np.save(out_dir / f"head_span_mean_diff_matched_vs_{mode}.npy", diff)
    
    print(f"\nData extraction complete!")
    if has_layer_data:
        print("  Layer-wise example counts:")
        for mode in sorted(layer_data_by_mode.keys()):
            count = mode_example_counts.get(mode, 0)
            print(f"    - {mode}: n={count}")
    if has_head_data:
        print("  Head-wise example counts:")
        for mode in sorted(head_data_by_mode.keys()):
            count = mode_example_counts.get(mode, 0)
            print(f"    - {mode}: n={count}")
    print(f"  Output directory: {out_dir}")
    print(f"\nNext steps:")
    if has_layer_data:
        print(f"  Layer-wise:")
        print(f"    1. Run: python -m src.att_heatmap.plot_layer_heatmaps --data-dir {out_dir}")
        print(f"    2. Run: python -m src.att_heatmap.plot_gold_focus_curve --data-dir {out_dir}")
        print(f"    3. Run: python -m src.att_heatmap.plot_span_bar_comparison --data-dir {out_dir}")
    if has_head_data:
        print(f"  Head-wise:")
        print(f"    1. Run: python -m src.att_heatmap.plot_head_heatmaps --data-dir {out_dir}")


if __name__ == "__main__":
    main()
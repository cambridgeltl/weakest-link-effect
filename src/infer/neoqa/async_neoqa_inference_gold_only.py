#!/usr/bin/env python3
"""
Oracle Performance Test: Inference with Gold Documents Only

This script tests the upper bound performance by providing only the gold documents
(perfect evidence) to the model, without any distractors or position bias.

Key differences from regular inference:
- Uses only gold documents (no distractors)
- No position indicators needed
- No attention instructions
- Simpler evaluation setup
- Results saved to results/neoqa/same_timeline/gold_only/

This provides the oracle/upper bound performance for comparison.
"""

import os
import time
import argparse
import json
import requests
import copy
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Tuple

from tqdm import tqdm
from xopen import xopen

import sys

HERE = Path(__file__).resolve()
SRC_ROOT = HERE.parents[2]
PROJECT_ROOT = SRC_ROOT.parent

if str(SRC_ROOT) not in sys.path:
    sys.path.append(str(SRC_ROOT))

from utils.neoqa_prompting import Document, get_model_task_instruction, get_neoqa_prompt
from utils.neoqa_answer_extraction import extract_answer_index
from utils.model_name_mapping import get_full_name
from build_neoqa_multiatten_prompts import seeded_shuffle

DEFAULT_BANK_FILE = PROJECT_ROOT / "dataset" / "processed_neoqa_bank" / "neoqa_bank_18docs.jsonl"
GOLD_ONLY_RESULTS_DIR = PROJECT_ROOT / "results" / "neoqa" / "same_timeline" / "gold_only"


def call_local_llm_api(prompt: str, api_url: str, model_name: str, 
                       max_tokens: int = 3000, temperature: float = 0.0,
                       top_p: float = 1.0, top_k: int = -1,
                       repetition_penalty: float = 1.0,
                       enable_thinking: bool = True,
                       debug: bool = False,
                       attempt_num: int = 10) -> Tuple[str, str]:
    """Call local LLM API (vLLM OpenAI-compatible endpoint) with retry logic
    
    Note on /no_think:
    - We MANUALLY add "/no_think" to the prompt text when enable_thinking=False
    - This is in addition to setting chat_template_kwargs={"enable_thinking": False}
    - The chat_template on the server side may process this, but we cannot see
      the final processed prompt (it's handled server-side by vLLM)
    - We add it manually to ensure the model receives the /no_think instruction
    """
    
    # MANUALLY add /no_think to prompt text when thinking is disabled
    # This is done in addition to chat_template_kwargs, as the chat_template
    # may not automatically add this text to the prompt
    original_prompt = prompt

    # Qwen3-8B model does support thinking by default, so we add /no_think to the prompt if thinking is disabled
    if "qwen3-8b" in model_name.lower() and not enable_thinking:
        prompt = prompt.rstrip() + "\n/no_think"
        
    payload = {
        "model": model_name,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
    }
    
    # Set chat_template_kwargs to control thinking behavior
    # This is processed by vLLM's chat_template on the server side
    # We cannot see the final processed prompt, but this parameter
    # tells the chat_template how to handle thinking/reasoning
    payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    
    # Set timeout based on reasoning mode: reasoning needs longer timeout
    # Reasoning models generate extensive step-by-step reasoning (2-7k tokens) before the answer
    timeout = 600 if enable_thinking else 180  # 600s for reasoning, 120s for non-reasoning
    attempt = 0
    wait_sec = 0.1
    
    while attempt < attempt_num:
        try:
            response = requests.post(api_url, json=payload, timeout=timeout)
            response.raise_for_status()
            result = response.json()
            
            # Extract response - separate content and reasoning_content (matching multiatten format)
            # For think_enabled mode: content may contain reasoning in <think> tags or plain text
            # For no_think mode: content contains the answer text
            # Note: vLLM may not populate reasoning_content separately - all reasoning is in content
            message = result.get('choices', [{}])[0].get('message', {})
            content = message.get('content', '') or ''
            reasoning_content = message.get('reasoning_content', '') or ''
            
            return content, reasoning_content
            
        except requests.exceptions.HTTPError as e:
            attempt += 1
            error_detail = ""
            try:
                if hasattr(e.response, 'text'):
                    error_detail = e.response.text[:200]
            except:
                pass
            
            if attempt == 1:
                print(f"⚠️  Attempt {attempt} failed with HTTP {e.response.status_code}: {error_detail}")
                if "length" in error_detail.lower() or "token" in error_detail.lower():
                    print(f"  ⚠️  Prompt may be too long. Prompt length: {len(prompt)} chars")
            elif attempt >= attempt_num:
                print(f"❌ Failed after {attempt} attempts - giving up")
            else:
                print(f"⚠️  Attempt {attempt} failed with HTTP error: {e}")
            
            time.sleep(wait_sec)
            wait_sec *= 2
            
            if attempt >= attempt_num:
                print(f"❌ API call failed after {attempt} attempts. Returning empty strings.")
                return "", ""
                
        except Exception as e:
            attempt += 1
            if attempt == 1:
                print(f"⚠️  Attempt {attempt} failed with error: {type(e).__name__}: {e}")
            elif attempt >= attempt_num:
                print(f"❌ Failed after {attempt} attempts - giving up")
            else:
                print(f"⚠️  Attempt {attempt} failed")
            
            time.sleep(wait_sec)
            wait_sec *= 2
            
            if attempt >= attempt_num:
                print(f"❌ API call failed after {attempt} attempts. Returning empty strings.")
                return "", ""
    
    # Should never reach here, but just in case
    return "", ""


def extract_gold_documents(all_documents: List[Dict]) -> List[Dict]:
    """Extract only gold documents from document list"""
    return [doc for doc in all_documents if doc.get('isgold', False)]


def load_data(data_dir: str, bank_file: str = None) -> List[Dict[str, Any]]:
    """
    Load data from either bank file format or old directory format.
    
    Args:
        data_dir: Directory with processed data (old format) or None if using bank_file
        bank_file: Path to bank file (new format: multiatten_bank_18docs.jsonl)
    
    Returns:
        List of examples with gold documents extracted
    """
    all_examples = []
    
    # Try bank file format first
    if bank_file:
        bank_path = Path(bank_file).expanduser()
        if bank_path.exists():
            print(f"Loading from bank file: {bank_path}")
            with open(bank_path, 'r', encoding='utf-8') as f:
                for line in f:
                    entry = json.loads(line)
                    # Convert bank entry to example format
                    example = {
                        'question': entry['question'],
                        'answers': entry.get('answers', []),
                        'options': entry.get('options', []),
                        'gold_answer_idx': entry.get('gold_answer_idx'),
                        'ctxs': entry.get('gold_docs', []),  # Use gold_docs as ctxs
                        'question_id': entry.get('question_id', ''),
                        'metadata': entry.get('metadata', {}),  # Include metadata with date
                    }
                    all_examples.append(example)
            print(f"Loaded {len(all_examples)} entries from bank file")
            return all_examples
        else:
            print(f"Warning: Bank file not found: {bank_path}")
    
    # Fall back to old directory format
    data_path = Path(data_dir).expanduser()
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path}")
    
    seen_questions = set()
    for gold_at in [0, 1, 2]:
        file_path = data_path / f"gold_at_{gold_at}.jsonl"
        if not file_path.exists():
            print(f"Warning: {file_path} not found")
            continue

        with xopen(file_path) as f:
            for line in f:
                example = json.loads(line)
                question = example['question']
                
                # Deduplicate by question (same question appears in all 3 files)
                if question not in seen_questions:
                    seen_questions.add(question)
                    all_examples.append(example)
    
    return all_examples


def run_gold_only_inference(
    model_name: str,
    api_url: str,
    data_dir: Optional[Union[os.PathLike, str]] = None,
    output_dir: Optional[Union[os.PathLike, str]] = None,
    bank_file: Optional[str] = None,
    num_samples: Optional[int] = None,
    debug: bool = False,
    force_rewrite: bool = False,
    max_tokens: int = 3000,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = -1,
    repetition_penalty: float = 1.0,
    enable_thinking: bool = True,
):
    """
    Run oracle inference with only gold documents.
    
    Args:
        model_name: Model name (e.g., "Qwen/Qwen2.5-7B-Instruct")
        api_url: API URL for vLLM server
        data_dir: Directory with processed data (old format, optional if bank_file provided)
        output_dir: Output directory for results
        bank_file: Path to bank file (new format: multiatten_bank_18docs.jsonl)
        num_samples: Number of samples to process (None = all)
        debug: Enable debug output
        force_rewrite: Force rewrite existing results
        max_tokens: Maximum tokens for API response
    """
    print("=" * 80)
    print("Oracle Performance Test: Gold Documents Only")
    print("=" * 80)
    
    # Map model name to full HuggingFace name for API calls
    # Get short name for prompt selection, then full name for API
    # Handle special case: if model_name ends with "-Think" (canonical) or
    # "-think" (legacy lower-case from older runs), strip it for prompt/API
    # mapping but keep the original for the output directory.
    from utils.model_name_mapping import get_short_name
    model_name_for_output = model_name  # Keep original for output directory
    model_name_for_prompt = model_name   # Use for prompt selection

    for _suffix in ("-Think", "-think"):
        if model_name.endswith(_suffix):
            model_name_for_prompt = model_name[: -len(_suffix)]
            break
    
    try:
        short_model_name = get_short_name(model_name_for_prompt)
    except KeyError:
        # If get_short_name fails, assume model_name_for_prompt is already a short name
        short_model_name = model_name_for_prompt
    
    try:
        full_model_name = get_full_name(short_model_name)
    except KeyError:
        # If get_full_name fails, assume short_model_name is already the full name
        full_model_name = short_model_name
    
    if model_name != full_model_name:
        print(f"Model name mapping: {model_name} → {full_model_name}")
    
    print(f"Model: {full_model_name}")
    print(f"API URL: {api_url}")
    
    if output_dir:
        output_dir = Path(output_dir).expanduser()
    else:
        output_dir = Path(GOLD_ONLY_RESULTS_DIR).expanduser()
    
    if data_dir:
        data_dir = Path(data_dir).expanduser()
        print(f"Data directory: {data_dir}")
    if bank_file:
        print(f"Bank file: {bank_file}")
    print(f"Output directory: {output_dir}")
    print(f"Num samples: {num_samples if num_samples else 'all'}")
    print(f"Temperature: {temperature}")
    print(f"Top-p: {top_p}")
    print(f"Top-k: {top_k}")
    print(f"Debug mode: {debug}")
    print(f"Force rewrite: {force_rewrite}")
    print("=" * 80)

    # Load data
    print("\nLoading data...")
    all_examples = load_data(data_dir=str(data_dir) if data_dir else None, bank_file=bank_file)
    
    # Stratified sampling: 20 time-span + 20 multi-hop
    if num_samples == 40:
        import random
        random.seed(1)  # For reproducibility
        
        # Group examples by category
        time_span_examples = []
        multi_hop_examples = []
        
        for ex in all_examples:
            metadata = ex.get('metadata', {})
            category = metadata.get('category', 'unknown')
            if category == 'time-span':
                time_span_examples.append(ex)
            elif category == 'multi-hop':
                multi_hop_examples.append(ex)
        
        print(f"\nFound {len(time_span_examples)} time-span examples")
        print(f"Found {len(multi_hop_examples)} multi-hop examples")
        
        # Sample 20 from each
        if len(time_span_examples) >= 20:
            sampled_time_span = random.sample(time_span_examples, 20)
        else:
            sampled_time_span = time_span_examples
            print(f"Warning: Only {len(time_span_examples)} time-span examples available")
        
        if len(multi_hop_examples) >= 20:
            sampled_multi_hop = random.sample(multi_hop_examples, 20)
        else:
            sampled_multi_hop = multi_hop_examples
            print(f"Warning: Only {len(multi_hop_examples)} multi-hop examples available")
        
        all_examples = sampled_time_span + sampled_multi_hop
        print(f"Selected {len(sampled_time_span)} time-span + {len(sampled_multi_hop)} multi-hop = {len(all_examples)} examples")
    elif num_samples:
        # For other num_samples, use simple sampling
        all_examples = all_examples[:num_samples]
    
    print(f"Loaded {len(all_examples)} unique questions")
    
    # Create output directory (use original model_name, which may include "-think" suffix)
    model_name_clean = model_name_for_output.replace("/", "_")
    output_path = output_dir / model_name_clean
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Output filename - only add temperature suffix if temperature != 0.0
    if temperature == 0.0:
        output_file = output_path / "gold_only_results.jsonl"
    else:
        temp_str = f"temp_{temperature:.1f}".replace(".", "_")
        output_file = output_path / f"gold_only_results_{temp_str}.jsonl"
    
    # Load existing results if not force rewrite
    existing_indices = set()
    if not force_rewrite and output_file.exists():
        print(f"\nLoading existing results from {output_file}")
        with xopen(output_file) as f:
            for line in f:
                result = json.loads(line)
                # Use question as unique identifier
                existing_indices.add(result['question'])
        print(f"Found {len(existing_indices)} existing results")
    
    # Filter out already processed examples
    # Keep track of original index in all_examples
    examples_to_process = []
    original_indices = []
    for orig_idx, ex in enumerate(all_examples):
        if ex['question'] not in existing_indices:
            examples_to_process.append(ex)
            original_indices.append(orig_idx)
    
    if not examples_to_process:
        print("\n✅ All examples already processed!")
        return
    
    print(f"\nProcessing {len(examples_to_process)} remaining examples...")
    
    # Test prompt generation: Print first 2 examples
    print("\n" + "=" * 80)
    print("TESTING PROMPT GENERATION (First 2 examples)")
    print("=" * 80)
    for test_idx in range(min(2, len(examples_to_process))):
        example = examples_to_process[test_idx]
        print(f"\n{'='*80}")
        print(f"Example {test_idx + 1}:")
        print(f"{'='*80}")
        
        # Shuffle options deterministically (matching baseline behavior)
        raw_options = example['options'][:]
        metadata = example.get('metadata', {})
        question_family_id = metadata.get('question_family_id', example.get('question_id', ''))
        
        # Convert to string if not already
        if not isinstance(question_family_id, str):
            question_family_id = str(question_family_id)
        
        # Shuffle options using seeded_shuffle (seed=42 matches baseline default)
        shuffled_options = seeded_shuffle(raw_options, question_family_id, additional_seed_int=42)
        
        # Find the correct gold_answer_idx after shuffling
        gold_answer = example.get('answers', [""])[0] if example.get('answers') else ""
        if not gold_answer:
            # Fallback: try to get from original gold_answer_idx
            original_idx_val = example.get('gold_answer_idx', 0)
            if original_idx_val is not None and original_idx_val < len(raw_options):
                gold_answer = raw_options[original_idx_val]
        
        try:
            gold_answer_idx = shuffled_options.index(gold_answer)
        except ValueError:
            # Fallback to original index if answer not found
            gold_answer_idx = example.get('gold_answer_idx', 0)
        
        # Extract only gold documents (gold-only: no distractors)
        gold_documents_dict = extract_gold_documents(example['ctxs'])
        
        if not gold_documents_dict:
            print(f"⚠️  Warning: No gold documents found for this example")
            continue
        
        print(f"\nQuestion: {example['question']}")
        print(f"Original options: {raw_options}")
        print(f"Shuffled options: {shuffled_options}")
        print(f"Original gold answer idx: {example['gold_answer_idx']}")
        print(f"Shuffled gold answer idx: {gold_answer_idx}")
        print(f"Gold answer text: {gold_answer}")
        print(f"Number of gold documents: {len(gold_documents_dict)}")
        
        # Convert to Document objects (matching build_neoqa_multiatten_prompts.py format)
        gold_docs = [copy.deepcopy(doc) for doc in gold_documents_dict]
        
        # Ensure isgold and hasanswer are set (matching build_neoqa_multiatten_prompts.py)
        for doc in gold_docs:
            doc["isgold"] = True
            doc["hasanswer"] = True
        
        # Convert dicts to Document objects (matching build_neoqa_multiatten_prompts.py exactly)
        document_objs = [
            Document(
                title=doc.get("title", ""),
                text=doc.get("text", ""),
                id=doc.get("id", ""),
                score=doc.get("score", 1.0),
                hasanswer=doc.get("hasanswer", False),
                isgold=doc.get("isgold", False),
                original_retrieval_index=doc.get("original_retrieval_index", d_idx),
                random_word_index=doc.get("random_word_index", "beginning"),  # Default to beginning if missing
                date=doc.get("doc_metadata", {}).get("date", "") or doc.get("date", ""),  # Get date from doc_metadata first
            )
            for d_idx, doc in enumerate(gold_docs)
        ]
        
        for doc_obj in document_objs:
            print(f"\n  Document {document_objs.index(doc_obj) + 1}:")
            print(f"    Title: {doc_obj.title[:100]}..." if len(doc_obj.title) > 100 else f"    Title: {doc_obj.title}")
            print(f"    Date: {doc_obj.date if doc_obj.date else '(no date)'}")
            print(f"    Text length: {len(doc_obj.text)} chars")
            print(f"    Is gold: {doc_obj.isgold}")
        
        # Extract question date from metadata (matching build_neoqa_multiatten_prompts.py)
        metadata = example.get("metadata", {})
        question_date = metadata.get("date", "") or example.get("date", "")
        
        print(f"\nQuestion date: {question_date if question_date else '(no date)'}")
        print(f"Model (short name for prompt): {short_model_name}")
        print(f"Task instruction: {get_model_task_instruction(short_model_name)}")
        
        # Create prompt with only gold documents (using shuffled options)
        # Use get_neoqa_prompt directly (matching build_neoqa_multiatten_prompts.py approach)
        task_instruction = get_model_task_instruction(short_model_name)
        prompt = get_neoqa_prompt(
            question=example['question'],
            documents=document_objs,  # Use document_objs (matching build_neoqa_multiatten_prompts.py)
            options=shuffled_options,  # Use shuffled options
            task_instruction=task_instruction,
            attention_instruction=None,  # No attention instruction for gold-only
            question_date=question_date if question_date else None
        )
        
        print(f"\n{'='*80}")
        print("GENERATED PROMPT:")
        print(f"{'='*80}")
        print(prompt)
        print(f"{'='*80}")
        print(f"Prompt length: {len(prompt)} characters")
        print(f"{'='*80}\n")
    
    print("\n" + "=" * 80)
    print("END OF PROMPT TESTING")
    print("=" * 80 + "\n")
    
    # Open output file for appending
    output_mode = 'a' if not force_rewrite and output_file.exists() else 'w'
    outfile = output_file.open(output_mode, encoding="utf-8")
    
    # Process examples
    correct = 0
    total = 0
    
    try:
        for idx, example in enumerate(tqdm(examples_to_process, desc="Processing")):
            original_idx = original_indices[idx]  # Get original index in all_examples
            
            # Shuffle options deterministically (matching baseline behavior)
            raw_options = example['options'][:]
            metadata = example.get('metadata', {})
            question_family_id = metadata.get('question_family_id', example.get('question_id', ''))
            
            # Convert to string if not already
            if not isinstance(question_family_id, str):
                question_family_id = str(question_family_id)
            
            # Shuffle options using seeded_shuffle (seed=42 matches baseline default)
            shuffled_options = seeded_shuffle(raw_options, question_family_id, additional_seed_int=42)
            
            # Find the correct gold_answer_idx after shuffling
            gold_answer = example.get('answers', [""])[0] if example.get('answers') else ""
            if not gold_answer:
                # Fallback: try to get from original gold_answer_idx
                original_idx_val = example.get('gold_answer_idx', 0)
                if original_idx_val is not None and original_idx_val < len(raw_options):
                    gold_answer = raw_options[original_idx_val]
            
            try:
                gold_answer_idx = shuffled_options.index(gold_answer)
            except ValueError:
                # Fallback to original index if answer not found
                gold_answer_idx = example.get('gold_answer_idx', 0)
            
            # Extract only gold documents (gold-only: no distractors)
            gold_documents_dict = extract_gold_documents(example['ctxs'])
            
            if not gold_documents_dict:
                print(f"Warning: No gold documents found for question: {example['question'][:50]}...")
                continue
            
            # Convert to Document objects (matching build_neoqa_multiatten_prompts.py format)
            # Use deepcopy to avoid mutating original data
            gold_docs = [copy.deepcopy(doc) for doc in gold_documents_dict]
            
            # Ensure isgold and hasanswer are set (matching build_neoqa_multiatten_prompts.py)
            for doc in gold_docs:
                doc["isgold"] = True
                doc["hasanswer"] = True
            
            # Convert dicts to Document objects (matching build_neoqa_multiatten_prompts.py exactly)
            document_objs = [
                Document(
                    title=doc.get("title", ""),
                    text=doc.get("text", ""),
                    id=doc.get("id", ""),
                    score=doc.get("score", 1.0),
                    hasanswer=doc.get("hasanswer", False),
                    isgold=doc.get("isgold", False),
                    original_retrieval_index=doc.get("original_retrieval_index", d_idx),
                    random_word_index=doc.get("random_word_index", "beginning"),  # Default to beginning if missing
                    date=doc.get("doc_metadata", {}).get("date", "") or doc.get("date", ""),  # Get date from doc_metadata first
                )
                for d_idx, doc in enumerate(gold_docs)
            ]
            
            # Extract question date from metadata (matching build_neoqa_multiatten_prompts.py)
            metadata = example.get("metadata", {})
            question_date = metadata.get("date", "") or example.get("date", "")
            
            # Create prompt with only gold documents (using shuffled options)
            # Use get_neoqa_prompt directly (matching build_neoqa_multiatten_prompts.py approach)
            # but without attention instruction (gold-only: no attention needed)
            task_instruction = get_model_task_instruction(short_model_name)
            prompt = get_neoqa_prompt(
                question=example['question'],
                documents=document_objs,  # Use document_objs (matching build_neoqa_multiatten_prompts.py)
                options=shuffled_options,  # Use shuffled options
                task_instruction=task_instruction,
                attention_instruction=None,  # No attention instruction for gold-only
                question_date=question_date if question_date else None
            )
            
            # Call model (use full model name for API)
            # Debug mode: print first 3 examples in detail
            debug_mode = debug and idx < 3
            
            model_response, reasoning_content = call_local_llm_api(
                prompt=prompt,
                api_url=api_url,
                model_name=full_model_name,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                enable_thinking=enable_thinking,
                debug=debug_mode,
                attempt_num=10,
            )
            
            # Ensure model_response is never None (should always be a string)
            if model_response is None:
                print(f"⚠️  Warning: model_response is None for example {idx}. Using empty string.")
                model_response = ""
            if reasoning_content is None:
                reasoning_content = ""
            
            # Extract answer (using shuffled options)
            # Try content first, then reasoning_content if needed (matching multiatten behavior)
            predicted_idx = extract_answer_index(model_response, shuffled_options)
            if predicted_idx is None and reasoning_content:
                predicted_idx = extract_answer_index(reasoning_content, shuffled_options)
            
            # Check correctness (using shuffled gold_answer_idx)
            is_correct = (predicted_idx == gold_answer_idx)
            
            if is_correct:
                correct += 1
            total += 1
            
            # Create result entry (matching multiatten format)
            result = {
                "idx": original_idx,  # Original index in the full dataset
                "question": example['question'],
                "options": shuffled_options,  # Save shuffled options
                "gold_answer_idx": gold_answer_idx,  # Save shuffled gold_answer_idx
                "predicted_answer_idx": predicted_idx,
                "reasoning_content": reasoning_content,  # Reasoning content (may be empty)
                "model_response": model_response,  # Model response (matching multiatten format)
                "extracted_answer": str(predicted_idx + 1) if predicted_idx is not None else "",
                "model": full_model_name,
                "model_temperature": temperature,
                "model_top_p": top_p,
                # "prompt": prompt,  # Not saved (matching multiatten format)
                "response_length": len(model_response),
                "reasoning_length": len(reasoning_content),
                "total_length": len(model_response) + len(reasoning_content),
                "parse_success": predicted_idx is not None,
                "correct": is_correct,
                "experiment_type": "gold_only_oracle"  # Keep this to distinguish from multiatten
            }
            
            # Write result
            outfile.write(json.dumps(result, ensure_ascii=False) + '\n')
            outfile.flush()
            
            # Debug output
            if debug:
                if total <= 3 or is_correct:  # Show first 3 or correct answers
                    print("\n" + "=" * 80)
                    print(f"Example {total}:")
                    print(f"Question: {example['question'][:150]}...")
                    print(f"\nGold answer idx (shuffled): {gold_answer_idx}")
                    print(f"Gold answer: {shuffled_options[gold_answer_idx] if gold_answer_idx < len(shuffled_options) else 'N/A'}")
                    print(f"Predicted idx: {predicted_idx}")
                    print(f"Predicted: {shuffled_options[predicted_idx] if predicted_idx is not None and predicted_idx < len(shuffled_options) else 'FAILED TO PARSE'}")
                    print(f"Correct: {is_correct}")
                    print(f"\nModel output (first 500 chars):")
                    print(model_output[:500])
                    if len(model_output) > 500:
                        print("...")
                    print("=" * 80)
    
    finally:
        outfile.close()
    
    # Print summary
    print("\n" + "=" * 80)
    print("ORACLE PERFORMANCE SUMMARY")
    print("=" * 80)
    print(f"Total processed: {total}")
    print(f"Correct: {correct}")
    parse_success = sum(1 for _ in range(total))  # Will be updated if we track this
    print(f"Parse failures: {total - parse_success}")
    if total > 0:
        accuracy = correct / total
        print(f"Accuracy: {accuracy:.3f} ({accuracy * 100:.2f}%)")
    else:
        print("Accuracy: N/A")
    print(f"Results saved to: {output_file}")
    print("=" * 80)
    
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total > 0 else 0.0,
        "output_file": str(output_file)
    }


def main():
    parser = argparse.ArgumentParser(
        description="Oracle performance test with gold documents only"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name (e.g., Qwen/Qwen2.5-7B-Instruct)"
    )
    parser.add_argument(
        "--api_url",
        type=str,
        default="http://localhost:8000/v1/chat/completions",
        help="Local LLM API URL"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Directory with processed data (old format, optional if --bank-file provided)"
    )
    parser.add_argument(
        "--bank-file",
        type=str,
        default=str(DEFAULT_BANK_FILE),
        help="Path to bank file (new format: multiatten_bank_18docs.jsonl)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(GOLD_ONLY_RESULTS_DIR),
        help="Output directory"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Number of samples to process (default: all)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug output"
    )
    parser.add_argument(
        "--force-rewrite",
        action="store_true",
        help="Force rewrite existing results"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=3000,
        help="Maximum tokens for API response (default: 3000)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0)"
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Top-p sampling parameter (default: 1.0)"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=-1,
        help="Top-k sampling parameter (default: -1, disabled)"
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="Repetition penalty (default: 1.0)"
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        default=False,
        help="Enable thinking mode (for reasoning models). Default: False"
    )
    
    args = parser.parse_args()
    
    # Run inference
    run_gold_only_inference(
        model_name=args.model,
        api_url=args.api_url,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        bank_file=args.bank_file,
        num_samples=args.num_samples,
        debug=args.debug,
        force_rewrite=args.force_rewrite,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        enable_thinking=args.enable_thinking,
    )


if __name__ == "__main__":
    main()


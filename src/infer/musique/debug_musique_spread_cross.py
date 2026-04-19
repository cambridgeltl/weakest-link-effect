#!/usr/bin/env python3
"""
Debug script for MuSiQue spread and cross experiments.

This script:
1. Loads examples from MuSiQue bank
2. Tests spread experiments (gold docs in same bucket with different distances)
3. Tests cross experiments (gold docs across different buckets)
4. Saves results to results_debug/musique/{model_name}/

Spread configurations:
- beginning: dist1, dist2, dist3
- midsection: dist1, dist2, dist3
- tail: dist1, dist2, dist3

Cross configurations:
- beginning_midsection: idx0, idx1, idx2
- beginning_tail: idx0, idx1, idx2
- midsection_tail: idx0, idx1, idx2

Usage:
    python debug_musique_spread_cross.py \
        --model Qwen/Qwen3-8B \
        --api_base http://localhost:8000/v1 \
        --bank_file dataset/processed_musique_bank/musique_bank_18docs.jsonl \
        --num_examples 10
"""

import argparse
import copy
import json
import os
import re
import sys
import time
import requests
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from transformers import AutoTokenizer

# Add baseline evaluation classes to path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BASELINE_ROOT = PROJECT_ROOT / "baseline" / "MoreDocsSameLen"
if str(BASELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(BASELINE_ROOT))

# Change to baseline directory for imports to work
# Note: These imports are optional and may not be available in all environments
original_cwd = os.getcwd()
try:
    if BASELINE_ROOT.exists():
        os.chdir(BASELINE_ROOT)
    try:
        from evaluation_classes.MusiQue_metrics.answer import (
            AnswerMetric, normalize_answer, compute_f1, compute_exact
        )
    except ImportError:
        # These functions are not currently used in run_musique_spread.py or run_musique_cross.py
        # If needed in the future, install the evaluation_classes module
        AnswerMetric = None
        normalize_answer = None
        compute_f1 = None
        compute_exact = None
finally:
    os.chdir(original_cwd)


# MuSiQue bucket configuration (18 docs: 3 buckets of 6)
BUCKET_CONFIG = {
    "beginning": {"label": "b", "base": 0, "slots": list(range(0, 6))},
    "midsection": {"label": "m", "base": 6, "slots": list(range(6, 12))},
    "tail": {"label": "t", "base": 12, "slots": list(range(12, 18))},
}

BUCKET_PAIRS = [
    ("beginning", "midsection"),
    ("beginning", "tail"),
    ("midsection", "tail"),
]


def extract_answer_from_response(response_text: str) -> Dict[str, Any]:
    """Extract answer and reasoning from model response in MuSiQue format.
    
    Follows the baseline extraction method from MoreDocsSameLen:
    1. Clean response by removing markers like [/INST], *Answer*:, etc.
    2. Extract JSON dict using regex
    3. Handle escape characters and parse with eval/json.loads
    
    Args:
        response_text: The raw response text from the model
    Returns:
        Dict with keys: is_answerable, answer_content (defaults if extraction fails)
    """
    # Ensure response_text is a string
    if response_text is None:
        response_text = ""
    if not isinstance(response_text, str):
        response_text = str(response_text)
    
    # Step 1: Clean response (similar to get_only_response in baseline)
    cleaned_response = response_text
    if '[/INST]' in cleaned_response:
        cleaned_response = cleaned_response[cleaned_response.find("[/INST]")+len("[/INST]"):].strip()
    elif "So, the answer is:" in cleaned_response:
        cleaned_response = cleaned_response[cleaned_response.rfind("So, the answer is:") + len("So, the answer is:"):].strip()
        if cleaned_response == "":
            cleaned_response = "No answer"
    elif "Aspect-based summary:" in cleaned_response:
        cleaned_response = cleaned_response[cleaned_response.rfind("Aspect-based summary:") + len("Aspect-based summary:"):].strip()
    elif cleaned_response.rfind("*Answer*:") != -1:
        cleaned_response = cleaned_response[cleaned_response.rfind("*Answer*:") + len("*Answer*:"):].strip()
    
    # Step 2: Extract JSON dict using regex (similar to postprocess in baseline)
    # Use re.DOTALL to match newlines (baseline-prompt responses may contain \n)
    answer_dict_match = re.search(r'\{.*\}', cleaned_response, re.DOTALL)
    if answer_dict_match is None:
        # If no JSON found, return default dict
        return {"is_answerable": True, "answer_content": cleaned_response.strip()}
    
    str_dict = answer_dict_match.group(0)
    
    # Step 3: Handle escape characters (from baseline postprocess)
    str_dict = str_dict.replace("'s", "\\'s").replace("'t", "\\'t").replace("s' ", "s\\' ")
    str_dict = str_dict.replace("\\\\_", "_").replace("\\_", "_")
    
    # Step 4: Try to parse JSON
    try:
        # First try json.loads (preferred)
        result = json.loads(str_dict)
        if isinstance(result, dict):
            # Ensure answer_content is always a string to avoid .strip() errors
            answer_content = result.get("answer_content", "")
            return {
                "is_answerable": result.get("is_answerable", True),
                "answer_content": str(answer_content).strip()
            }
    except (json.JSONDecodeError, ValueError):
        pass
    
    # If json.loads fails, try eval (as in baseline)
    try:
        result = eval(str_dict)
        if isinstance(result, dict):
            # Ensure answer_content is always a string to avoid .strip() errors
            answer_content = result.get("answer_content", "")
            return {
                "is_answerable": result.get("is_answerable", True),
                "answer_content": str(answer_content).strip()
            }
    except Exception:
        try:
            # Try with closing quote fix (from baseline)
            str_dict_fixed = str_dict.replace("}", "'}")
            result = eval(str_dict_fixed)
            if isinstance(result, dict):
                # Ensure answer_content is always a string to avoid .strip() errors
                answer_content = result.get("answer_content", "")
                return {
                    "is_answerable": result.get("is_answerable", True),
                    "answer_content": str(answer_content).strip()
                }
        except Exception:
            pass
    
    # If all parsing fails, try to extract answer_content from the JSON string using regex
    # This prevents storing the entire JSON string in answer_content
    answer_match = re.search(r'["\']answer_content["\']\s*:\s*["\']([^"\']*)["\']', str_dict)
    if answer_match:
        extracted_answer = answer_match.group(1)
        return {"is_answerable": True, "answer_content": extracted_answer.strip()}
    
    # Final fallback: return cleaned response instead of raw JSON string
    return {"is_answerable": True, "answer_content": cleaned_response.strip()}


def build_musique_prompt(
    question: str, 
    documents: List[Dict], 
    prompt_id: int = 0,
    attention_instruction: Optional[str] = None,
    enable_thinking: bool = False
) -> str:
    """Build MuSiQue prompt from question and documents.
    
    Args:
        question: The question to answer
        documents: List of document dictionaries
        prompt_id: ID of the prompt template to use
        attention_instruction: Optional attention instruction to add to the prompt
    """
    prompt_file = BASELINE_ROOT / "files" / "prompts" / "MusiQue.json"
    with open(prompt_file, 'r') as f:
        prompt_data = json.load(f)
    
    prompt_template = prompt_data["prompts"][prompt_id % len(prompt_data["prompts"])]
    instructions = prompt_template["instructions"]
    output_format = prompt_template["output_format"]
    
    # Fix: Replace "20 documents" with actual document count to match reality
    # Prompt 0 and 1 mention "20 documents" but we use 18 documents
    num_docs = len(documents)
    instructions = instructions.replace("20 documents", f"{num_docs} documents")
    instructions = instructions.replace("20 document", f"{num_docs} document")
    
    doc_texts = []
    for i, doc in enumerate(documents, 1):
        doc_text = f"Document {i}: {doc.get('title', '')}\n{doc.get('text', '')}"
        doc_texts.append(doc_text)
    
    documents_text = "\n\n".join(doc_texts)
    
    # Add attention instruction if provided
    attention_text = ""
    if attention_instruction:
        attention_text = f"\n{attention_instruction}\n"
    
    prompt = f"""{instructions}{attention_text}

Question: {question}

Documents:
{documents_text}

{output_format}

Please provide your answer in the following format:
{{"is_answerable": true/false, "answer_content": "your answer here"}}"""
    

    return prompt


def debug_baseline_prompt(
    question: str,
    documents: List[Dict],
    attention_instruction: Optional[str] = None,
    enable_thinking: bool = False
) -> str:
    """Build MuSiQue prompt using baseline format.
    
    Args:
        question: The question to answer
        documents: List of document dictionaries with 'text' field
        attention_instruction: Optional attention instruction to add at the end of task instruction
    
    Returns:
        Formatted prompt string in baseline format
    """
    # Baseline task instruction
    instructions = """In this task, you are presented with a question and 18 documents that contain information related to the question. Your goal is to deduce your answer solely from the provided documents. You must not use any external data sources or prior knowledge. 

- Carefully read and analyze each document. 
- Identify relevant information to accurately answer the question. 
- Formulate a short, concise, and precise answer. 
- Exclude irrelevant details from your answer. 
 
Output format: 
Return your answer in the following JSON dictionary structure: 
- If the provided documents contain the answer: { "is_answerable": true, "answer_content": "Your concise answer derived directly from the documents." } 
- If the provided documents do NOT contain sufficient information to answer the question: { "is_answerable": false } 

Important: 
- Ensure that your answer strictly adheres to the information in the provided documents. 
- Do not include speculation, external facts, or personal interpretations."""
    
    # Add attention instruction at the end of task instruction if provided
    if attention_instruction:
        instructions = f"{instructions}\n\n{attention_instruction}"

    # Format documents using baseline format: Document {j}: ```{doc}```
    # Only use 'text' field, not 'title'
    doc_strings = "\n".join([
        f"Document {j}: (Title: {doc.get('title', '')}) ```{doc.get('text', '')}```" 
        for j, doc in enumerate(documents, start=1)
    ])
    
    # Build prompt using baseline format
    prompt = (
        f"*Instructions*: {instructions}\n\n"
        f"*Question*: {question}\n"
        f"*The documents*:\n{doc_strings}\n"
    )
    

    return prompt


def call_vllm_api(
    prompt: str,
    api_base: str,
    model_name: str,
    temperature: float = 0.0,
    max_tokens: int = 3000,
    top_p: float = 1.0,
    top_k: int = -1,
    enable_thinking: bool = False,
    seed: Optional[int] = None,
    timeout: Optional[float] = None,
    attempt_num: int = 10,
) -> str:
    """Call vLLM API (OpenAI-compatible endpoint) with retry logic.
    
    Note on /no_think:
    - We MANUALLY add "/no_think" to the prompt text when enable_thinking=False
    - This is in addition to setting chat_template_kwargs={"enable_thinking": False}
    - The chat_template on the server side may process this, but we cannot see
      the final processed prompt (it's handled server-side by vLLM)
    - We add it manually to ensure the model receives the /no_think instruction
    
    Args:
        prompt: The prompt text
        api_base: API base URL (e.g., "http://localhost:8000/v1")
        model_name: Model name
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        top_p: Top-p sampling parameter
        top_k: Top-k sampling parameter (-1 to disable)
        enable_thinking: Whether to enable thinking/reasoning mode
        seed: Random seed for reproducibility. Default is 42. If None, no seed is set.
        timeout: Request timeout in seconds. If None, uses default (600s for reasoning, 180s otherwise).
        attempt_num: Number of retry attempts
    
    Returns:
        Raw response text from the model
    """
    # MANUALLY add /no_think to prompt text when thinking is disabled
    # This is done in addition to chat_template_kwargs, as the chat_template
    # may not automatically add this text to the prompt
    original_prompt = prompt
    if not enable_thinking:
        # prompt = prompt.rstrip() + "\n/no_think"
        max_tokens = 3000
    else:
        max_tokens = 10000
        # Note: We cannot see what chat_template does with this on the server side,
        # but we add it explicitly to ensure the model sees the /no_think instruction
    

    # Construct API URL - expect full URL like "http://localhost:8000/v1/chat/completions"
    # or base URL like "http://localhost:8000/v1"
    if api_base.endswith('/chat/completions'):
        api_url = api_base
    elif api_base.endswith('/v1'):
        api_url = f"{api_base}/chat/completions"
    elif api_base.endswith('/v1/'):
        api_url = f"{api_base}chat/completions"
    else:
        api_url = f"{api_base}/v1/chat/completions"
    
    # Detect cloud API (DashScope)
    is_cloud_api = 'dashscope.aliyuncs.com' in api_base
    
    payload = {
        "model": model_name,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
    }
    
    # Add top_k if specified
    if top_k != -1:
        payload["top_k"] = top_k
    
    # Add seed if specified (for reproducibility)
    if seed is not None:
        payload["seed"] = seed
    
    # chat_template_kwargs is vLLM-specific (skip for cloud APIs)
    if not is_cloud_api:
        if not enable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
    
    # Set timeout based on reasoning mode: reasoning needs longer timeout
    # Reasoning models generate extensive step-by-step reasoning (2-7k tokens) before the answer
    if timeout is None:
        timeout = 600 if enable_thinking else 180  # 600s for reasoning, 180s for non-reasoning
    
    # Build headers
    headers = {"Content-Type": "application/json"}
    if is_cloud_api:
        api_key = os.getenv("DASHSCOPE_API_KEY", "")
        if not api_key:
            raise ValueError(
                "DASHSCOPE_API_KEY environment variable is required for cloud API. "
                "Set it with: export DASHSCOPE_API_KEY=sk-xxx"
            )
        headers["Authorization"] = f"Bearer {api_key}"
    
    attempt = 0
    # wait_sec is in seconds (0.1 = 100ms)
    wait_sec = 10  # seconds
    
    while attempt < attempt_num:
        try:
            response = requests.post(
                api_url,
                json=payload,
                headers=headers,
                timeout=timeout
            )
            response.raise_for_status()
            result = response.json()
            
            # Extract raw response - save complete content as-is
            # For think_enabled mode: content may contain reasoning in <think> tags or plain text
            # For no_think mode: content contains the answer text
            # We save the complete raw response without any special handling
            message = result.get('choices', [{}])[0].get('message', {})
            reasoning_content = message.get('reasoning_content') or ''  # Handle None case
            response_content = message.get('content') or ""
            
            # Check if response is empty and retry if so
            # Ensure both are strings (not None) before calling strip()
            if (not response_content and not reasoning_content) or (len(response_content.strip()) == 0 and len(reasoning_content.strip()) == 0):
                attempt += 1
                if attempt < attempt_num:
                    print(f"⚠️  Attempt {attempt}: Received empty response, retrying...")
                    time.sleep(wait_sec)
                    wait_sec *= 2
                    continue
                else:
                    print(f"⚠️  Attempt {attempt}: Received empty response after {attempt_num} attempts. Returning empty strings.")
                    return "", ""
            
            # Success: got non-empty response
            return reasoning_content, response_content
            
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


def assemble_documents_spread(entry: Dict, bucket_name: str, distance: int) -> Tuple[List[Dict], List[int]]:
    """
    Assemble documents for spread experiment.
    Gold docs placed in same bucket with specified distance.
    
    Args:
        entry: Bank entry with gold_docs and distractor_docs
        bucket_name: "beginning", "midsection", or "tail"
        distance: Distance between gold docs (1, 2, 3, etc.)
    
    Returns:
        (documents, gold_positions)
    """
    template = entry["context_template"]
    bucket_slots = BUCKET_CONFIG[bucket_name]["slots"]
    
    if distance > len(bucket_slots) - 1:
        raise ValueError(f"Distance {distance} too large for bucket {bucket_name} with {len(bucket_slots)} slots")
    
    # Place first gold at start of bucket, second at distance
    gold_positions = [bucket_slots[0], bucket_slots[distance]]
    
    # Assemble documents
    documents = [None] * template["num_slots"]
    
    # Insert golds
    gold_docs = [copy.deepcopy(doc) for doc in entry["gold_docs"]]
    for i, pos in enumerate(gold_positions):
        doc = gold_docs[i]
        doc["isgold"] = True
        doc["hasanswer"] = True
        doc["original_retrieval_index"] = pos
        slot_meta = next(s for s in template["slots"] if s["slot_idx"] == pos)
        doc["random_word_index"] = slot_meta["bucket"]
        documents[pos] = doc
    
    # Fill with distractors
    distractor_docs = [copy.deepcopy(doc) for doc in entry["distractor_docs"]]
    distractor_iter = iter(distractor_docs)
    for slot_idx in range(template["num_slots"]):
        if documents[slot_idx] is not None:
            continue
        try:
            doc = next(distractor_iter)
            doc["isgold"] = False
            doc["hasanswer"] = False
            doc["original_retrieval_index"] = slot_idx
            slot_meta = next(s for s in template["slots"] if s["slot_idx"] == slot_idx)
            doc["random_word_index"] = slot_meta["bucket"]
            documents[slot_idx] = doc
        except StopIteration:
            raise ValueError("Not enough distractor documents")
    
    return documents, gold_positions


def assemble_documents_cross(entry: Dict, bucket_pair: Tuple[str, str], local_index: int) -> Tuple[List[Dict], List[int]]:
    """
    Assemble documents for cross experiment.
    Gold docs placed across different buckets.
    
    Args:
        entry: Bank entry with gold_docs and distractor_docs
        bucket_pair: ("beginning", "midsection"), etc.
        local_index: Local position within each bucket (0, 1, 2, etc.)
    
    Returns:
        (documents, gold_positions)
    """
    template = entry["context_template"]
    bucket1_slots = BUCKET_CONFIG[bucket_pair[0]]["slots"]
    bucket2_slots = BUCKET_CONFIG[bucket_pair[1]]["slots"]
    
    if local_index >= len(bucket1_slots) or local_index >= len(bucket2_slots):
        raise ValueError(f"Local index {local_index} too large for bucket pair")
    
    # Place golds at same local position in each bucket
    gold_positions = [bucket1_slots[local_index], bucket2_slots[local_index]]
    
    # Assemble documents
    documents = [None] * template["num_slots"]
    
    # Insert golds
    gold_docs = [copy.deepcopy(doc) for doc in entry["gold_docs"]]
    for i, pos in enumerate(gold_positions):
        doc = gold_docs[i]
        doc["isgold"] = True
        doc["hasanswer"] = True
        doc["original_retrieval_index"] = pos
        slot_meta = next(s for s in template["slots"] if s["slot_idx"] == pos)
        doc["random_word_index"] = slot_meta["bucket"]
        documents[pos] = doc
    
    # Fill with distractors
    distractor_docs = [copy.deepcopy(doc) for doc in entry["distractor_docs"]]
    distractor_iter = iter(distractor_docs)
    for slot_idx in range(template["num_slots"]):
        if documents[slot_idx] is not None:
            continue
        try:
            doc = next(distractor_iter)
            doc["isgold"] = False
            doc["hasanswer"] = False
            doc["original_retrieval_index"] = slot_idx
            slot_meta = next(s for s in template["slots"] if s["slot_idx"] == slot_idx)
            doc["random_word_index"] = slot_meta["bucket"]
            documents[slot_idx] = doc
        except StopIteration:
            raise ValueError("Not enough distractor documents")
    
    return documents, gold_positions


def run_experiment(
    examples: List[Dict],
    config_name: str,
    assemble_func,
    assemble_args: Dict,
    args: argparse.Namespace,
    tokenizer: AutoTokenizer,
) -> List[Dict]:
    """Run a single experiment configuration."""
    print(f"\n{'='*80}")
    print(f"Running: {config_name}")
    print(f"{'='*80}")
    
    results = []
    
    for i, example in enumerate(examples[:args.num_examples], 1):
        print(f"\nExample {i}/{min(len(examples), args.num_examples)}")
        
        # Assemble documents
        documents, gold_positions = assemble_func(example, **assemble_args)
        gold_positions_1b = [p + 1 for p in gold_positions]
        gold_distance = gold_positions[1] - gold_positions[0] if len(gold_positions) >= 2 else 0
        
        # Build prompt
        question = example["question"]
        
        # Generate attention instruction based on mode
        attention_instruction = None
        attention_mode = getattr(args, "attention_mode", "na")
        
        if attention_mode != "na":
            # Determine target bucket based on mode and current config
            # assemble_args contains 'bucket_name' for spread, or 'bucket_pair' for cross
            gold_buckets = []
            if "bucket_name" in assemble_args:
                gold_buckets = [assemble_args["bucket_name"]]
            elif "bucket_pair" in assemble_args:
                gold_buckets = list(assemble_args["bucket_pair"])
            
            target_buckets = []
            if attention_mode == "matched":
                target_buckets = gold_buckets
            elif attention_mode == "unmatched":
                # Simple unmatched strategy: pick a bucket that is NOT significantly overlapping with gold buckets
                # For spread (1 bucket), pick one of the others
                all_buckets = ["beginning", "midsection", "tail"]
                candidates = [b for b in all_buckets if b not in gold_buckets]
                if candidates:
                    target_buckets = [candidates[0]] # Just pick the first available distractor bucket
            
            if target_buckets:
                # Format: "The answer is in the {bucket} part..."
                # Use colloquial names if needed, or mapped names. NeoQA uses "beginning", "midsection", "tail" directly.
                buckets_str = " and ".join(target_buckets)
                attention_instruction = (
                    f"The answer is in the {buckets_str} part of the documents. "
                    f"Use the information from the {buckets_str} part of the documents as the main reference."
                )
        
        prompt = build_musique_prompt(
            question, 
            documents, 
            prompt_id=args.prompt_id, 
            attention_instruction=attention_instruction,
            enable_thinking=args.enable_thinking
        )
        
        # Small delay to avoid overwhelming API server (especially if NeoQA experiments are running)
        if i > 1:
            time.sleep(0.5)  # 500ms delay between requests
        
        # Call API
        try:
            reasoning_content, response_content = call_vllm_api(
                prompt=prompt,
                api_base=args.api_base,
                model_name=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                top_p=args.top_p,
                top_k=args.top_k,
                enable_thinking=args.enable_thinking,
                seed=args.seed,
                timeout=args.timeout,
            )
            
            pred_dict = extract_answer_from_response(response_content)
            gold_answer = example["answers"][0]
            
            # Build result entry
            ctxs = []
            for j, doc in enumerate(documents):
                ctx = {
                    "title": doc.get("title", ""),
                    "text": doc.get("text", ""),
                    "id": doc.get("id", ""),
                    "score": doc.get("score", 1.0),
                    "hasanswer": doc.get("hasanswer", False),
                    "isgold": doc.get("isgold", False),
                    "original_retrieval_index": doc.get("original_retrieval_index", j),
                    "random_word_index": doc.get("random_word_index", "beginning"),
                }
                if "doc_metadata" in doc:
                    ctx["doc_metadata"] = doc["doc_metadata"]
                ctxs.append(ctx)
            
            result_entry = {
                "idx": i - 1,
                "question_id": example.get("question_id", example.get("id", "")),
                "question": question,
                "model": args.model,
                "model_temperature": args.temperature,
                "model_top_p": args.top_p,
                "model_top_k": args.top_k,
                "prompt_id": args.prompt_id,
                "enable_thinking": args.enable_thinking,
                "num_documents": len(documents),
                "num_gold_docs": len(example["gold_docs"]),
                "num_distractor_docs": len(example["distractor_docs"]),
                "gold_positions": gold_positions,
                "gold_positions_1b": gold_positions_1b,
                "gold_distance": gold_distance,
                "ctxs": ctxs,
                "reasoning_content": reasoning_content,
                "response_content": response_content,
                "gold_answer": gold_answer,
                "model_answer": pred_dict.get("answer_content", ""),
                "is_answerable_pred": pred_dict.get("is_answerable", True),
                "is_answerable_gt": True,
                "correct": compute_exact(gold_answer, pred_dict.get("answer_content", "")) if compute_exact else pred_dict.get("answer_content", "").strip().lower() == gold_answer.strip().lower(),
                "config": config_name,
                "prompt": prompt,
            }
            
            if "metadata" in example:
                result_entry["metadata"] = example["metadata"]
            
            results.append(result_entry)
            
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                "idx": i - 1,
                "question_id": example.get("question_id", ""),
                "error": str(e),
                "config": config_name,
            })
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Debug MuSiQue spread and cross experiments"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-8B",
        help="Model name"
    )
    parser.add_argument(
        "--api_base",
        type=str,
        default="http://localhost:8000/v1",
        help="vLLM API base URL"
    )
    parser.add_argument(
        "--bank_file",
        type=str,
        default="dataset/processed_musique_bank/musique_bank_18docs.jsonl",
        help="Path to MuSiQue bank file"
    )
    parser.add_argument(
        "--num_examples",
        type=int,
        default=10,
        help="Number of examples per configuration"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=3000,
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=1.0,
        help="Top-p sampling parameter"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=-1,
        help="Top-k sampling parameter"
    )
    parser.add_argument(
        "--prompt_id",
        type=int,
        default=0,
        help="Prompt template ID"
    )
    parser.add_argument(
        "--use_chat_template",
        action="store_true",
        help="Apply chat template before sending"
    )
    parser.add_argument(
        "--enable_thinking",
        action="store_true",
        help="Enable thinking mode"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Request timeout in seconds"
    )
    
    parser.add_argument(
        "--attention_mode",
        type=str,
        default="na",
        choices=["na", "matched", "unmatched"],
        help="Attention instruction mode: na, matched, unmatched"
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("MuSiQue Spread & Cross Experiments Debug")
    print("=" * 80)
    print(f"Model: {args.model}")
    print(f"Prompt ID: {args.prompt_id}")
    print(f"Attention Mode: {args.attention_mode}")
    print(f"API Base: {args.api_base}")
    print(f"Examples per config: {args.num_examples}")
    print("=" * 80)
    print("\nNOTE: This script uses the same API endpoint as NeoQA experiments.")
    print("      A 500ms delay is added between requests to avoid conflicts.")
    print("      If NeoQA experiments are running, they will share the API server.")
    print("=" * 80)
    
    # Load tokenizer
    print("\nLoading tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    
    # Load bank file
    print(f"\nLoading examples from {args.bank_file}...")
    bank_path = Path(args.bank_file).expanduser()
    if not bank_path.exists():
        raise FileNotFoundError(f"Bank file not found: {bank_path}")
    
    examples = []
    with open(bank_path, 'r') as f:
        for line in f:
            examples.append(json.loads(line))
    
    print(f"Loaded {len(examples)} examples")
    
    # Setup output directory
    # Use short model name (e.g. Qwen2.5-7B-Instruct) instead of full path with underscores
    if "/" in args.model:
        model_name_clean = args.model.split("/")[-1]
    else:
        model_name_clean = args.model
        
    # Nest under prompt_id to separate results for different prompts
    output_dir = PROJECT_ROOT / "results_debug" / "musique" / model_name_clean / f"prompt_{args.prompt_id}"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run spread experiments
    print(f"\n{'='*80}")
    print("SPREAD EXPERIMENTS")
    print(f"{'='*80}")
    
    spread_dir = output_dir / "spread"
    spread_dir.mkdir(exist_ok=True)
    
    for bucket_name in ["beginning", "midsection", "tail"]:
        bucket_dir = spread_dir / bucket_name
        bucket_dir.mkdir(exist_ok=True)
        
        for distance in [1, 2, 3]:
            config_name = f"gold_at_{BUCKET_CONFIG[bucket_name]['label']}_dist{distance}"
            print(f"\n{bucket_name} - distance {distance}")
            
            results = run_experiment(
                examples,
                config_name,
                assemble_documents_spread,
                {"bucket_name": bucket_name, "distance": distance},
                args,
                tokenizer,
            )
            
            # Save results
            suffix = args.attention_mode
            output_file = bucket_dir / f"{config_name}_{suffix}.jsonl"
            with open(output_file, 'w', encoding='utf-8') as f:
                for result in results:
                    f.write(json.dumps(result, ensure_ascii=False) + '\n')
            
            print(f"  Saved {len(results)} results to {output_file}")
    
    # Run cross experiments
    print(f"\n{'='*80}")
    print("CROSS EXPERIMENTS")
    print(f"{'='*80}")
    
    cross_dir = output_dir / "cross"
    cross_dir.mkdir(exist_ok=True)
    
    for bucket1, bucket2 in BUCKET_PAIRS:
        pair_name = f"{bucket1}_{bucket2}"
        pair_dir = cross_dir / pair_name
        pair_dir.mkdir(exist_ok=True)
        
        for local_idx in [0, 1, 2]:
            idx_dir = pair_dir / f"idx{local_idx}"
            idx_dir.mkdir(exist_ok=True)
            
            config_name = f"gold_pair_{BUCKET_CONFIG[bucket1]['label']}{BUCKET_CONFIG[bucket2]['label']}_idx{local_idx}"
            print(f"\n{pair_name} - local index {local_idx}")
            
            results = run_experiment(
                examples,
                config_name,
                assemble_documents_cross,
                {"bucket_pair": (bucket1, bucket2), "local_index": local_idx},
                args,
                tokenizer,
            )
            
            # Save results
            suffix = args.attention_mode
            output_file = idx_dir / f"{config_name}_{suffix}.jsonl"
            with open(output_file, 'w', encoding='utf-8') as f:
                for result in results:
                    f.write(json.dumps(result, ensure_ascii=False) + '\n')
            
            print(f"  Saved {len(results)} results to {output_file}")
    
    print(f"\n{'='*80}")
    print("All experiments complete!")
    print(f"Results saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()


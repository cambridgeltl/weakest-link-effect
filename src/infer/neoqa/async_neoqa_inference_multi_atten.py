#!/usr/bin/env python3
"""
NeoQA-style inference script for MULTI-ATTENTION experiments

This script supports testing whether attention instructions work when guiding
models to focus on MULTIPLE documents simultaneously (e.g., "document 1 and document 2").

Testing modes:
  1. 'na': No attention instruction (baseline)
  2. 'matched_att_inst': Matched attention instruction (attention matches gold positions)
  3. 'unmatched_att_inst': Unmatched attention instruction (attention doesn't match gold)

Usage:
    python async_neoqa_inference_multi_atten.py \
        --model Qwen/Qwen2.5-7B-Instruct \
        --mode na \
        --data_dir dataset/processed_neoqa_multiatten_6docs \
        --num_samples 10 \
        --debug
"""

import os
import time
import random
import wandb
import argparse
import re
import requests
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Union, Optional, Union

# input&output related packages
from tqdm import tqdm
from xopen import xopen
from copy import deepcopy

import sys

HERE = Path(__file__).resolve()
# src/infer/neoqa/this_file.py -> parents[1] is infer (wrong for utils/ paths).
# src/infer/this_file.py       -> parents[1] is src.
_infer_parent = HERE.parent
if _infer_parent.name == "neoqa":
    SRC_ROOT = _infer_parent.parent.parent  # src/
else:
    SRC_ROOT = _infer_parent.parent  # src/
PROJECT_ROOT = SRC_ROOT.parent

if str(SRC_ROOT) not in sys.path:
    sys.path.append(str(SRC_ROOT))

from utils.neoqa_prompting import Document, get_model_task_instruction, format_documents_neoqa, format_options_neoqa
from utils.neoqa_answer_extraction import extract_answer_index

from utils.prompting_new import Document as PromptingDocument
PROMPTS_ROOT = (SRC_ROOT / "infer" / "prompts" / "neoqa").resolve()

DEFAULT_MULTIATTEN_DATA_DIR = PROJECT_ROOT / "dataset" / "processed_neoqa_bank" / "neoqa_bank_18docs.jsonl"
RESULTS_MULTIATTEN_DIR = PROJECT_ROOT / "results"
RESULTS_DEBUG_DIR = PROJECT_ROOT / "results_debug"

# threading related packages
from concurrent.futures import ThreadPoolExecutor
import threading
import datetime

# Import for seed control
import numpy as np
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def seed_everything(seed: int = 42):
    """Set random seed for reproducibility across all libraries."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    print(f"🎲 Random seed set to {seed} for reproducibility")


class Timer(object):
    def __init__(self):
        self.__start = time.time()

    def start(self):
        self.__start = time.time()

    def get_time(self, restart=True, format=False):
        end = time.time()
        span = end - self.__start
        if restart:
            self.__start = end
        if format:
            return self.format(span)
        else:
            return span

    def format(self, seconds):
        return datetime.timedelta(seconds=int(seconds))


class ThreadSafeWriter:
    def __init__(self, file_path, mode='a'):
        self.file_path = file_path
        self.mode = mode
        self.lock = threading.Lock()
        self.outbuf = open(file_path, mode)

    def write(self, data):
        self.lock.acquire()
        self.outbuf.write(data)
        self.outbuf.flush()
        self.lock.release()

    def close(self):
        self.outbuf.close()


class NeoQAInferenceManager:
    def __init__(self, api_params, response_extractor):
        self.api_params = api_params
        self.response_extractor = response_extractor
        self.lock = threading.Lock()

    def local_llm_api_call(self, prompt):
        id, prompt = prompt
        
        # Prepare the request payload
        # Note: Some models (e.g., Gemma-2) don't support system role in chat template
        model_name = self.api_params['model_name']
        system_prompt = self.api_params.get('system_prompt', '')

        # For reasoning models, we add a special instruction to disable thinking
        # prompt = prompt.rstrip() + "\n/no_think"
        
        # Build messages based on whether system role is supported
        if 'gemma' in model_name.lower():
            # Gemma models don't support system role, use user role only
            messages = [{"role": "user", "content": prompt}]
        else:
            # Other models support system role
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
        
        # Get enable_thinking from api_params, default to False for backward compatibility
        enable_thinking = self.api_params.get('enable_thinking', False)

        if enable_thinking:
            max_tokens = 10000
        else:
            max_tokens = 3000
        
        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": self.api_params.get('temperature', 0.0),
            "max_tokens": max_tokens,
            "top_p": self.api_params.get('top_p', 1.0),
            "top_k": self.api_params.get('top_k', -1),
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": enable_thinking}
        }
        
        # For DeepSeek-R1 models, reasoning cannot be disabled via API parameters
        # The model always generates reasoning before the answer
        # We just ensure we have enough max_tokens to accommodate the reasoning + answer
        # Note: skip_reasoning flag is kept for documentation but doesn't actually disable reasoning
        
        if 'seed' in self.api_params and self.api_params['seed'] is not None:
            payload['seed'] = self.api_params['seed']
        
        # Increase timeout because long responses frequently exceed 60 seconds
        timeout = 600
        
        attempt = 0
        wait_sec = 0.1
        
        while attempt < self.api_params.get('attempt_num', 10):
            try:
                response = requests.post(
                    self.api_params['api_url'],
                    json=payload,
                    headers={"Content-Type": "application/json"},
                    timeout=timeout
                )
                response.raise_for_status()
                
                result_data = response.json()
                message = result_data['choices'][0]['message']
                
                # For DeepSeek-R1 and other reasoning models, check both content and reasoning_content
                # Note: vLLM may not populate reasoning_content separately - all reasoning is in content
                content = message.get('content') or ''
                reasoning_content = message.get('reasoning_content') or ''
                
                # # If reasoning_content exists, it might have the answer, but typically content has everything
                # if reasoning_content and len(reasoning_content) > 0:
                #     # If reasoning_content exists, check if answer is there
                #     import re
                #     if not re.search(r'Answer:\s*\[?(\d+)\]?', content, re.IGNORECASE):
                #         # Answer might be in reasoning_content
                #         raw_answer = reasoning_content
                
                result = self.response_extractor(id, content, reasoning_content, prompt)
                return result
                
            except requests.exceptions.HTTPError as e:
                attempt += 1
                error_detail = ""
                try:
                    if hasattr(e.response, 'text'):
                        error_detail = e.response.text[:200]
                except:
                    pass
                
                if attempt == 1:
                    print(f"Attempt {attempt} failed with HTTP {e.response.status_code}: {error_detail}")
                    if "length" in error_detail.lower() or "token" in error_detail.lower():
                        print(f"  ⚠️  Prompt may be too long. Prompt length: {len(prompt)} chars")
                elif attempt >= self.api_params.get('attempt_num', 10):
                    print(f"Attempt {attempt} failed - giving up after {attempt} attempts")
                else:
                    print(f"Attempt {attempt} failed with error: {e}")
                
                time.sleep(wait_sec)
                wait_sec *= 2
                
                if attempt >= self.api_params.get('attempt_num', 10):
                    print(f"❌ Failed after {attempt} attempts")
                    return {
                        **id,
                        "model_answer": "",
                        "model": self.api_params['model_name'],
                        "model_temperature": self.api_params.get('temperature', 0.0),
                        "model_top_p": self.api_params.get('top_p', 1.0),
                    }
            except Exception as e:
                attempt += 1
                if attempt == 1:
                    print(f"Attempt {attempt} failed with error: {type(e).__name__}: {e}")
                elif attempt >= self.api_params.get('attempt_num', 10):
                    print(f"Attempt {attempt} failed - giving up")
                else:
                    print(f"Attempt {attempt} failed")
                
                time.sleep(wait_sec)
                wait_sec *= 2
                
                if attempt >= self.api_params.get('attempt_num', 10):
                    print(f"❌ Failed after {attempt} attempts")
                    return {
                        **id,
                        "model_answer": "",
                        "model": self.api_params['model_name'],
                        "model_temperature": self.api_params.get('temperature', 0.0),
                        "model_top_p": self.api_params.get('top_p', 1.0),
                    }

    def run(self, prompts):
        with ThreadPoolExecutor(max_workers=self.api_params.get('num_threads', 5)) as executor:
            results = list(tqdm(executor.map(self.local_llm_api_call, prompts), total=len(prompts)))
        
        return results


def get_inputs(gold_at, data_dir):
    """Load the preprocessed data"""
    data_dir = Path(data_dir).expanduser()
    input_path = data_dir / f"gold_at_{gold_at}.jsonl"
    
    inputs = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            inputs.append(json.loads(line))
    
    return inputs


def get_existing_indices(output_file):
    """Load existing results and return set of already-processed indices"""
    output_path = Path(output_file).expanduser()
    if not output_path.exists():
        return set()
    
    existing_indices = set()
    try:
        with output_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    result = json.loads(line)
                    if 'idx' in result:
                        existing_indices.add(result['idx'])
                except json.JSONDecodeError:
                    continue
    except FileNotFoundError:
        return set()
    
    return existing_indices


def filter_unprocessed(inputs, existing_indices, num_samples=None):
    """Filter out already processed samples"""
    unprocessed = []
    for i, inp in enumerate(inputs):
        if i not in existing_indices:
            unprocessed.append((i, inp))
            if num_samples and len(unprocessed) >= num_samples:
                break
    return unprocessed


def extract_answer_from_response(response_text, options):
    """Extract answer using NeoQA-style extraction"""
    return extract_answer_index(response_text, options)


def get_neoqa_prompt_with_multi_attention(
    question: str,
    documents: List[Document],
    options: List[str],
    attention_to: List[str],  # List of document indices like ["1", "2"]
    task_instruction: str = "last-line-instructions-1",
    date: str = "",
    model_name: str = None,  # Optional model name for model-specific adjustments
    skip_reasoning: bool = False,  # DEPRECATED: Reasoning cannot be disabled for DeepSeek-R1
) -> str:
    """
    Generate NeoQA-style prompt with MULTI-document attention instruction.
    
    Args:
        question: The question text
        documents: List of Document objects
        options: List of answer options
        attention_to: List of document indices to attend to (e.g., ["1", "2"])
        task_instruction: Type of prompt ("last-line-instructions-1", "last-line-instructions-2", "last-line-instructions-5") - ignored if custom_template provided
        model_name: Optional model name for model-specific adjustments
        skip_reasoning: DEPRECATED - Reasoning cannot be disabled for DeepSeek-R1
        
    Returns:
        Formatted prompt string
    """
    if not question:
        raise ValueError(f"Provided `question` must be truthy, got: {question}")
    if not documents:
        raise ValueError(f"Provided `documents` must be truthy, got: {documents}")
    if not options:
        raise ValueError(f"Provided `options` must be truthy, got: {options}")

    # Load prompt template
    prompt_template_path = PROMPTS_ROOT / f"{task_instruction}.txt"
    with open(prompt_template_path) as f:
        prompt_template = f.read().rstrip("\n")
    
    # Format documents using NeoQA standard format
    formatted_articles = format_documents_neoqa(documents)
    
    # Format options using NeoQA standard format
    formatted_options = format_options_neoqa(options)
    
    # Generate multi-document attention instruction
    attention_instruction = None
    if attention_to and attention_to != ["na"]:
        if len(attention_to) == 1:
            # Single document (should not happen in multi-atten, but handle gracefully)
            doc_list = f"Document {attention_to[0]}"
        else:
            # Multiple documents
            doc_list = " and ".join([f"Document {d}" for d in attention_to])
        
        attention_instruction = (
            f"The answer is in {doc_list}. "
            f"Use the information from {doc_list} as the main reference."
        )
        
        # Insert attention instruction before "News Articles:" if present
        if "News Articles:" in prompt_template:
            prompt_template = prompt_template.replace(
                "News Articles:",
                f"{attention_instruction}\n\nNews Articles:"
            )
        elif attention_instruction:
            # If "News Articles:" not found, prepend attention instruction
            prompt_template = attention_instruction + "\n\n" + prompt_template
    
    # Fill in the template - handle both {{PLACEHOLDER}} and {placeholder} formats
    # Custom template uses {{PLACEHOLDER}} format
    prompt = prompt_template.replace("{{NEWS_ARTICLES}}", formatted_articles)
    prompt = prompt.replace("{{QUESTION}}", question)
    prompt = prompt.replace("{{ANSWERS}}", formatted_options)
    
    # Check if template has date placeholder and use provided date
    has_date_placeholder = "{{DATE}}" in prompt_template or "{date}" in prompt_template
    if has_date_placeholder:
        date_str = date if date else ""
        prompt = prompt.replace("{{DATE}}", date_str)
        prompt = prompt.replace("{date}", date_str)
    else:
        # Remove date placeholders if they exist but template doesn't use them
        prompt = prompt.replace("{{DATE}}", "")
        prompt = prompt.replace("{date}", "")

    
    # NOTE: DeepSeek-R1 always generates reasoning - it cannot be disabled
    # The model generates extensive step-by-step reasoning (typically 2-7k tokens) before the final answer
    # The reasoning appears in the content field, wrapped in <think></think> tags
    # We don't add skip tags since they don't work - reasoning is automatic for this model
    
    return prompt


def response_extractor(id, content, reasoning_content, prompt):
    """Extract structured response from raw model output"""
    options = id.get('options', [])
    
    # Extract answer using NeoQA method
    predicted_idx = extract_answer_from_response(content, options)
    
    # if predicted_idx is None, try to extract from reasoning_content
    if predicted_idx is None:
        predicted_idx = extract_answer_from_response(reasoning_content, options)
    
    # Check correctness
    gold_idx = id.get('gold_answer_idx')
    is_correct = (predicted_idx == gold_idx) if predicted_idx is not None and gold_idx is not None else False
    
    return {
        **id,
        "reasoning_content": reasoning_content,
        "model_response": content,
        "extracted_answer": str(predicted_idx + 1) if predicted_idx is not None else "",
        "predicted_answer_idx": predicted_idx,
        "model": id.get('model', 'unknown'),
        "model_temperature": id.get('model_temperature', 0.0),
        "model_top_p": id.get('model_top_p', 1.0),
        "prompt": prompt,
        "response_length": len(content),
        "reasoning_length": len(reasoning_content),
        "total_length": len(content) + len(reasoning_content),
        "parse_success": predicted_idx is not None,
        "correct": is_correct,
    }


def run_experiment(
    model_name,
    api_url,
    mode,
    max_tokens=None,
    temperature=None,
    num_samples=None,
    debug=True,
    force_rewrite=False,
    data_dir: Union[os.PathLike, str] = DEFAULT_MULTIATTEN_DATA_DIR,
    output_root: Union[os.PathLike, str] = RESULTS_MULTIATTEN_DIR,
    debug_output_root: Union[os.PathLike, str] = RESULTS_DEBUG_DIR,
    num_threads=5,
    seed=42,
):
    """Run the multi-attention experiment for the specified mode"""
    
    # Set random seed for reproducibility
    seed_everything(seed)

    data_dir = Path(data_dir).expanduser()
    output_root = Path(output_root).expanduser()
    debug_output_root = Path(debug_output_root).expanduser()
    
    # Validate mode
    valid_modes = ['na', 'matched_att_inst', 'unmatched_att_inst']
    if mode not in valid_modes:
        raise ValueError(f"Invalid mode: {mode}. Must be one of {valid_modes}")
    
    # Get model-specific prompt type
    print("which model: ", model_name)
    task_instruction = get_model_task_instruction(model_name)
    print(f"task_instruction: {task_instruction}")
        
    # Setup wandb
    wandb.init(
        project="neoqa_multiatten",
        name=f"{model_name}_{mode}_multiatten",
        config={
            "model": model_name,
            "mode": mode,
            "attention_level": "multi_atten",
            "task_instruction": task_instruction,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "num_samples": num_samples,
            "seed": seed,
            "num_threads": num_threads
        }
    )
    
    model_name_clean = model_name.replace('/', '_').replace('.', '_')
    
    # Detect number of documents from data
    sample_inputs = get_inputs(0, data_dir)
    if sample_inputs:
        num_docs = len(sample_inputs[0].get('ctxs', []))
        doc_count_prefix = f"{num_docs}docs"
        print(f"Detected {num_docs} documents per example")
    else:
        raise ValueError(f"No data found in {data_dir}")
    
    # Define what to process based on mode and doc count
    gold_positions = [0, 1, 2]
    
    # Define attention document pairs based on document count
    if num_docs == 6:
        # 6-docs: gold at positions (0,1), (2,3), (4,5)
        # Attention pairs: ["1","2"], ["3","4"], ["5","6"] (1-indexed)
        attention_pairs_map = {
            0: ["1", "2"],  # beginning group
            1: ["3", "4"],  # midsection group
            2: ["5", "6"]   # tail group
        }
    elif num_docs == 18:
        # 18-docs: gold at positions (2,3), (8,9), (14,15)
        # Attention pairs: ["3","4"], ["9","10"], ["15","16"] (1-indexed)
        attention_pairs_map = {
            0: ["3", "4"],   # beginning group
            1: ["9", "10"],  # midsection group
            2: ["15", "16"]  # tail group
        }
    else:
        raise ValueError(f"Unsupported document count: {num_docs}. Must be 6 or 18.")
    
    if mode == 'na':
        # Process all gold positions with no attention
        attention_conditions = [["na"]]
    elif mode == 'matched_att_inst':
        # Process diagonal: gold_at matches attention instruction
        attention_conditions = [attention_pairs_map[0], attention_pairs_map[1], attention_pairs_map[2]]
    elif mode == 'unmatched_att_inst':
        # Process off-diagonal: all combinations except matched ones
        attention_conditions = [attention_pairs_map[0], attention_pairs_map[1], attention_pairs_map[2]]
    
    # Process each combination
    for gold_at in gold_positions:
        print(f"\nProcessing gold_at={gold_at}")
        inputs = get_inputs(gold_at, data_dir)
        
        for attention_to in attention_conditions:
            # Skip matched combinations for unmatched mode
            if mode == 'unmatched_att_inst':
                if attention_to == attention_pairs_map[gold_at]:
                    continue
            
            # Skip unmatched combinations for matched mode
            if mode == 'matched_att_inst':
                if attention_to != attention_pairs_map[gold_at]:
                    continue
            
            if attention_to == ["na"]:
                attention_label = "na"
            else:
                # Create label like "12" for documents 1,2
                attention_label = "".join(attention_to)
            
            print(f"  Processing attention: {attention_label} (multi-attention)")
            
            # Prepare output directory and file
            # Use results_debug for small sample runs, results_multiatten for full runs
            if num_samples and num_samples < 100:
                base_results_path = debug_output_root
                print(f"    [DEBUG MODE] Saving to {base_results_path} (num_samples={num_samples})")
            else:
                base_results_path = output_root

            output_dir = base_results_path / model_name_clean / doc_count_prefix
            output_dir.mkdir(parents=True, exist_ok=True)
            output_file = output_dir / f"gold_at_{gold_at}_{attention_label}.jsonl"
            
            # Determine file mode and existing indices
            if force_rewrite:
                existing_indices = set()
                file_mode = 'w'
                print(f"    Force rewrite enabled - will overwrite existing file")
            else:
                existing_indices = get_existing_indices(output_file)
                file_mode = 'a'
                print(f"    Found {len(existing_indices)} existing results")
            
            # Filter unprocessed samples
            unprocessed = filter_unprocessed(inputs, existing_indices, num_samples)
            print(f"    Processing {len(unprocessed)} new samples")
            
            if not unprocessed:
                print(f"    No new samples to process")
                continue
            
            # fix api_url to end with /v1/chat/completions
            if api_url.endswith('/chat/completions'):
                api_url = api_url
            elif api_url.endswith('/v1'):
                api_url = f"{api_url}/chat/completions"
            elif api_url.endswith('/v1/'):
                api_url = f"{api_url}chat/completions"
            else:
                api_url = f"{api_url}/v1/chat/completions"
            
            # Setup API parameters
            api_params = {
                'model_name': model_name,
                'api_url': api_url,
                'temperature': temperature if temperature is not None else 0.0,
                'max_tokens': max_tokens if max_tokens is not None else 3000,
                'top_p': 1.0,
                'attempt_num': 10,
                'num_threads': num_threads,
                'seed': seed
            }
            
            # Create manager
            manager = NeoQAInferenceManager(api_params, response_extractor)
            
            # Prepare prompts
            prompts = []
            for idx, inp in unprocessed:
                question = inp['question']
                options = inp['options']
                gold_answer_idx = inp['gold_answer_idx']
                ctxs = inp['ctxs']
                
                # Convert ctxs to Document objects
                documents = []
                for i, ctx in enumerate(ctxs):
                    doc = Document(
                        title=ctx.get('title', ''),
                        text=ctx.get('text', ''),
                        id=ctx.get('id', ''),
                        score=ctx.get('score', 1.0),
                        hasanswer=ctx.get('hasanswer', False),
                        isgold=ctx.get('isgold', False),
                        original_retrieval_index=ctx.get('original_retrieval_index', i),
                        random_word_index=ctx.get('random_word_index', 'beginning')
                    )
                    documents.append(doc)
                
                # Generate multi-attention prompt
                # NOTE: skip_reasoning is kept for compatibility but doesn't disable reasoning for DeepSeek-R1
                prompt_text = get_neoqa_prompt_with_multi_attention(
                    question=question,
                    documents=documents,
                    options=options,
                    attention_to=attention_to,
                    task_instruction=task_instruction,
                    model_name=api_params.get('model_name'),
                    skip_reasoning=False,  # Reasoning cannot be disabled for DeepSeek-R1
                )
                
                prompt_data = {
                    'idx': idx,
                    'question': question,
                    'options': options,
                    'gold_answer_idx': gold_answer_idx,
                    'model': model_name,
                    'model_temperature': api_params['temperature'],
                    'model_top_p': api_params['top_p'],
                    'mode': mode,
                    'gold_position': gold_at,
                    'attention_to': attention_label,
                    'attention_level': 'multi_atten'
                }
                
                prompts.append((prompt_data, prompt_text))
            
            # Debug: Show sample prompt
            if debug and len(prompts) > 0:
                print(f"\n{'='*60}")
                print(f"SAMPLE PROMPT (first example):")
                print(f"{'='*60}")
                # print(prompts[0][1][:1000] + "..." if len(prompts[0][1]) > 1000 else prompts[0][1])
                print(prompts[0][1])
                print(f"{'='*60}\n")
            
            # Run inference
            print(f"    Running inference...")
            results = manager.run(prompts)
            
            # Debug: Show first response
            if debug and len(results) > 0:
                print(f"\n{'='*60}")
                print(f"SAMPLE RESPONSE (first example):")
                print(f"{'='*60}")
                first_result = results[0]
                model_answer = first_result.get('model_answer', '')
                print(f"Model answer: {model_answer[:500] if model_answer else 'N/A'}...")
                print(f"Extracted answer: {first_result.get('extracted_answer', 'N/A')}")
                print(f"Predicted idx: {first_result.get('predicted_answer_idx', 'N/A')}")
                print(f"Gold idx: {first_result.get('gold_answer_idx', 'N/A')}")
                pred_idx = first_result.get('predicted_answer_idx')
                gold_idx = first_result.get('gold_answer_idx')
                if pred_idx is not None and gold_idx is not None:
                    print(f"Correct: {pred_idx == gold_idx}")
                else:
                    print(f"Correct: N/A (missing indices)")
                print(f"{'='*60}\n")
            
            # Write results to file
            with output_file.open(file_mode, encoding="utf-8") as f:
                for result in results:
                    f.write(json.dumps(result, ensure_ascii=False) + '\n')
            
            print(f"    Results saved to: {output_file}")
            print(f"    Processed {len(results)} samples")
            
            # Log to wandb
            if results:
                correct = sum(1 for r in results if r.get('predicted_answer_idx') == r.get('gold_answer_idx') and r.get('predicted_answer_idx') is not None)
                accuracy = correct / len(results)
                wandb.log({
                    f"accuracy_gold_{gold_at}_{attention_label}": accuracy,
                    f"samples_gold_{gold_at}_{attention_label}": len(results)
                })
    
    wandb.finish()
    print(f"\n✅ Multi-attention experiment completed for {model_name} in mode {mode}!")
    target_root = debug_output_root if num_samples and num_samples < 100 else output_root
    print(f"Results saved in: {target_root / model_name_clean / doc_count_prefix}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NeoQA-style inference with multi-attention")
    parser.add_argument("--model", type=str, required=True, help="Model name (e.g., Qwen/Qwen2.5-7B-Instruct)")
    parser.add_argument("--api_url", type=str, default="http://localhost:8000/v1/chat/completions", 
                       help="Local LLM API URL")
    parser.add_argument("--mode", type=str, required=True, choices=['na', 'matched_att_inst', 'unmatched_att_inst'], 
                       help="Testing mode: na (baseline), matched_att_inst (diagonal), unmatched_att_inst (off-diagonal)")
    parser.add_argument("--max_tokens", type=int, default=None, help="Override max tokens (default: 3000)")
    parser.add_argument("--temperature", type=float, default=None, help="Override temperature (default: 0.0)")
    parser.add_argument("--num_samples", type=int, default=None, help="Number of samples to process (default: all)")
    parser.add_argument("--debug", action="store_true", default=False, help="Enable debug output")
    parser.add_argument("--no-debug", dest="debug", action="store_false", help="Disable debug output")
    parser.add_argument("--force-rewrite", action="store_true", default=False, help="Force rewrite existing results")
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(DEFAULT_MULTIATTEN_DATA_DIR),
        help="Path to processed data directory",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=str(RESULTS_MULTIATTEN_DIR),
        help="Directory root for full-run outputs (default: results_multiatten)",
    )
    parser.add_argument(
        "--debug-output-root",
        type=str,
        default=str(RESULTS_DEBUG_DIR),
        help="Directory root for debug runs when num_samples < 100 (default: results_debug)",
    )
    parser.add_argument("--num_threads", type=int, default=5,
                       help="Number of concurrent API threads (default: 5)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for reproducibility (default: 42)")
    
    args = parser.parse_args()
    
    run_experiment(
        model_name=args.model,
        api_url=args.api_url,
        mode=args.mode,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        num_samples=args.num_samples,
        debug=args.debug,
        force_rewrite=args.force_rewrite,
        data_dir=args.data_dir,
        output_root=args.output_root,
        debug_output_root=args.debug_output_root,
        num_threads=args.num_threads,
        seed=args.seed
    )


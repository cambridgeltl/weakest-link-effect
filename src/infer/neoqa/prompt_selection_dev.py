#!/usr/bin/env python3
"""
Prompt Selection Script Using Baseline Structure

This script performs prompt selection on the dev set using:
- Baseline's NeoQALoader data format (BENCHMARK_WITHOUT_NOISE variant)
- Baseline's evaluation framework
- Custom template directory (src/infer/prompts/neoqa/)
- API-based model calls (vLLM) instead of direct model loading
- Outputs to results_debug/prompt_selection_optimal_dev/{model_short_name}/{prompt_variant}.jsonl

Model naming:
- Accepts short model name (e.g., "Qwen3-8B", "Phi-3-mini") as input
- Converts to full HuggingFace name for API calls
- Uses short name for result directory naming
- Directory name: {short_name} (default) or {short_name}-Think (for Qwen3 series with thinking enabled)
"""

import os
import sys
import json
import argparse
import time
import requests
from pathlib import Path
from typing import List, Dict, Any, Optional, Set
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

from tqdm import tqdm
from datasets import load_from_disk, Dataset

# Add baseline NeoQA to path
HERE = Path(__file__).resolve()
SRC_ROOT = HERE.parents[2]
PROJECT_ROOT = SRC_ROOT.parent

# Resolve NeoQA baseline path (needed for experiments.* imports)
_baseline_candidates = [
    PROJECT_ROOT / "baseline" / "NeoQA",
]
BASELINE_ROOT = next((path for path in _baseline_candidates if path.exists()), None)
if BASELINE_ROOT is None:
    candidate_str = ", ".join(str(p) for p in _baseline_candidates)
    raise ModuleNotFoundError(
        f"NeoQA baseline package not found. Checked: {candidate_str}. "
        "Please ensure the baseline repo is available."
    )

if str(BASELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(BASELINE_ROOT))

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

# Import baseline modules
from experiments.parsing.last_line_output_parser import LastLineOutputParser
from experiments.evaluate.evaluate import evaluate_file, adt_score, evaluate_predictions
from experiments.util.file_util import read_jsonl, store_json, append_jsonl, read_text_file
from experiments.util.misc import seeded_shuffle
from experiments.util.entity_util import remove_ids_from


class SilentLastLineOutputParser(LastLineOutputParser):
    """Wrapper to suppress print statements when parsing fails"""
    def select_answer(self, response: str, answer_choices: List[str]) -> Dict:
        parsed: int = -1

        if parsed < 0:
            parsed = self.extract_single_digit_number(response)

        if parsed < 0:
            parsed = self.select_multi_line(response)

        if parsed < 0:
            parsed = self.select_by_option_text(response, answer_choices)

        # Don't print answer_choices when parsing fails (silent mode)
        # Original code: if parsed == -1: print(answer_choices)

        return {
            'parsed': parsed >= 0,
            'answered': parsed
        }

# Import user modules
from utils.model_name_mapping import get_full_name, get_short_name

# Constants
PROMPTS_ROOT = (SRC_ROOT / "infer" / "prompts" / "neoqa").resolve()
DEFAULT_DATASET_PATH = PROJECT_ROOT / "archive" / "deprecated_processed_data" / "neoqa_optimal-evidence"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results_debug" / "prompt_selection_optimal_dev"


def load_prompt_template(template_name: str) -> str:
    """Load prompt template from file"""
    if not template_name.endswith('.txt'):
        template_name += '.txt'
    template_path = PROMPTS_ROOT / template_name
    if not template_path.exists():
        raise FileNotFoundError(f"Template not found: {template_path}")
    return read_text_file(str(template_path))


def stringify_news_article(article: Dict, include_dates: bool = True) -> str:
    """Format news article in NeoQA style"""
    headline = article.get('headline', '')
    date = article.get('date', '')
    passages = article.get('passages', [])
    
    # Remove entity IDs if needed
    if isinstance(passages, list):
        passages = [remove_ids_from(p) if isinstance(p, str) else p for p in passages]
    text = ' '.join(passages) if isinstance(passages, list) else str(passages)
    
    if include_dates and date:
        return f'<article>\n<title>{headline}</title>\n<date>{date}</date>\n<text>{text}</text>\n</article>'
    else:
        return f'<article>\n<title>{headline}</title>\n<text>{text}</text>\n</article>'


def format_documents_for_prompt(news_articles: List[Dict], include_dates: bool = False) -> str:
    """Format news articles for prompt"""
    formatted_articles = []
    for article in news_articles:
        formatted_articles.append(stringify_news_article(article, include_dates=include_dates))
    return '\n\n'.join(formatted_articles)


def format_options_for_prompt(options: List[str]) -> str:
    """Format answer options in NeoQA style"""
    return '\n'.join([f'[{i+1}] {option}' for i, option in enumerate(options)])


def create_prompt(instance: Dict, template_text: str) -> str:
    """
    Create prompt from instance and template.
    
    Handles both {{PLACEHOLDER}} and {placeholder} formats.
    """
    # Check if template has date placeholder
    has_date_placeholder = "{date}" in template_text or "{{DATE}}" in template_text
    
    # Determine if we should include dates
    include_dates = has_date_placeholder and (instance.get('date') is not None and instance.get('date') != "")
    
    # Format components
    formatted_articles = format_documents_for_prompt(instance['news_articles'], include_dates=include_dates)
    formatted_options = format_options_for_prompt(instance['options'])
    question = instance['question']
    date_str = instance.get('date', '') if include_dates else ''
    
    # Fill in template - handle both {{PLACEHOLDER}} and {placeholder} formats
    if "{{" in template_text:
        # Template uses {{PLACEHOLDER}} format (original NeoQA style)
        prompt = template_text.replace("{{NEWS_ARTICLES}}", formatted_articles)
        prompt = prompt.replace("{{QUESTION}}", question)
        prompt = prompt.replace("{{ANSWERS}}", formatted_options)
        if has_date_placeholder:
            prompt = prompt.replace("{{DATE}}", date_str)
        
        # Also handle lowercase format for compatibility
        prompt = prompt.replace("{news_articles}", formatted_articles)
        prompt = prompt.replace("{question}", question)
        prompt = prompt.replace("{answer_options}", formatted_options)
        if has_date_placeholder:
            prompt = prompt.replace("{date}", date_str)
    else:
        # Template uses {placeholder} format
        if has_date_placeholder:
            prompt = template_text.format(
                news_articles=formatted_articles,
                question=question,
                answer_options=formatted_options,
                date=date_str
            )
        else:
            prompt = template_text.format(
                news_articles=formatted_articles,
                question=question,
                answer_options=formatted_options
            )
    
    return prompt


def call_local_llm_api(prompt: str, api_url: str, model_name: str,
                       max_tokens: int = 3000, temperature: float = 0.0,
                       top_p: float = 1.0, top_k: int = -1,
                       repetition_penalty: float = 1.0,
                       enable_thinking: bool = False,
                       attempt_num: int = 10) -> str:
    """Call local LLM API (vLLM OpenAI-compatible endpoint) with retry logic"""
    
    # MANUALLY add /no_think to prompt text when thinking is disabled
    # only for Qwen3-8B
    # if not enable_thinking:
    #     prompt = prompt.rstrip() + "\n/no_think"
    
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
    if not enable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    
    # Set timeout based on reasoning mode
    timeout = 600 if enable_thinking else 180
    attempt = 0
    wait_sec = 10
    
    while attempt < attempt_num:
        try:
            response = requests.post(api_url, json=payload, timeout=timeout)
            response.raise_for_status()
            result = response.json()
            
            message = result.get('choices', [{}])[0].get('message', {})

            reasoning_content = message.get('reasoning_content') or ''  # Handle None case
            response_content = message.get('content') or ''  # Handle None case
            
            # Ensure they are strings, not None
            reasoning_content = reasoning_content or ""
            response_content = response_content or ""
            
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
            elif attempt >= attempt_num:
                print(f"❌ Failed after {attempt} attempts - giving up")
            
            time.sleep(wait_sec)
            wait_sec *= 2
            
            if attempt >= attempt_num:
                print(f"❌ API call failed after {attempt} attempts. Returning empty string.")
                return "", ""
                
        except Exception as e:
            attempt += 1
            if attempt == 1:
                print(f"⚠️  Attempt {attempt} failed with error: {type(e).__name__}: {e}")
            elif attempt >= attempt_num:
                print(f"❌ Failed after {attempt} attempts - giving up")
            
            time.sleep(wait_sec)
            wait_sec *= 2
            
            if attempt >= attempt_num:
                print(f"❌ API call failed after {attempt} attempts. Returning empty string.")
                return "", ""
    
    return "", ""


def evaluate_predictions_safe(predictions: List[Dict], add_answerable_scores: bool = False) -> Dict:
    """
    Safe wrapper for evaluate_predictions that handles empty prediction lists and NaN values.
    """
    if not predictions or len(predictions) == 0:
        return {
            'total': 0,
            'parsed': 0.0,
            'accuracy': 0.0,
            **({'answerability_scores': {
                'answerable': 0.0,
                'unanswerable': 0.0,
                'overall': 0.0
            }} if add_answerable_scores else {})
        }
    
    result = evaluate_predictions(predictions, add_answerable_scores)
    
    # Fix NaN values in answerability_scores (np.mean of empty list returns NaN)
    if add_answerable_scores and 'answerability_scores' in result:
        scores = result['answerability_scores']
        import math
        if 'answerable' in scores:
            val = scores['answerable']
            if val != val or math.isnan(val):  # NaN check
                scores['answerable'] = 0.0
        if 'unanswerable' in scores:
            val = scores['unanswerable']
            if val != val or math.isnan(val):  # NaN check
                scores['unanswerable'] = 0.0
        if 'overall' in scores:
            val = scores['overall']
            if val != val or math.isnan(val):  # NaN check
                scores['overall'] = 0.0
    
    return result


def evaluate_file_safe(src: str) -> Dict:
    """
    Safe wrapper for evaluate_file that handles cases where there are no unanswerable instances.
    
    When filtering to only sufficient evidence instances, there won't be any unanswerable cases,
    which causes adt_score to fail. This function handles that gracefully.
    """
    predictions = read_jsonl(src)
    
    # Check if we have both answerable and unanswerable instances
    has_answerable = any(p['answerable'] == 'answerable-sufficient' for p in predictions)
    has_unanswerable = any(p['answerable'] != 'answerable-sufficient' for p in predictions)
    
    # Calculate adt_score safely
    try:
        if has_answerable and has_unanswerable:
            adt_result = adt_score(predictions)
        else:
            # Only one type of instances - calculate accuracy only
            if has_answerable:
                correct = sum(1 for p in predictions if p['predicted_answer'] == p['gold_answer_idx'])
                acc = correct / len(predictions) if predictions else 0.0
                adt_result = {
                    'adt': acc,  # Use accuracy as adt when only answerable
                    'acc_answerable': acc,
                    'acc_unanswerable': 0.0,
                    'note': 'Only answerable instances present'
                }
            else:
                correct = sum(1 for p in predictions if p['predicted_answer'] == p['gold_answer_idx'])
                acc = correct / len(predictions) if predictions else 0.0
                adt_result = {
                    'adt': acc,  # Use accuracy as adt when only unanswerable
                    'acc_answerable': 0.0,
                    'acc_unanswerable': acc,
                    'note': 'Only unanswerable instances present'
                }
    except Exception as e:
        print(f"⚠️ Warning: Error calculating ADT score: {e}")
        correct = sum(1 for p in predictions if p['predicted_answer'] == p['gold_answer_idx'])
        acc = correct / len(predictions) if predictions else 0.0
        adt_result = {
            'adt': acc,
            'acc_answerable': acc if has_answerable else 0.0,
            'acc_unanswerable': acc if not has_answerable else 0.0,
            'error': str(e)
        }
    
    # Build output similar to evaluate_file
    out: Dict = {
        'adt_score': adt_result,
        'acc_all': evaluate_predictions_safe(predictions, True),
        'acc_sufficient_evidence': {
            'multi-hop': evaluate_predictions_safe([
                p for p in predictions if p['answerable'] == 'answerable-sufficient' and p['category'] == 'multi-hop'
            ]),
            'time-span': evaluate_predictions_safe([
                p for p in predictions if p['answerable'] == 'answerable-sufficient' and p['category'] == 'time-span'
            ]),
            'all': evaluate_predictions_safe([
                p for p in predictions if p['answerable'] == 'answerable-sufficient'
            ]),
        },
        'acc_insufficient_evidence': {
            'multi-hop': evaluate_predictions_safe([
                p for p in predictions if p['answerable'] == 'answerable-insufficient' and p['category'] == 'multi-hop'
            ]),
            'time-span': evaluate_predictions_safe([
                p for p in predictions if p['answerable'] == 'answerable-insufficient' and p['category'] == 'time-span'
            ]),
            'all': evaluate_predictions_safe([
                p for p in predictions if p['answerable'] == 'answerable-insufficient'
            ]),
        },
        'acc_unanswerable': {
            'uncertain-specificity': evaluate_predictions_safe([
                p for p in predictions if p['category'] == 'uncertain-specificity'
            ]),
            'false-premise': evaluate_predictions_safe([
                p for p in predictions if p['category'] == 'false-premise'
            ]),
            'all': evaluate_predictions_safe([
                p for p in predictions if p['answerable'] == 'unanswerable'
            ]),
        }
    }
    
    # Don't print full JSON, it's too verbose
    # Only save to file, summary will be printed later
    return out


def load_neoqa_dev_set(dataset_path: Path, random_seed: int = 42, filter_sufficient: bool = False) -> List[Dict]:
    """
    Load dev set from HuggingFace dataset format and convert to NeoQALoader format.
    
    The HuggingFace dataset has 'validation' split which corresponds to 'dev' split.
    
    Args:
        dataset_path: Path to HuggingFace dataset
        random_seed: Random seed for shuffling answer options
        filter_sufficient: If True, only keep instances with 'answerable-sufficient'
    """
    print(f"Loading dataset from: {dataset_path}")
    dataset = load_from_disk(str(dataset_path))
    
    # Use 'validation' split as 'dev' split
    dev_data = dataset['validation']
    print(f"Loaded {len(dev_data)} dev examples")
    
    # Convert to list of dicts and prepare in NeoQALoader format
    instances = []
    for example in dev_data:
        # Filter by answerable status if requested
        if filter_sufficient:
            answerable = example.get('answerable', '')
            if answerable != 'answerable-sufficient':
                continue
        # Convert to dict
        instance_dict = dict(example)
        
        # Map fields to match NeoQALoader's expected format
        # HuggingFace format uses 'options' and 'gold_answer', NeoQALoader expects 'answer_options' and 'answer'
        if 'options' in instance_dict and 'answer_options' not in instance_dict:
            instance_dict['answer_options'] = instance_dict['options']
        if 'gold_answer' in instance_dict and 'answer' not in instance_dict:
            instance_dict['answer'] = instance_dict['gold_answer']
        
        # Handle answer options shuffling (like NeoQALoader does)
        answer_options = instance_dict['answer_options'][:]
        question_family_id = instance_dict.get('question_family_id', instance_dict.get('question_id', ''))
        answer_options = seeded_shuffle(answer_options, question_family_id, random_seed)
        
        # Find gold answer index
        gold_answer = instance_dict['answer']
        try:
            gold_answer_idx = answer_options.index(gold_answer)
        except ValueError:
            # Fallback to existing gold_answer_idx if available
            gold_answer_idx = instance_dict.get('gold_answer_idx', -1)
        
        # Prepare instance in NeoQALoader format
        prepared_instance = {
            'timeline_id': instance_dict.get('timeline_id', ''),
            'instance_id': instance_dict.get('instance_id', ''),
            'question_id': instance_dict.get('question_id', ''),
            'parent_question_id': instance_dict.get('parent_question_id', ''),
            'question_family_id': instance_dict.get('question_family_id', instance_dict.get('question_id', '')),
            'answerable': instance_dict.get('answerable', ''),
            'category': instance_dict.get('category', ''),
            'date': instance_dict.get('date', ''),
            'question': instance_dict.get('question', ''),
            'gold_answer': gold_answer,
            'created_at': instance_dict.get('created_at', ''),
            'options': answer_options,
            'gold_answer_idx': gold_answer_idx,
            'news_articles': instance_dict.get('news_articles', []),
            'num_documents': instance_dict.get('num_documents', len(instance_dict.get('news_articles', [])))
        }
        
        instances.append(prepared_instance)
    
    if filter_sufficient:
        print(f"Filtered to {len(instances)} instances with sufficient evidence (answerable-sufficient)")
    else:
        print(f"Prepared {len(instances)} instances (all answerable types)")
    return instances


def run_prompt_selection(
    model_name: str,
    api_url: str,
    template_name: str,
    dataset_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    enable_thinking: bool = False,
    random_seed: int = 1,
    max_tokens: Optional[int] = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = -1,
    repetition_penalty: float = 1.0,
    force_rewrite: bool = False,
    debug: bool = False,
    filter_sufficient: bool = False,
    batch_save_size: int = 64,
    num_thread: int = 1,
):
    """
    Run prompt selection on dev set.
    
    Args:
        model_name: Model name (short name, e.g., "Qwen3-8B", "Phi-3-mini")
        api_url: API URL for vLLM server
        template_name: Template name (e.g., "last-line-instructions-1.txt")
        dataset_path: Path to HuggingFace dataset
        output_dir: Output directory
        enable_thinking: Enable thinking mode
        random_seed: Random seed for shuffling
        max_tokens: Maximum tokens for API response
        temperature: Sampling temperature
        top_p: Top-p sampling parameter
        top_k: Top-k sampling parameter
        repetition_penalty: Repetition penalty
        force_rewrite: Force rewrite existing results
        debug: Enable debug output
        filter_sufficient: If True, only process instances with sufficient evidence (default: False)
        batch_save_size: Number of results to accumulate before saving (default: 64)
        num_thread: Number of parallel threads for API calls (default: 1)
    """
    print("=" * 80)
    print("Prompt Selection on Dev Set")
    print("=" * 80)
    
    # Map model name (short name) to full HuggingFace name for API calls
    full_model_name = get_full_name(model_name)
    # Get short name for result saving (normalize in case full name was passed)
    short_model_name = get_short_name(full_model_name)
    
    if model_name != full_model_name:
        print(f"Model name mapping: {model_name} → {full_model_name}")
    print(f"Short name for results: {short_model_name}")
    
    print(f"Model (full): {full_model_name}")
    print(f"Model (short): {short_model_name}")
    print(f"Thinking mode: {'enabled' if enable_thinking else 'disabled'}")
    print(f"Template: {template_name}")
    print(f"API URL: {api_url}")
    
    # Set max_tokens based on thinking mode if not explicitly provided
    if max_tokens is None:
        max_tokens = 10000 if enable_thinking else 3000
    
    print(f"Max tokens: {max_tokens} (auto-set based on thinking mode)")
    print(f"Temperature: {temperature}")
    print(f"Top-p: {top_p}")
    print(f"Top-k: {top_k}")
    
    # Set paths
    if dataset_path is None:
        dataset_path = DEFAULT_DATASET_PATH
    if output_dir is None:
        output_dir = DEFAULT_OUTPUT_DIR
    
    dataset_path = Path(dataset_path).expanduser()
    output_dir = Path(output_dir).expanduser()
    
    print(f"Dataset path: {dataset_path}")
    print(f"Output directory: {output_dir}")
    print("=" * 80)
    
    # Load template
    print(f"\nLoading template: {template_name}")
    template_text = load_prompt_template(template_name)
    
    # Load data
    print("\nLoading dev set...")
    instances = load_neoqa_dev_set(dataset_path, random_seed=random_seed, filter_sufficient=filter_sufficient)
    
    # Create output directory structure
    # Use short name for directory naming
    # Only add "_think" suffix for Qwen3 series when thinking is enabled
    is_qwen3 = short_model_name.startswith("Qwen3")
    if is_qwen3 and enable_thinking:
        model_dir_name = f"{short_model_name}-Think"
    else:
        model_dir_name = short_model_name
    
    template_variant = Path(template_name).stem  # Remove .txt extension
    output_model_dir = output_dir / model_dir_name
    output_model_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_model_dir / f"{template_variant}.jsonl"
    metrics_file = output_model_dir / f"{template_variant}.metrics.json"
    
    # Load existing results if not force rewrite
    existing_instance_ids = set()
    if not force_rewrite and output_file.exists():
        print(f"\nLoading existing results from {output_file}")
        existing_results = read_jsonl(str(output_file))
        existing_instance_ids = {r['instance_id'] for r in existing_results}
        print(f"Found {len(existing_instance_ids)} existing results")
    
    # Filter instances to process
    instances_to_process = [inst for inst in instances if inst['instance_id'] not in existing_instance_ids]
    
    if not instances_to_process:
        print("\n✅ All instances already processed!")
        # Still evaluate existing results
        if output_file.exists():
            print("\nEvaluating existing results...")
            metrics = evaluate_file_safe(str(output_file))
            store_json(metrics, str(metrics_file), pretty=True)
            print('ADT Score:', json.dumps(metrics['adt_score'], indent=2))
        return
    
    print(f"\nProcessing {len(instances_to_process)} remaining instances...")
    print(f"Using {num_thread} parallel thread(s)")
    
    # Initialize parser
    parser = SilentLastLineOutputParser(num_answer_options=7)  # NeoQA has 7 options max
    
    # Process instances with batch saving
    correct = 0
    total_processed = 0
    batch_results = []
    write_lock = Lock()  # Lock for thread-safe file writing
    
    output_mode = 'a' if not force_rewrite and output_file.exists() else 'w'
    
    def process_instance(instance: Dict) -> Dict:
        """Process a single instance and return result"""
        # Create prompt
        prompt = create_prompt(instance, template_text)
        
        # Call model
        reasoning_content, response_content = call_local_llm_api(
            prompt=prompt,
            api_url=api_url,
            model_name=full_model_name,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            enable_thinking=enable_thinking,
        )
        
        # Ensure they are strings, not None (defensive check)
        reasoning_content = reasoning_content or ""
        response_content = response_content or ""
        
        # Parse answer
        if response_content and len(response_content.strip()) > 0:
            parse_result = parser.select_answer(response_content, instance['options'])
        elif reasoning_content and len(reasoning_content.strip()) > 0:
            all_response = reasoning_content + "\n" + response_content
            parse_result = parser.select_answer(all_response, instance['options'])
        else:
            parse_result = {'parsed': False, 'answered': -1}
        
        predicted_answer_idx = parse_result.get('answered', -1)
        
        # Check correctness
        gold_answer_idx = instance['gold_answer_idx']
        is_correct = (predicted_answer_idx == gold_answer_idx)
        
        # Create result entry
        result = {
            'instance_id': instance['instance_id'],
            'question_id': instance['question_id'],
            'question_family_id': instance['question_family_id'],
            'timeline_id': instance['timeline_id'],
            'question': instance['question'],
            'answerable': instance['answerable'],
            'category': instance['category'],
            'date': instance['date'],
            'options': instance['options'],
            'gold_answer': instance['gold_answer'],
            'gold_answer_idx': gold_answer_idx,
            'predicted_answer': predicted_answer_idx,
            'reasoning_content': reasoning_content,
            'response_content': response_content,
            'prompt': prompt,
            'correct': is_correct,
            'num_documents': instance['num_documents'],
        }
        
        return result
    
    with open(output_file, output_mode, encoding='utf-8') as outfile:
        if num_thread == 1:
            # Sequential processing (original behavior)
            for instance in tqdm(instances_to_process, desc="Processing"):
                result = process_instance(instance)
                
                if result['correct']:
                    correct += 1
                total_processed += 1
                
                # Add to batch
                batch_results.append(result)
                
                # Save batch when it reaches batch_save_size
                if len(batch_results) >= batch_save_size:
                    for res in batch_results:
                        outfile.write(json.dumps(res, ensure_ascii=False) + '\n')
                    outfile.flush()
                    batch_results = []
                
                # Debug output
                if debug and total_processed <= 3:
                    print("\n" + "=" * 80)
                    print(f"Example {total_processed}:")
                    print(f"Question: {instance['question'][:150]}...")
                    print(f"Gold answer idx: {result['gold_answer_idx']}")
                    print(f"Gold answer: {instance['options'][result['gold_answer_idx']] if result['gold_answer_idx'] < len(instance['options']) else 'N/A'}")
                    print(f"Predicted idx: {result['predicted_answer']}")
                    print(f"Predicted: {instance['options'][result['predicted_answer']] if result['predicted_answer'] >= 0 and result['predicted_answer'] < len(instance['options']) else 'FAILED TO PARSE'}")
                    print(f"Correct: {result['correct']}")
                    print(f"Response (first 500 chars): {result['response'][:500]}")
                    print("=" * 80)
        else:
            # Parallel processing
            # Store results with their original index to maintain order
            results_dict = {}  # index -> result
            next_index_to_save = 0  # Track the next index that should be saved
            
            with ThreadPoolExecutor(max_workers=num_thread) as executor:
                # Submit all tasks with their indices
                future_to_index = {
                    executor.submit(process_instance, instance): idx 
                    for idx, instance in enumerate(instances_to_process)
                }
                
                # Process completed tasks
                for future in tqdm(as_completed(future_to_index), total=len(instances_to_process), desc="Processing"):
                    idx = future_to_index[future]
                    try:
                        result = future.result()
                        results_dict[idx] = result
                        
                        # Save results in order: check if we can save the next expected result
                        # Keep saving consecutive results starting from next_index_to_save
                        while next_index_to_save in results_dict:
                            result_to_save = results_dict.pop(next_index_to_save)
                            
                            if result_to_save['correct']:
                                correct += 1
                            total_processed += 1
                            
                            batch_results.append(result_to_save)
                            next_index_to_save += 1
                            
                            # Save batch when it reaches batch_save_size
                            if len(batch_results) >= batch_save_size:
                                with write_lock:
                                    for res in batch_results:
                                        outfile.write(json.dumps(res, ensure_ascii=False) + '\n')
                                    outfile.flush()
                                batch_results = []
                                
                    except Exception as e:
                        print(f"\n⚠️ Error processing instance at index {idx}: {e}")
                
                # Save any remaining results in order
                while len(results_dict) > 0:
                    # Get the minimum remaining index
                    min_idx = min(results_dict.keys())
                    # Only save if it's the next expected index
                    if min_idx == next_index_to_save:
                        result_to_save = results_dict.pop(min_idx)
                        
                        if result_to_save['correct']:
                            correct += 1
                        total_processed += 1
                        
                        batch_results.append(result_to_save)
                        next_index_to_save += 1
                        
                        # Save batch when it reaches batch_save_size
                        if len(batch_results) >= batch_save_size:
                            with write_lock:
                                for res in batch_results:
                                    outfile.write(json.dumps(res, ensure_ascii=False) + '\n')
                                outfile.flush()
                            batch_results = []
                    else:
                        # This shouldn't happen, but handle it gracefully
                        print(f"\n⚠️ Warning: Missing index {next_index_to_save}, skipping to {min_idx}")
                        next_index_to_save = min_idx
                        
                        # Debug output (moved outside parallel block for ordered display)
        
        # Save remaining results (in order)
        with write_lock:
            if batch_results:
                for res in batch_results:
                    outfile.write(json.dumps(res, ensure_ascii=False) + '\n')
                outfile.flush()
        
        # Debug output (show first few results in order)
        if debug and instances_to_process:
            print("\n" + "=" * 80)
            print("Debug: First 3 results (in order):")
            # Re-read first few results from file to show in order
            if output_file.exists():
                saved_results = read_jsonl(str(output_file))
                for i, res in enumerate(saved_results[:3]):
                    print(f"\nExample {i+1}:")
                    print(f"  Instance ID: {res.get('instance_id', 'N/A')}")
                    print(f"  Question: {res.get('question', 'N/A')[:150]}...")
                    print(f"  Correct: {res.get('correct', False)}")
            print("=" * 80)
    
    # Evaluate all results
    print("\nEvaluating results...")
    metrics = evaluate_file_safe(str(output_file))
    store_json(metrics, str(metrics_file), pretty=True)
    
    # Print simplified summary
    print("\n" + "=" * 80)
    print("PROMPT SELECTION SUMMARY")
    print("=" * 80)
    
    # Extract accuracy values from sufficient evidence metrics
    sufficient = metrics.get('acc_sufficient_evidence', {})
    multi_hop_acc = sufficient.get('multi-hop', {}).get('accuracy', 0.0)
    time_span_acc = sufficient.get('time-span', {}).get('accuracy', 0.0)
    overall_acc = sufficient.get('all', {}).get('accuracy', 0.0)
    
    print(f"Multi-hop accuracy:   {multi_hop_acc:.4f} ({multi_hop_acc * 100:.2f}%)")
    print(f"Time-span accuracy:   {time_span_acc:.4f} ({time_span_acc * 100:.2f}%)")
    print(f"Overall accuracy:     {overall_acc:.4f} ({overall_acc * 100:.2f}%)")
    print(f"\nResults saved to: {output_file}")
    print(f"Metrics saved to: {metrics_file}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Prompt selection on dev set using baseline structure"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name (short or full name, e.g., Qwen3-8B, Phi-3-mini)"
    )
    parser.add_argument(
        "--api_url",
        type=str,
        default="http://localhost:8000/v1/chat/completions",
        help="Local LLM API URL"
    )
    parser.add_argument(
        "--template",
        type=str,
        required=True,
        help="Template name (e.g., last-line-instructions-1.txt)"
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=str(DEFAULT_DATASET_PATH),
        help="Path to HuggingFace dataset directory"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output directory"
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        default=False,
        help="Enable thinking mode (for reasoning models)"
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=1,
        help="Random seed for shuffling (default: 1)"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum tokens for API response (default: 10000 if --enable-thinking, else 3000)"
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
        "--force-rewrite",
        action="store_true",
        default=False,
        help="Force rewrite existing results"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Enable debug output"
    )
    parser.add_argument(
        "--filter-sufficient",
        action="store_true",
        default=False,
        help="Only process instances with sufficient evidence (answerable-sufficient)"
    )
    parser.add_argument(
        "--batch-save-size",
        type=int,
        default=64,
        help="Number of results to accumulate before saving (default: 64)"
    )
    parser.add_argument(
        "--num-thread",
        type=int,
        default=1,
        help="Number of parallel threads for API calls (default: 1, use higher for parallel processing)"
    )
    
    args = parser.parse_args()
    
    # Run prompt selection
    # Note: max_tokens will be auto-set based on enable_thinking if None
    run_prompt_selection(
        model_name=args.model,
        api_url=args.api_url,
        template_name=args.template,
        dataset_path=Path(args.dataset_path),
        output_dir=Path(args.output_dir),
        enable_thinking=args.enable_thinking,
        random_seed=args.random_seed,
        max_tokens=args.max_tokens,  # None = auto-set based on thinking mode
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        force_rewrite=args.force_rewrite,
        debug=args.debug,
        filter_sufficient=args.filter_sufficient,
        batch_save_size=args.batch_save_size,
        num_thread=args.num_thread,
    )


if __name__ == "__main__":
    main()


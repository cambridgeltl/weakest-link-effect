#!/usr/bin/env python3
"""
Oracle Performance Test: No-Document Ablation

This script mirrors the gold-only oracle evaluation but removes every document
from the prompt. The goal is to measure whether a model can still answer
questions purely from memorized knowledge or spurious cues (options, question,
etc.). Everything else (prompt format, task instruction, option shuffling,
reasoning settings) matches the gold-only configuration to keep the comparison
fair.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import requests
from tqdm import tqdm
from xopen import xopen

HERE = Path(__file__).resolve()
SRC_ROOT = HERE.parents[2]
PROJECT_ROOT = SRC_ROOT.parent

if str(SRC_ROOT) not in sys.path:
    sys.path.append(str(SRC_ROOT))

from utils.model_name_mapping import get_full_name, get_short_name
from utils.neoqa_answer_extraction import extract_answer_index
from utils.neoqa_prompting import Document, get_model_task_instruction, get_neoqa_prompt
from build_neoqa_multiatten_prompts import seeded_shuffle

DEFAULT_BANK_FILE = PROJECT_ROOT / "dataset" / "processed_neoqa_bank" / "neoqa_bank_18docs.jsonl"
NO_DOC_RESULTS_DIR = PROJECT_ROOT / "results" / "neoqa" / "same_timeline" / "no_doc_ablation"


def call_local_llm_api(
    prompt: str,
    api_url: str,
    model_name: str,
    max_tokens: int = 3000,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = -1,
    repetition_penalty: float = 1.0,
    enable_thinking: bool = True,
    debug: bool = False,
    attempt_num: int = 10,
) -> Tuple[str, str]:
    """Call local LLM API (vLLM OpenAI-compatible endpoint) with retry logic."""

    if "qwen3-8b" in model_name.lower() and not enable_thinking:
        prompt = prompt.rstrip() + "\n/no_think"

    payload = {
        "model": model_name,
        "messages": [
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }

    timeout = 600 if enable_thinking else 180
    attempt = 0
    wait_sec = 0.1

    while attempt < attempt_num:
        try:
            response = requests.post(api_url, json=payload, timeout=timeout)
            response.raise_for_status()
            result = response.json()

            message = result.get("choices", [{}])[0].get("message", {})
            content = message.get("content", "") or ""
            reasoning_content = message.get("reasoning_content", "") or ""
            return content, reasoning_content

        except requests.exceptions.HTTPError as e:
            attempt += 1
            error_detail = ""
            try:
                if hasattr(e.response, "text"):
                    error_detail = e.response.text[:200]
            except Exception:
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
                print("❌ API call failed after multiple attempts. Returning empty output.")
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
                print("❌ API call failed after multiple attempts. Returning empty output.")
                return "", ""

    return "", ""


def load_data(data_dir: Optional[str] = None, bank_file: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load data from bank file or legacy directory, matching gold-only loader."""

    all_examples: List[Dict[str, Any]] = []

    if bank_file:
        bank_path = Path(bank_file).expanduser()
        if bank_path.exists():
            print(f"Loading from bank file: {bank_path}")
            with open(bank_path, "r", encoding="utf-8") as f:
                for line in f:
                    entry = json.loads(line)
                    example = {
                        "question": entry["question"],
                        "answers": entry.get("answers", []),
                        "options": entry.get("options", []),
                        "gold_answer_idx": entry.get("gold_answer_idx"),
                        "ctxs": entry.get("gold_docs", []),
                        "question_id": entry.get("question_id", ""),
                        "metadata": entry.get("metadata", {}),
                    }
                    all_examples.append(example)
            print(f"Loaded {len(all_examples)} entries from bank file")
            return all_examples
        else:
            print(f"Warning: Bank file not found: {bank_path}")

    if not data_dir:
        raise FileNotFoundError("Either data_dir or bank_file must be provided.")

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
                question = example["question"]

                if question not in seen_questions:
                    seen_questions.add(question)
                    all_examples.append(example)

    return all_examples


def run_no_doc_inference(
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
    """Run inference with zero documents in the prompt."""

    print("=" * 80)
    print("No-Document Ablation")
    print("=" * 80)

    model_name_for_output = model_name
    # Strip thinking-mode suffix ("-Think" canonical, "-think" legacy) from the
    # identifier used for prompt/API lookup; keep original for output dir.
    model_name_for_prompt = model_name
    for _suffix in ("-Think", "-think"):
        if model_name.endswith(_suffix):
            model_name_for_prompt = model_name[: -len(_suffix)]
            break

    try:
        short_model_name = get_short_name(model_name_for_prompt)
    except KeyError:
        short_model_name = model_name_for_prompt

    try:
        full_model_name = get_full_name(short_model_name)
    except KeyError:
        full_model_name = short_model_name

    if model_name != full_model_name:
        print(f"Model name mapping: {model_name} → {full_model_name}")

    print(f"Model: {full_model_name}")
    print(f"API URL: {api_url}")

    if output_dir:
        output_dir = Path(output_dir).expanduser()
    else:
        output_dir = Path(NO_DOC_RESULTS_DIR).expanduser()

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

    print("\nLoading data...")
    all_examples = load_data(data_dir=str(data_dir) if data_dir else None, bank_file=bank_file)

    if num_samples == 40:
        import random

        random.seed(1)
        time_span_examples: List[Dict[str, Any]] = []
        multi_hop_examples: List[Dict[str, Any]] = []

        for ex in all_examples:
            metadata = ex.get("metadata", {})
            category = metadata.get("category", "unknown")
            if category == "time-span":
                time_span_examples.append(ex)
            elif category == "multi-hop":
                multi_hop_examples.append(ex)

        print(f"\nFound {len(time_span_examples)} time-span examples")
        print(f"Found {len(multi_hop_examples)} multi-hop examples")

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
        print(f"Selected {len(all_examples)} stratified examples")
    elif num_samples:
        all_examples = all_examples[:num_samples]

    print(f"Loaded {len(all_examples)} unique questions")

    model_name_clean = model_name_for_output.replace("/", "_")
    output_path = output_dir / model_name_clean
    output_path.mkdir(parents=True, exist_ok=True)

    if temperature == 0.0:
        output_file = output_path / "no_doc_results.jsonl"
    else:
        temp_str = f"temp_{temperature:.1f}".replace(".", "_")
        output_file = output_path / f"no_doc_results_{temp_str}.jsonl"

    existing_indices = set()
    if not force_rewrite and output_file.exists():
        print(f"\nLoading existing results from {output_file}")
        with xopen(output_file) as f:
            for line in f:
                result = json.loads(line)
                existing_indices.add(result["question"])
        print(f"Found {len(existing_indices)} existing results")

    examples_to_process: List[Dict[str, Any]] = []
    original_indices: List[int] = []
    for orig_idx, ex in enumerate(all_examples):
        if ex["question"] not in existing_indices:
            examples_to_process.append(ex)
            original_indices.append(orig_idx)

    if not examples_to_process:
        print("\n✅ All examples already processed!")
        return

    print(f"\nProcessing {len(examples_to_process)} remaining examples...")

    output_mode = "a" if not force_rewrite and output_file.exists() else "w"
    outfile = output_file.open(output_mode, encoding="utf-8")

    correct = 0
    total = 0
    parse_success = 0

    try:
        for idx, example in enumerate(tqdm(examples_to_process, desc="Processing")):
            raw_options = example["options"][:]
            metadata = example.get("metadata", {})
            question_family_id = metadata.get("question_family_id", example.get("question_id", ""))
            if not isinstance(question_family_id, str):
                question_family_id = str(question_family_id)

            shuffled_options = seeded_shuffle(raw_options, question_family_id, additional_seed_int=42)

            gold_answer = example.get("answers", [""])[0] if example.get("answers") else ""
            if not gold_answer:
                original_idx_val = example.get("gold_answer_idx", 0)
                if original_idx_val is not None and original_idx_val < len(raw_options):
                    gold_answer = raw_options[original_idx_val]

            try:
                gold_answer_idx = shuffled_options.index(gold_answer)
            except ValueError:
                gold_answer_idx = example.get("gold_answer_idx", 0)

            document_objs: List[Document] = []  # Explicitly provide an empty context list
            question_date = metadata.get("date", "") or example.get("date", "")

            task_instruction = get_model_task_instruction(short_model_name)
            prompt = get_neoqa_prompt(
                question=example["question"],
                documents=document_objs,
                options=shuffled_options,
                task_instruction=task_instruction,
                attention_instruction=None,
                question_date=question_date if question_date else None,
            )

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

            if model_response is None:
                model_response = ""
            if reasoning_content is None:
                reasoning_content = ""

            predicted_idx = extract_answer_index(model_response, shuffled_options)
            if predicted_idx is None and reasoning_content:
                predicted_idx = extract_answer_index(reasoning_content, shuffled_options)

            parse_success += 1 if predicted_idx is not None else 0
            is_correct = predicted_idx == gold_answer_idx

            if is_correct:
                correct += 1
            total += 1

            result = {
                "idx": original_indices[idx],
                "question": example["question"],
                "options": shuffled_options,
                "gold_answer_idx": gold_answer_idx,
                "predicted_answer_idx": predicted_idx,
                "reasoning_content": reasoning_content,
                "model_response": model_response,
                "extracted_answer": str(predicted_idx + 1) if predicted_idx is not None else "",
                "model": full_model_name,
                "model_temperature": temperature,
                "model_top_p": top_p,
                "response_length": len(model_response),
                "reasoning_length": len(reasoning_content),
                "total_length": len(model_response) + len(reasoning_content),
                "parse_success": predicted_idx is not None,
                "correct": is_correct,
                "experiment_type": "no_doc_ablation",
            }

            outfile.write(json.dumps(result, ensure_ascii=False) + "\n")
            outfile.flush()

            if debug:
                if total <= 3 or is_correct:
                    print("\n" + "=" * 80)
                    print(f"Example {total}:")
                    print(f"Question: {example['question'][:150]}...")
                    print(f"Gold answer idx (shuffled): {gold_answer_idx}")
                    gold_answer_text = (
                        shuffled_options[gold_answer_idx]
                        if 0 <= gold_answer_idx < len(shuffled_options)
                        else "N/A"
                    )
                    predicted_text = (
                        shuffled_options[predicted_idx]
                        if predicted_idx is not None and 0 <= predicted_idx < len(shuffled_options)
                        else "FAILED TO PARSE"
                    )
                    print(f"Gold answer: {gold_answer_text}")
                    print(f"Predicted idx: {predicted_idx}")
                    print(f"Predicted: {predicted_text}")
                    print(f"Correct: {is_correct}")
                    print("\nModel output (first 500 chars):")
                    preview = (model_response or reasoning_content)[:500]
                    print(preview)
                    if len(model_response) + len(reasoning_content) > 500:
                        print("...")
                    print("=" * 80)

    finally:
        outfile.close()

    print("\n" + "=" * 80)
    print("NO-DOC ABLATION SUMMARY")
    print("=" * 80)
    print(f"Total processed: {total}")
    print(f"Correct: {correct}")
    print(f"Parse successes: {parse_success}")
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
        "parse_success": parse_success,
        "output_file": str(output_file),
    }


def main():
    parser = argparse.ArgumentParser(description="No-document ablation for NeoQA models")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name (e.g., Qwen/Qwen2.5-7B-Instruct)",
    )
    parser.add_argument(
        "--api_url",
        type=str,
        default="http://localhost:8000/v1/chat/completions",
        help="Local LLM API URL",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Directory with processed data (old format, optional if --bank-file provided)",
    )
    parser.add_argument(
        "--bank-file",
        type=str,
        default=str(DEFAULT_BANK_FILE),
        help="Path to bank file (new format: multiatten_bank_18docs.jsonl)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(NO_DOC_RESULTS_DIR),
        help="Output directory",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Number of samples to process (default: all)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug output",
    )
    parser.add_argument(
        "--force-rewrite",
        action="store_true",
        help="Force rewrite existing results",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=3000,
        help="Maximum tokens for API response (default: 3000)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Top-p sampling parameter (default: 1.0)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=-1,
        help="Top-k sampling parameter (default: -1, disabled)",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="Repetition penalty (default: 1.0)",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        default=False,
        help="Enable thinking mode (for reasoning models). Default: False",
    )

    args = parser.parse_args()

    run_no_doc_inference(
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


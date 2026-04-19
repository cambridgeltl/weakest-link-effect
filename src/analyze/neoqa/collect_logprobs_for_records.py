#!/usr/bin/env python3
"""Collect option-level logprobs for multi-attention runs via the vLLM API.

Usage example::

    python -m src.analyze.collect_logprobs_for_records \
        --inputs results_multiatten_spread/<model_sanitized>/beginning/gold_at_b_dist3_matched.jsonl \
        --model <hf_model_name> \
        --mode matched \
        --correct-only any \
        --output results_analysis/Qwen_Qwen2.5-7B-Instruct/failure_diagnostics_new/logprobs_matched.jsonl

The script replays prompts against a vLLM chat endpoint with ``logprobs=True``
and writes JSONL records containing per-option probabilities and the returned
response text."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, Iterable, List

import requests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, help="Input JSONL files")
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000/v1/chat/completions",
        help="vLLM server endpoint",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model name served by the endpoint",
    )
    parser.add_argument(
        "--mode",
        choices=["na", "matched", "unmatched", "any"],
        default="any",
        help="Filter records by attention mode",
    )
    parser.add_argument(
        "--correct-only",
        choices=["true", "false", "any"],
        default="any",
        help="Filter records by correctness",
    )
    parser.add_argument("--limit", type=int, default=None, help="Maximum records to process")
    parser.add_argument(
        "--top-logprobs",
        type=int,
        default=10,
        help="Number of top logprobs to request per token",
    )
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Optional delay between API calls (seconds)",
    )
    parser.add_argument(
        "--attempt-num",
        type=int,
        default=3,
        help="Number of retries for each API request",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Request timeout in seconds",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to output and skip records already collected",
    )
    return parser.parse_args()


def load_records(paths: Iterable[str], mode_filter: str, correct_filter: str) -> Iterable[Dict]:
    for path_str in paths:
        path = Path(path_str)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        with path.open() as fin:
            for line in fin:
                record = json.loads(line)
                record.setdefault("source_file", str(path))
                if mode_filter != "any" and record.get("mode") != mode_filter:
                    continue
                if correct_filter != "any":
                    desired = correct_filter == "true"
                    if bool(record.get("correct")) != desired:
                        continue
                yield record


def request_with_logprobs(
    api_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_logprobs: int,
    attempt_num: int,
    timeout: int,
) -> Dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "logprobs": True,
        "top_logprobs": top_logprobs,
    }

    last_error = None
    for attempt in range(1, attempt_num + 1):
        try:
            resp = requests.post(api_url, json=payload, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            last_error = exc
            time.sleep(2 ** attempt * 0.1)
    raise RuntimeError(f"Failed after {attempt_num} attempts: {last_error}")


def extract_option_probs(logprobs_content: List[Dict], options: List[str]) -> Dict[str, float]:
    if not options:
        raise ValueError("Options list is empty")

    option_labels = [str(i + 1) for i in range(len(options))]

    answer_index = None
    for idx, entry in enumerate(logprobs_content):
        token = entry.get("token", "")
        if "Answer" in token or token.strip().lower() == "answer":
            answer_index = idx
            break
    if answer_index is None:
        for idx in range(len(logprobs_content) - 1, -1, -1):
            token = logprobs_content[idx].get("token", "")
            if token.strip().isdigit():
                answer_index = idx - 1
                break

    if answer_index is None:
        raise ValueError("Could not locate 'Answer' token")

    option_token_entry = None
    for idx in range(answer_index + 1, len(logprobs_content)):
        token = logprobs_content[idx].get("token", "")
        stripped = token.strip()
        if stripped and stripped[0].isdigit():
            option_token_entry = logprobs_content[idx]
            break

    if option_token_entry is None:
        raise ValueError("Could not find option token following 'Answer'")

    probs = {}
    for top in option_token_entry.get("top_logprobs", []):
        cand = top.get("token", "").strip()
        if cand in option_labels:
            probs[cand] = math.exp(top["logprob"])

    for label in option_labels:
        probs.setdefault(label, 0.0)

    total = sum(probs.values())
    if total > 0:
        probs = {k: v / total for k, v in probs.items()}

    return probs


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    existing_keys = set()
    file_mode = "a" if args.resume else "w"
    if args.resume and output_path.exists():
        with output_path.open() as fin:
            for line in fin:
                try:
                    existing_record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (existing_record.get("source_file"), existing_record.get("idx"))
                existing_keys.add(key)

    records = load_records(args.inputs, args.mode, args.correct_only)

    processed = 0
    with output_path.open(file_mode) as fout:
        for record in records:
            if args.limit is not None and processed >= args.limit:
                break

            key = (record.get("source_file"), record.get("idx"))
            if key in existing_keys:
                continue

            prompt = record.get("prompt")
            if not prompt:
                continue

            response = request_with_logprobs(
                api_url=args.api_url,
                model=args.model,
                prompt=prompt,
                max_tokens=record.get("response_length", 512) + 16,
                temperature=record.get("model_temperature", 0.0),
                top_logprobs=args.top_logprobs,
                attempt_num=args.attempt_num,
                timeout=args.timeout,
            )

            logprobs_content = response["choices"][0]["logprobs"]["content"]
            try:
                option_probs = extract_option_probs(logprobs_content, record.get("options", []))
            except ValueError:
                continue

            out_record = {
                "idx": record.get("idx"),
                "mode": record.get("mode"),
                "correct": record.get("correct"),
                "predicted_answer_idx": record.get("predicted_answer_idx"),
                "gold_answer_idx": record.get("gold_answer_idx"),
                "bucket_name": record.get("bucket_name"),
                "bucket_label": record.get("bucket_label"),
                "distance": record.get("distance"),
                "local_index": record.get("local_index"),
                "source_file": record.get("source_file"),
                "option_probs": option_probs,
                "response_content": response["choices"][0]["message"]["content"],
            }

            fout.write(json.dumps(out_record) + "\n")
            existing_keys.add(key)
            processed += 1

            if args.sleep > 0:
                time.sleep(args.sleep)

    print(f"Wrote {processed} records with logprob diagnostics to {output_path}")


if __name__ == "__main__":
    main()

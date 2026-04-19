#!/usr/bin/env python3
"""Unified NeoQA ablation runner: gold_only and no_doc.

Dispatches to the existing battle-tested inference functions rather than
rewriting them from scratch. Provides a single CLI with --mode {gold_only|no_doc}.

Replaces (for CLI purposes):
    src/infer/neoqa/async_neoqa_inference_gold_only.py
    src/infer/neoqa/async_neoqa_inference_no_docs.py

Usage:
    python -m src.infer.event.run_ablation \\
        --mode gold_only \\
        --bank-file dataset/processed_neoqa_bank/neoqa_bank_18docs.jsonl \\
        --model Qwen2.5-7B-Instruct \\
        --api-url http://localhost:8000/v1/chat/completions \\
        --results-dir results/neoqa/same_timeline/gold_only

    python -m src.infer.event.run_ablation --mode no_doc ...
"""
import argparse
import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# The OLD ablation modules need src/infer/neoqa on sys.path for their own imports
OLD_NEOQA_DIR = str(PROJECT_ROOT / "src" / "infer" / "neoqa")
if OLD_NEOQA_DIR not in sys.path:
    sys.path.insert(0, OLD_NEOQA_DIR)

from async_neoqa_inference_gold_only import run_gold_only_inference  # noqa: E402
from async_neoqa_inference_no_docs import run_no_doc_inference  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="NeoQA ablation runner: gold_only (oracle) or no_doc"
    )
    parser.add_argument(
        "--mode", choices=["gold_only", "no_doc"], required=True,
        help="Which ablation to run",
    )
    parser.add_argument("--bank-file", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--api-url", default="http://localhost:8000/v1/chat/completions",
    )
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=3000)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--force-rewrite", action="store_true")
    parser.add_argument("--debug", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()

    common_kwargs = dict(
        model_name=args.model,
        api_url=args.api_url,
        bank_file=args.bank_file,
        output_dir=args.results_dir,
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

    if args.mode == "gold_only":
        run_gold_only_inference(**common_kwargs)
    elif args.mode == "no_doc":
        run_no_doc_inference(**common_kwargs)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()

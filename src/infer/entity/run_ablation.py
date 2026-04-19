#!/usr/bin/env python3
"""Unified entity-QA ablation runner (gold_only / no_doc).

Replaces:
    src/infer/musique/run_musique_gold_only.py
    src/infer/musique/run_musique_no_doc.py
    src/infer/musique/run_musique_no_doc_ablation.py

Usage:
    python -m src.infer.entity.run_ablation \\
        --mode gold_only \\
        --bank-file dataset/processed_musique_bank/musique_bank_18docs.jsonl \\
        --model Qwen2.5-7B-Instruct \\
        --api-url http://localhost:8000/v1 \\
        --results-dir results/musique/2hop/gold_only

    python -m src.infer.entity.run_ablation --mode no_doc ...
"""
import argparse
import pathlib
import sys
from typing import Any, Dict, List

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.infer.entity.common import (  # noqa: E402
    build_ablation_record,
    call_llm_api,
    gold_only_docs,
    load_bank,
    no_docs,
    process_experiment_file,
)
from src.utils.model_name_mapping import get_full_name, get_short_name  # noqa: E402


MODE_ASSEMBLE = {
    "gold_only": gold_only_docs,
    "no_doc": no_docs,
}

MODE_FILENAME = {
    "gold_only": "gold_only_results.jsonl",
    "no_doc": "no_doc_results.jsonl",
}

MODE_EXPERIMENT_TYPE = {
    "gold_only": "gold_only_oracle",
    "no_doc": "no_doc_ablation",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Entity-QA ablation runner")
    parser.add_argument(
        "--mode", choices=["gold_only", "no_doc"], required=True,
        help="Which ablation: gold_only (gold docs only) or no_doc (no documents)",
    )
    parser.add_argument("--bank-file", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-url", default="http://localhost:8000/v1")
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=3000)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--prompt-id", type=int, default=0)
    parser.add_argument("--use-baseline-prompt", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--force-rewrite", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()

    bank_file = pathlib.Path(args.bank_file).expanduser()
    if not bank_file.exists():
        raise FileNotFoundError(f"Bank file not found: {bank_file}")

    full_model_name = get_full_name(args.model)
    canonical = get_short_name(full_model_name)
    model_dir = (
        f"{canonical}-Think" if canonical == "Qwen3-8B" and args.enable_thinking
        else canonical
    )

    results_dir = pathlib.Path(args.results_dir)
    output_file = results_dir / model_dir / MODE_FILENAME[args.mode]

    examples = load_bank(bank_file, num_samples=args.num_samples)
    assemble_fn = MODE_ASSEMBLE[args.mode]

    print(f"Mode: {args.mode}")
    print(f"Model: {full_model_name} ({canonical})")
    print(f"Bank: {bank_file} ({len(examples)} examples)")
    print(f"Output: {output_file}")

    def llm_fn(prompt: str):
        return call_llm_api(
            prompt,
            api_base=args.api_url,
            model_name=full_model_name,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            top_p=args.top_p,
            enable_thinking=args.enable_thinking,
            seed=args.seed,
            timeout=args.timeout,
        )

    def build_record(
        idx: int,
        example: Dict,
        documents: List[Dict],
        gold_positions: List[int],
        response_content: str,
        reasoning_content: str,
        pred_dict: Dict[str, Any],
        prompt: str,
    ) -> Dict:
        return build_ablation_record(
            idx=idx,
            question_id=example.get("question_id", example.get("id", "")),
            question=example["question"],
            model=full_model_name,
            temperature=args.temperature,
            top_p=args.top_p,
            prompt_id=args.prompt_id,
            enable_thinking=args.enable_thinking,
            num_documents=len(documents),
            # num_gold_docs counts gold docs *in the prompt*, not in the bank entry.
            # gold_only: all documents are gold (len(documents))
            # no_doc: zero documents (0)
            num_gold_docs=len(documents),
            gold_answer=example["answers"][0],
            is_answerable_gt=True,
            response_content=response_content,
            reasoning_content=reasoning_content,
            pred_dict=pred_dict,
            experiment_type=MODE_EXPERIMENT_TYPE[args.mode],
            prompt=prompt,
        )

    total = process_experiment_file(
        examples=examples,
        output_file=output_file,
        assemble_fn=assemble_fn,
        llm_fn=llm_fn,
        build_record=build_record,
        attention_instruction=None,
        num_threads=args.num_threads,
        force_rewrite=args.force_rewrite,
        prompt_id=args.prompt_id,
        use_baseline_prompt=args.use_baseline_prompt,
    )

    print(f"\n✅ Wrote {total} records to {output_file}")


if __name__ == "__main__":
    main()

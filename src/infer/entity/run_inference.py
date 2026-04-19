#!/usr/bin/env python3
"""Unified entity-QA inference runner.

Replaces the previous pair of scripts:
    src/infer/musique/run_musique_spread.py
    src/infer/musique/run_musique_cross.py

Usage:
    python -m src.infer.entity.run_inference \\
        --experiment spread \\
        --bank-file dataset/processed_musique_bank/musique_bank_18docs.jsonl \\
        --model Qwen2.5-7B-Instruct \\
        --api-url http://localhost:8000/v1 \\
        --results-dir results/musique/2hop/spread

    python -m src.infer.entity.run_inference \\
        --experiment cross \\
        ... (same args) \\
        --results-dir results/musique/2hop/cross
"""
import argparse
import pathlib
import sys
from functools import partial
from typing import Any, Dict, List, Tuple

# Make `src` imports work when run as a script or module
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.infer.entity.common import (  # noqa: E402
    BUCKET_CONFIG,
    BUCKET_PAIRS,
    assemble_documents_cross,
    assemble_documents_spread,
    build_attention_instruction,
    build_result_record,
    call_llm_api,
    get_cross_mode_entries,
    get_spread_mode_entries,
    load_bank,
    process_experiment_file,
)
from src.utils.model_name_mapping import get_full_name, get_short_name  # noqa: E402


def _parse_comma(s: str) -> List[str]:
    return [p.strip() for p in s.split(",") if p.strip()]


def _parse_int_comma(s: str) -> List[int]:
    return [int(p) for p in _parse_comma(s)]


def _parse_pairs(s: str) -> List[Tuple[str, str]]:
    """Parse 'beginning-midsection,beginning-tail' or 'all' into pairs."""
    if s.lower() == "all":
        return list(BUCKET_PAIRS)
    pairs: List[Tuple[str, str]] = []
    for item in _parse_comma(s):
        parts = item.split("-")
        if len(parts) != 2:
            raise ValueError(f"Bad pair format: {item}")
        pairs.append((parts[0], parts[1]))
    return pairs


def _run_spread(
    examples: List[Dict],
    args: argparse.Namespace,
    results_dir: pathlib.Path,
    model_dir: str,
    full_model_name: str,
    groups: List[str],
    distances: List[int],
    modes: List[str],
) -> None:
    for bucket_name in groups:
        bucket_slots = BUCKET_CONFIG[bucket_name]["slots"]
        bucket_label = BUCKET_CONFIG[bucket_name]["label"]
        for distance in distances:
            if distance > len(bucket_slots) - 1:
                print(f"  ⚠️  Skipping {bucket_name} distance={distance} (too large)")
                continue

            for entry in get_spread_mode_entries(bucket_name, distance, modes):
                config_name = f"gold_at_{bucket_label}_dist{distance}_{entry['label']}"
                output_file = (
                    results_dir / model_dir / bucket_name / f"{config_name}.jsonl"
                )

                if args.reverse_attention_order and len(entry["attention_positions"]) == 2:
                    entry["attention_positions"] = list(reversed(entry["attention_positions"]))

                attn_instruction = build_attention_instruction(entry["attention_positions"])
                assemble_fn = partial(
                    assemble_documents_spread,
                    bucket_name=bucket_name,
                    distance=distance,
                )
                llm_fn = _make_llm_fn(args, full_model_name)
                build_record = _make_record_builder(
                    args,
                    full_model_name,
                    mode_name=entry["mode"],
                    mode_variant=entry["label"],
                    attention_positions=[p + 1 for p in entry["attention_positions"]],
                    config_name=config_name,
                )

                print(f"\n=== {config_name} → {output_file} ===")
                process_experiment_file(
                    examples=examples,
                    output_file=output_file,
                    assemble_fn=lambda ex, af=assemble_fn: af(ex),
                    llm_fn=llm_fn,
                    build_record=build_record,
                    attention_instruction=attn_instruction,
                    num_threads=args.num_threads,
                    force_rewrite=args.force_rewrite,
                    prompt_id=args.prompt_id,
                    use_baseline_prompt=args.use_baseline_prompt,
                )


def _run_cross(
    examples: List[Dict],
    args: argparse.Namespace,
    results_dir: pathlib.Path,
    model_dir: str,
    full_model_name: str,
    pairs: List[Tuple[str, str]],
    local_indices: List[int],
    modes: List[str],
) -> None:
    for pair in pairs:
        pair_dir = f"{pair[0]}_{pair[1]}"
        for local_index in local_indices:
            for entry in get_cross_mode_entries(pair, local_index, modes, seed=args.seed):
                label1 = BUCKET_CONFIG[pair[0]]["label"]
                label2 = BUCKET_CONFIG[pair[1]]["label"]
                config_name = (
                    f"gold_pair_{label1}{label2}_idx{local_index}_{entry['label']}"
                )
                output_file = (
                    results_dir
                    / model_dir
                    / pair_dir
                    / f"idx{local_index}"
                    / f"{config_name}.jsonl"
                )

                if args.reverse_attention_order and len(entry["attention_positions"]) == 2:
                    entry["attention_positions"] = list(reversed(entry["attention_positions"]))

                attn_instruction = build_attention_instruction(entry["attention_positions"])
                assemble_fn = partial(
                    assemble_documents_cross,
                    bucket_pair=pair,
                    local_index=local_index,
                )
                llm_fn = _make_llm_fn(args, full_model_name)
                build_record = _make_record_builder(
                    args,
                    full_model_name,
                    mode_name=entry["mode"],
                    mode_variant=entry["label"],
                    attention_positions=[p + 1 for p in entry["attention_positions"]],
                    config_name=config_name,
                )

                print(f"\n=== {config_name} → {output_file} ===")
                process_experiment_file(
                    examples=examples,
                    output_file=output_file,
                    assemble_fn=lambda ex, af=assemble_fn: af(ex),
                    llm_fn=llm_fn,
                    build_record=build_record,
                    attention_instruction=attn_instruction,
                    num_threads=args.num_threads,
                    force_rewrite=args.force_rewrite,
                    prompt_id=args.prompt_id,
                    use_baseline_prompt=args.use_baseline_prompt,
                )


def _make_llm_fn(args: argparse.Namespace, full_model_name: str):
    def _call(prompt: str):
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
    return _call


def _make_record_builder(
    args: argparse.Namespace,
    full_model_name: str,
    *,
    mode_name: str,
    mode_variant: str,
    attention_positions: List[int],
    config_name: str,
):
    def _build(
        idx: int,
        example: Dict,
        documents: List[Dict],
        gold_positions: List[int],
        response_content: str,
        reasoning_content: str,
        pred_dict: Dict[str, Any],
        prompt: str,
    ) -> Dict:
        gold_distance = (
            gold_positions[1] - gold_positions[0] if len(gold_positions) >= 2 else 0
        )
        return build_result_record(
            idx=idx,
            question_id=example.get("question_id", example.get("id", "")),
            question=example["question"],
            model=full_model_name,
            temperature=args.temperature,
            top_p=args.top_p,
            prompt_id=args.prompt_id,
            enable_thinking=args.enable_thinking,
            mode=mode_name,
            mode_variant=mode_variant,
            attention_positions=attention_positions,
            gold_positions=gold_positions,
            num_documents=len(documents),
            num_gold_docs=len(example.get("gold_docs", [])),
            num_distractor_docs=len(example.get("distractor_docs", [])),
            gold_distance=gold_distance,
            gold_answer=example["answers"][0],
            is_answerable_gt=True,  # MuSiQue/2Wiki: all questions are answerable
            response_content=response_content,
            reasoning_content=reasoning_content,
            pred_dict=pred_dict,
            config_name=config_name,
            prompt=prompt,
        )
    return _build


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified entity-QA inference runner (spread / cross)"
    )
    parser.add_argument(
        "--experiment", choices=["spread", "cross"], required=True,
        help="Experiment type: spread (same bucket, varying distance) or "
             "cross (different buckets, same local index)",
    )
    parser.add_argument("--bank-file", required=True, help="Path to bank JSONL")
    parser.add_argument("--model", required=True, help="Model name")
    parser.add_argument("--api-url", default="http://localhost:8000/v1")
    parser.add_argument("--results-dir", required=True, help="Root output directory")
    parser.add_argument(
        "--groups", default="beginning,midsection,tail",
        help="(spread) comma-separated bucket names",
    )
    parser.add_argument(
        "--distances", default="1,2,3,4,5",
        help="(spread) comma-separated gold distances",
    )
    parser.add_argument(
        "--pairs", default="all",
        help="(cross) comma-separated bucket pairs, e.g. 'beginning-midsection' or 'all'",
    )
    parser.add_argument(
        "--local-indices", default="0,1,2,3,4,5",
        help="(cross) comma-separated local indices 0..5",
    )
    parser.add_argument(
        "--modes", default="na,matched,unmatched",
        help="Comma-separated modes: na, matched, unmatched",
    )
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
    parser.add_argument(
        "--reverse-attention-order",
        action="store_true",
        help="Reverse the order of attention target indices in the prompt "
             "(order-sensitivity test). Default: False.",
    )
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
    examples = load_bank(bank_file, num_samples=args.num_samples)
    modes = _parse_comma(args.modes)

    print(f"Model: {full_model_name} ({canonical})")
    print(f"Bank: {bank_file} ({len(examples)} examples)")
    print(f"Output root: {results_dir / model_dir}")
    print(f"Experiment: {args.experiment}")
    print(f"Modes: {modes}")

    if args.experiment == "spread":
        groups = _parse_comma(args.groups)
        distances = _parse_int_comma(args.distances)
        _run_spread(
            examples, args, results_dir, model_dir, full_model_name,
            groups, distances, modes,
        )
    else:  # cross
        pairs = _parse_pairs(args.pairs)
        local_indices = _parse_int_comma(args.local_indices)
        _run_cross(
            examples, args, results_dir, model_dir, full_model_name,
            pairs, local_indices, modes,
        )

    print("\n✅ Done.")


if __name__ == "__main__":
    main()

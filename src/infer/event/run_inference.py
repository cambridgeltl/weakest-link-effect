#!/usr/bin/env python3
"""Unified event-QA inference runner (NeoQA spread + cross).

Replaces the subprocess-based architecture of:
    src/infer/neoqa/run_neoqa_spread.py    (thin shell, forks builder per config)
    src/infer/neoqa/run_neoqa_cross.py     (thin shell, forks builder per config)
    src/infer/neoqa/build_neoqa_multiatten_prompts.py (builder, invoked per config)

The new runner iterates configurations in-process and reuses the well-tested
prompt-building + threading infrastructure from the old builder module.

Usage:
    python -m src.infer.event.run_inference \\
        --experiment spread \\
        --bank-file dataset/processed_neoqa_bank/neoqa_bank_18docs.jsonl \\
        --model Qwen2.5-7B-Instruct \\
        --api-url http://localhost:8000/v1/chat/completions \\
        --results-dir results/neoqa/same_timeline/spread

    python -m src.infer.event.run_inference --experiment cross ...
"""
import argparse
import json
import os
import pathlib
import sys
from typing import Dict, List, Tuple

# Ensure src/ is importable
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Also add src/infer/neoqa so the old builder's module-level imports work
OLD_NEOQA_DIR = str(PROJECT_ROOT / "src" / "infer" / "neoqa")
if OLD_NEOQA_DIR not in sys.path:
    sys.path.insert(0, OLD_NEOQA_DIR)

from src.infer.event.common import (  # noqa: E402
    BUCKET_CONFIG,
    BUCKET_PAIRS,
    get_cross_mode_entries,
    get_spread_mode_entries,
)
from src.utils.model_name_mapping import get_full_name, get_short_name  # noqa: E402

# Reuse the OLD prompt builder and inference manager (they're battle-tested)
from build_neoqa_multiatten_prompts import create_prompts  # noqa: E402
from async_neoqa_inference_multi_atten import (  # noqa: E402
    NeoQAInferenceManager,
    get_existing_indices,
    response_extractor,
    seed_everything,
)


def _parse_comma(s: str) -> List[str]:
    return [p.strip() for p in s.split(",") if p.strip()]


def _parse_int_comma(s: str) -> List[int]:
    return [int(p) for p in _parse_comma(s)]


def _parse_pairs(s: str) -> List[Tuple[str, str]]:
    if s.lower() == "all":
        return list(BUCKET_PAIRS)
    pairs: List[Tuple[str, str]] = []
    for item in _parse_comma(s):
        parts = item.split("-")
        if len(parts) != 2:
            raise ValueError(f"Bad pair format: {item}")
        pairs.append((parts[0], parts[1]))
    return pairs


def _normalize_api_url(api_url: str) -> str:
    """Ensure the API URL ends with /chat/completions (NeoQA manager's format)."""
    if api_url.endswith("/chat/completions"):
        return api_url
    if api_url.endswith("/v1"):
        return f"{api_url}/chat/completions"
    if api_url.endswith("/v1/"):
        return f"{api_url}chat/completions"
    return f"{api_url}/v1/chat/completions"


def _attention_to_strings(attention_positions: List[int], mode: str) -> List[str]:
    """Convert 0-based attention positions to the 1-based string form used by OLD code.

    OLD build_attention_targets returns ["na"] for na mode, else list of str(pos+1).
    """
    if mode == "na" or not attention_positions:
        return ["na"]
    return [str(p + 1) for p in attention_positions]


def _run_single_config(
    *,
    entries: List[Dict],
    bank_file: pathlib.Path,
    output_file: pathlib.Path,
    manager: NeoQAInferenceManager,
    mode: str,
    gold_positions: List[int],
    attention_positions: List[int],
    bucket_label: str,
    bucket_name: str,
    distance: int,
    model_name: str,
    temperature: float,
    top_p: float,
    random_seed: int,
    num_samples: int | None,
    force_rewrite: bool,
    local_index: int | None = None,
    unmatched_bucket_label: str | None = None,
    unmatched_bucket_name: str | None = None,
    unmatched_variant: str | None = None,
    unmatched_positions: List[int] | None = None,
) -> None:
    """Run one (config, mode) combination and write results to output_file."""
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if force_rewrite and output_file.exists():
        output_file.unlink()

    # Build prompts (reuses OLD create_prompts — handles option shuffling,
    # attention instruction injection, date handling, etc.)
    attention_to = _attention_to_strings(attention_positions, mode)
    prompts = create_prompts(
        entries=entries,
        gold_positions=gold_positions,
        attention_to=attention_to,
        attention_positions=attention_positions,
        model_name=model_name,
        mode=mode,
        bucket_label=bucket_label,
        bucket_name=bucket_name,
        distance=distance,
        temperature=temperature,
        random_seed=random_seed,
        unmatched_bucket_label=unmatched_bucket_label,
        unmatched_bucket_name=unmatched_bucket_name,
        unmatched_positions=unmatched_positions,
        unmatched_variant=unmatched_variant,
        local_index=local_index,
    )

    # Skip already-processed examples (resume support)
    existing = get_existing_indices(str(output_file))
    filtered = [p for p in prompts if p[0]["idx"] not in existing]
    if num_samples is not None:
        filtered = filtered[:num_samples]

    if not filtered:
        print(f"  ⏭️  {output_file.name}: all {len(prompts)} samples already processed")
        return

    print(f"  Running {len(filtered)}/{len(prompts)} samples → {output_file.name}")
    results = manager.run(filtered)

    # Append (skip duplicates from concurrent runs)
    final_existing = get_existing_indices(str(output_file))
    written = 0
    with open(output_file, "a", encoding="utf-8") as fout:
        for result in results:
            idx = result.get("idx")
            if idx is None or idx in final_existing:
                continue
            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            final_existing.add(idx)
            written += 1

    if results:
        correct = sum(
            1 for r in results
            if r.get("predicted_answer_idx") == r.get("gold_answer_idx")
            and r.get("predicted_answer_idx") is not None
        )
        accuracy = correct / len(results) if results else 0.0
        print(f"    ✅ Wrote {written}, accuracy on batch: {accuracy:.3f}")


def _make_manager(args: argparse.Namespace, full_model_name: str) -> NeoQAInferenceManager:
    api_url = _normalize_api_url(args.api_url)
    effective_max_tokens = 10000 if args.enable_thinking else args.max_tokens
    api_params = {
        "model_name": full_model_name,
        "api_url": api_url,
        "temperature": args.temperature,
        "max_tokens": effective_max_tokens,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "attempt_num": 10,
        "num_threads": args.num_threads,
        "seed": args.seed,
        "skip_reasoning": False,
        "enable_thinking": args.enable_thinking,
    }
    return NeoQAInferenceManager(api_params, response_extractor)


def _run_spread(
    entries: List[Dict],
    args: argparse.Namespace,
    results_dir: pathlib.Path,
    model_dir: str,
    full_model_name: str,
) -> None:
    groups = _parse_comma(args.groups)
    distances = _parse_int_comma(args.distances)
    modes = _parse_comma(args.modes)
    manager = _make_manager(args, full_model_name)

    for bucket_name in groups:
        bucket_label = BUCKET_CONFIG[bucket_name]["label"]
        for distance in distances:
            gold_positions = [
                BUCKET_CONFIG[bucket_name]["base"],
                BUCKET_CONFIG[bucket_name]["base"] + distance,
            ]
            mode_entries = get_spread_mode_entries(bucket_name, distance, modes)

            for entry in mode_entries:
                filename = f"gold_at_{bucket_label}_dist{distance}_{entry['label']}"
                output_file = results_dir / model_dir / bucket_name / f"{filename}.jsonl"

                if args.reverse_attention_order and len(entry["attention_positions"]) == 2:
                    entry["attention_positions"] = list(reversed(entry["attention_positions"]))

                _run_single_config(
                    entries=entries,
                    bank_file=pathlib.Path(args.bank_file),
                    output_file=output_file,
                    manager=manager,
                    mode=entry["mode"],
                    gold_positions=gold_positions,
                    attention_positions=entry["attention_positions"],
                    bucket_label=bucket_label,
                    bucket_name=bucket_name,
                    distance=distance,
                    model_name=full_model_name,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    random_seed=args.seed,
                    num_samples=args.num_samples,
                    force_rewrite=args.force_rewrite,
                    unmatched_bucket_name=entry.get("unmatched_bucket"),
                    unmatched_bucket_label=(
                        BUCKET_CONFIG[entry["unmatched_bucket"]]["label"]
                        if entry.get("unmatched_bucket")
                        else None
                    ),
                    unmatched_positions=(
                        entry["attention_positions"]
                        if entry["mode"] == "unmatched"
                        else None
                    ),
                )


def _run_cross(
    entries: List[Dict],
    args: argparse.Namespace,
    results_dir: pathlib.Path,
    model_dir: str,
    full_model_name: str,
) -> None:
    pairs = _parse_pairs(args.pairs)
    local_indices = _parse_int_comma(args.local_indices)
    modes = _parse_comma(args.modes)
    manager = _make_manager(args, full_model_name)

    for pair in pairs:
        pair_label = "".join(BUCKET_CONFIG[b]["label"] for b in pair)
        pair_name = f"{pair[0]}_{pair[1]}"
        for local_index in local_indices:
            gold_positions = [
                BUCKET_CONFIG[pair[0]]["slots"][local_index],
                BUCKET_CONFIG[pair[1]]["slots"][local_index],
            ]
            distance = abs(gold_positions[0] - gold_positions[1])
            mode_entries = get_cross_mode_entries(pair, local_index, modes, seed=args.seed)

            for entry in mode_entries:
                filename = (
                    f"gold_pair_{pair_label}_idx{local_index}_{entry['label']}"
                )
                output_file = (
                    results_dir / model_dir / pair_name / f"idx{local_index}" / f"{filename}.jsonl"
                )

                if args.reverse_attention_order and len(entry["attention_positions"]) == 2:
                    entry["attention_positions"] = list(reversed(entry["attention_positions"]))

                _run_single_config(
                    entries=entries,
                    bank_file=pathlib.Path(args.bank_file),
                    output_file=output_file,
                    manager=manager,
                    mode=entry["mode"],
                    gold_positions=gold_positions,
                    attention_positions=entry["attention_positions"],
                    bucket_label=pair_label,
                    bucket_name=pair_name,
                    distance=distance,
                    model_name=full_model_name,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    random_seed=args.seed,
                    num_samples=args.num_samples,
                    force_rewrite=args.force_rewrite,
                    local_index=local_index,
                    unmatched_bucket_name=entry.get("unmatched_bucket"),
                    unmatched_bucket_label=(
                        BUCKET_CONFIG[entry["unmatched_bucket"]]["label"]
                        if entry.get("unmatched_bucket")
                        else None
                    ),
                    unmatched_positions=(
                        entry["attention_positions"]
                        if entry["mode"] == "unmatched"
                        else None
                    ),
                )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified event-QA inference runner (NeoQA spread / cross)"
    )
    parser.add_argument(
        "--experiment", choices=["spread", "cross"], required=True,
    )
    parser.add_argument(
        "--bank-file", required=True,
        default="dataset/processed_neoqa_bank/neoqa_bank_18docs.jsonl",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--api-url", default="http://localhost:8000/v1/chat/completions",
    )
    parser.add_argument("--results-dir", required=True)
    parser.add_argument(
        "--groups", default="beginning,midsection,tail",
        help="(spread) comma-separated bucket names",
    )
    parser.add_argument(
        "--distances", default="1,2,3,4,5",
        help="(spread) comma-separated distances between golds",
    )
    parser.add_argument(
        "--pairs", default="all",
        help="(cross) comma-separated bucket pairs or 'all'",
    )
    parser.add_argument(
        "--local-indices", default="0,1,2,3,4,5",
        help="(cross) comma-separated local indices within buckets",
    )
    parser.add_argument(
        "--modes", default="na,matched,unmatched",
    )
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=3000)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--num-threads", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable-thinking", action="store_true")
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
    seed_everything(args.seed)

    bank_file = pathlib.Path(os.path.expanduser(args.bank_file))
    if not bank_file.exists():
        raise FileNotFoundError(f"Bank file not found: {bank_file}")

    # Load bank once (all configs share the same entries)
    entries = []
    with open(bank_file) as f:
        for line in f:
            entries.append(json.loads(line))
    if not entries:
        raise ValueError(f"No entries found in {bank_file}")

    full_model_name = get_full_name(args.model)
    canonical = get_short_name(full_model_name)
    # Canonical output dir for Qwen3-8B thinking mode: "Qwen3-8B-Think".
    model_dir = (
        f"{canonical}-Think" if canonical.lower().startswith("qwen3-8b") and args.enable_thinking
        else canonical
    )

    results_dir = pathlib.Path(args.results_dir)

    print(f"Experiment: {args.experiment}")
    print(f"Model: {full_model_name} ({canonical})")
    print(f"Bank: {bank_file} ({len(entries)} entries)")
    print(f"Output root: {results_dir / model_dir}")
    print()

    if args.experiment == "spread":
        _run_spread(entries, args, results_dir, model_dir, full_model_name)
    else:
        _run_cross(entries, args, results_dir, model_dir, full_model_name)

    print("\n✅ Done.")


if __name__ == "__main__":
    main()

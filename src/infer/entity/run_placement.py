"""Unified CLI for multihop (3/4-hop) placement inference.

Replaces src/infer_multihop/inference.py. Invocation:

    python -m src.infer.entity.run_placement \
        --bank-file dataset/processed_musique_bank/musique_bank_3hop_ordered_18docs.jsonl \
        --output-dir results/musique/multihop/placement/3hop/Qwen2.5-7B-Instruct \
        --model Qwen2.5-7B-Instruct \
        --api-url http://localhost:8000/v1 \
        --num-hops 3 \
        --config-name 2B_1M \
        --modes na,matched,unmatched \
        --num-threads 15

Iterates over shift values (for `all_*` configs) and writes one JSONL per
(shift, mode) combination:

    {num_hops}hop_golds_{label}_{mode}.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

# Allow "python -m src.infer.entity.run_placement" from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.infer.entity.common import (
    build_musique_prompt,
    call_llm_api,
    extract_answer_from_response,
    load_bank,
)
from src.infer.entity.placement import (
    assemble_documents_placement,
    build_attention_for_mode,
    build_placement_record,
    get_placement_config,
    get_shifts,
)
from src.utils.model_name_mapping import get_full_name

SAVE_INTERVAL = 64


def _count_existing(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path) as f:
        return sum(1 for _ in f)


def _run_one_file(
    *,
    examples: List[Dict],
    output_path: Path,
    num_hops: int,
    gold_config,
    label: str,
    mode: str,
    full_model: str,
    api_url: str,
    prompt_id: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    enable_thinking: bool,
    num_threads: int,
    force: bool,
) -> int:
    """Run one (config, mode) combination to completion. Returns records saved."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    existing = _count_existing(output_path)
    if existing >= len(examples) and not force:
        print(f"  ✓ Skipping {output_path.name} (already complete: {existing})")
        return existing

    if force and output_path.exists():
        output_path.unlink()
        existing = 0

    to_process = examples[existing:]
    print(
        f"  ▶ {output_path.name}: processing {len(to_process)} "
        f"(resuming from {existing}/{len(examples)})"
    )

    lock = threading.Lock()
    buffer: List[Dict] = []

    def flush() -> None:
        nonlocal buffer
        if not buffer:
            return
        with lock:
            with open(output_path, "a") as f:
                for rec in buffer:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        buffer = []

    def process_one(example: Dict) -> Optional[Dict]:
        try:
            documents, gold_indices = assemble_documents_placement(
                example, num_hops, gold_config
            )
            att_instr = build_attention_for_mode(mode, gold_indices, gold_config)

            prompt = build_musique_prompt(
                example["question"],
                documents,
                prompt_id=prompt_id,
                attention_instruction=att_instr,
            )

            response_content, reasoning_content = call_llm_api(
                prompt,
                api_url,
                full_model,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
            )

            merged = (
                reasoning_content + "\n" + response_content
                if enable_thinking
                else response_content
            )
            pred_dict = extract_answer_from_response(merged)

            return build_placement_record(
                example=example,
                model=full_model,
                temperature=temperature,
                top_p=top_p,
                prompt_id=prompt_id,
                enable_thinking=enable_thinking,
                documents=documents,
                gold_indices=gold_indices,
                num_gold_docs=len(example["gold_docs"]),
                num_distractor_docs=len(example["distractor_docs"]),
                response_content=response_content,
                reasoning_content=reasoning_content,
                pred_dict=pred_dict,
                config=label,
                mode=mode,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"    ⚠️  error on question_id={example.get('question_id', '?')}: {exc}")
            return None

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        futures = [pool.submit(process_one, ex) for ex in to_process]
        for fut in tqdm(as_completed(futures), total=len(futures), leave=False):
            result = fut.result()
            if result is not None:
                buffer.append(result)
                if len(buffer) >= SAVE_INTERVAL:
                    flush()
    flush()

    return _count_existing(output_path)


def run(args: argparse.Namespace) -> None:
    examples = load_bank(Path(args.bank_file), num_samples=args.num_samples)
    print(
        f"Loaded {len(examples)} examples from {args.bank_file} "
        f"(num_hops={args.num_hops}, config={args.config_name})"
    )

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    full_model = get_full_name(args.model)
    print(f"Model: {full_model}")

    for shift in get_shifts(args.config_name, args.num_hops):
        label, gold_config = get_placement_config(
            args.config_name, args.num_hops, shift
        )
        if not label:
            print(f"  ⚠️  unknown config '{args.config_name}' for num_hops={args.num_hops}, skipping")
            continue

        for mode in modes:
            filename = f"{args.num_hops}hop_golds_{label}_{mode}.jsonl"
            output_path = Path(args.output_dir) / filename
            _run_one_file(
                examples=examples,
                output_path=output_path,
                num_hops=args.num_hops,
                gold_config=gold_config,
                label=label,
                mode=mode,
                full_model=full_model,
                api_url=args.api_url,
                prompt_id=args.prompt_id,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                enable_thinking=args.enable_thinking,
                num_threads=args.num_threads,
                force=args.force,
            )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MuSiQue 3/4-hop placement inference (unified entity CLI)."
    )
    parser.add_argument("--bank-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", required=True, help="Short or full HF model name")
    parser.add_argument("--api-url", default="http://localhost:8000/v1")
    parser.add_argument("--num-hops", type=int, required=True, choices=[3, 4])
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--modes", default="na,matched,unmatched")
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--prompt-id", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=3000)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="Overwrite existing files")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())

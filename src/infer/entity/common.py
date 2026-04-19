"""Shared logic for entity-based QA inference (MuSiQue, 2WikiMultiHopQA).

This module centralizes what was previously duplicated across
run_musique_spread.py, run_musique_cross.py, local_musique_*.py, and
the run_musique_*ablation*.py scripts.

Design notes:
- Uses src/evaluate/metrics.py instead of baseline/MoreDocsSameLen.
- Pure functions where possible so they can be unit-tested without a GPU.
- Document assembly and answer extraction have NO network dependencies.
- The LLM call is dependency-injected via `llm_fn` so tests can use a fake.
"""
import copy
import json
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests

from src.evaluate.metrics import compute_exact, compute_f1, normalize_answer

# Type alias: an llm_fn takes a prompt and returns (response_content, reasoning_content).
LLMFn = Callable[[str], Tuple[str, str]]

# ---------------------------------------------------------------------------
# Bucket layout (18-doc context: 3 buckets of 6)
# ---------------------------------------------------------------------------

BUCKET_CONFIG: Dict[str, Dict[str, Any]] = {
    "beginning": {"label": "b", "base": 0, "slots": list(range(0, 6))},
    "midsection": {"label": "m", "base": 6, "slots": list(range(6, 12))},
    "tail": {"label": "t", "base": 12, "slots": list(range(12, 18))},
}

BUCKET_PAIRS: List[Tuple[str, str]] = [
    ("beginning", "midsection"),
    ("beginning", "tail"),
    ("midsection", "tail"),
]


# ---------------------------------------------------------------------------
# Document assembly
# ---------------------------------------------------------------------------

def _place_distractors(
    documents: List[Optional[Dict]],
    distractor_docs: List[Dict],
    template: Dict,
) -> None:
    """Fill empty slots in `documents` with distractors (mutates in place)."""
    distractor_iter = iter(distractor_docs)
    for slot_idx in range(template["num_slots"]):
        if documents[slot_idx] is not None:
            continue
        try:
            doc = next(distractor_iter)
        except StopIteration:
            raise ValueError("Not enough distractor documents")
        doc["isgold"] = False
        doc["hasanswer"] = False
        doc["original_retrieval_index"] = slot_idx
        slot_meta = next(s for s in template["slots"] if s["slot_idx"] == slot_idx)
        doc["random_word_index"] = slot_meta["bucket"]
        documents[slot_idx] = doc


def _place_golds(
    documents: List[Optional[Dict]],
    gold_docs: List[Dict],
    gold_positions: List[int],
    template: Dict,
) -> None:
    """Insert gold documents at the specified positions (mutates in place)."""
    for i, pos in enumerate(gold_positions):
        doc = gold_docs[i]
        doc["isgold"] = True
        doc["hasanswer"] = True
        doc["original_retrieval_index"] = pos
        slot_meta = next(s for s in template["slots"] if s["slot_idx"] == pos)
        doc["random_word_index"] = slot_meta["bucket"]
        documents[pos] = doc


def assemble_documents_spread(
    entry: Dict, bucket_name: str, distance: int
) -> Tuple[List[Dict], List[int]]:
    """Place two gold documents in the same bucket at the given distance.

    Args:
        entry: Bank entry with `gold_docs`, `distractor_docs`, `context_template`.
        bucket_name: "beginning", "midsection", or "tail".
        distance: Separation between the two gold docs (1..5).

    Returns:
        (documents, gold_positions) — a length-18 list of docs and the 2 gold indices.
    """
    template = entry["context_template"]
    bucket_slots = BUCKET_CONFIG[bucket_name]["slots"]

    if distance > len(bucket_slots) - 1:
        raise ValueError(
            f"Distance {distance} too large for bucket {bucket_name} "
            f"with {len(bucket_slots)} slots"
        )

    gold_positions = [bucket_slots[0], bucket_slots[distance]]
    documents: List[Optional[Dict]] = [None] * template["num_slots"]

    gold_docs = [copy.deepcopy(doc) for doc in entry["gold_docs"]]
    _place_golds(documents, gold_docs, gold_positions, template)

    distractor_docs = [copy.deepcopy(doc) for doc in entry["distractor_docs"]]
    _place_distractors(documents, distractor_docs, template)

    return documents, gold_positions


def assemble_documents_cross(
    entry: Dict, bucket_pair: Tuple[str, str], local_index: int
) -> Tuple[List[Dict], List[int]]:
    """Place two gold documents at the same local index in two different buckets.

    Args:
        entry: Bank entry with `gold_docs`, `distractor_docs`, `context_template`.
        bucket_pair: e.g. ("beginning", "midsection").
        local_index: Position within each bucket (0..5).

    Returns:
        (documents, gold_positions) — a length-18 list of docs and the 2 gold indices.
    """
    template = entry["context_template"]
    bucket1_slots = BUCKET_CONFIG[bucket_pair[0]]["slots"]
    bucket2_slots = BUCKET_CONFIG[bucket_pair[1]]["slots"]

    if local_index >= len(bucket1_slots) or local_index >= len(bucket2_slots):
        raise ValueError(f"Local index {local_index} too large for bucket pair")

    gold_positions = [bucket1_slots[local_index], bucket2_slots[local_index]]
    documents: List[Optional[Dict]] = [None] * template["num_slots"]

    gold_docs = [copy.deepcopy(doc) for doc in entry["gold_docs"]]
    _place_golds(documents, gold_docs, gold_positions, template)

    distractor_docs = [copy.deepcopy(doc) for doc in entry["distractor_docs"]]
    _place_distractors(documents, distractor_docs, template)

    return documents, gold_positions


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def extract_answer_from_response(response_text: Any) -> Dict[str, Any]:
    """Parse the model response into {is_answerable, answer_content}.

    Handles the MuSiQue baseline JSON format with several fallback strategies:
        1. Strip chat template markers (`[/INST]`, `*Answer*:`, etc.)
        2. Extract JSON dict via regex, fix common escape issues, try json.loads
        3. Fall back to eval(), then to raw regex for the answer_content key
        4. Final fallback: return the cleaned text as-is with is_answerable=True
    """
    if response_text is None:
        response_text = ""
    if not isinstance(response_text, str):
        response_text = str(response_text)

    # Strip chat template / format markers
    cleaned = response_text
    if "[/INST]" in cleaned:
        cleaned = cleaned[cleaned.find("[/INST]") + len("[/INST]"):].strip()
    elif "So, the answer is:" in cleaned:
        idx = cleaned.rfind("So, the answer is:") + len("So, the answer is:")
        cleaned = cleaned[idx:].strip() or "No answer"
    elif "Aspect-based summary:" in cleaned:
        idx = cleaned.rfind("Aspect-based summary:") + len("Aspect-based summary:")
        cleaned = cleaned[idx:].strip()
    elif cleaned.rfind("*Answer*:") != -1:
        idx = cleaned.rfind("*Answer*:") + len("*Answer*:")
        cleaned = cleaned[idx:].strip()

    # Regex-extract the JSON dict
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match is None:
        return {"is_answerable": True, "answer_content": cleaned.strip()}

    str_dict = match.group(0)
    # Fix baseline escape-handling quirks
    str_dict = (
        str_dict.replace("'s", "\\'s")
        .replace("'t", "\\'t")
        .replace("s' ", "s\\' ")
        .replace("\\\\_", "_")
        .replace("\\_", "_")
    )

    # Try json.loads
    try:
        result = json.loads(str_dict)
        if isinstance(result, dict):
            return {
                "is_answerable": result.get("is_answerable", True),
                "answer_content": str(result.get("answer_content", "")).strip(),
            }
    except (json.JSONDecodeError, ValueError):
        pass

    # Try eval (baseline behavior — handles apostrophes better)
    try:
        result = eval(str_dict)  # noqa: S307 — baseline compat
        if isinstance(result, dict):
            return {
                "is_answerable": result.get("is_answerable", True),
                "answer_content": str(result.get("answer_content", "")).strip(),
            }
    except Exception:
        try:
            result = eval(str_dict.replace("}", "'}"))  # noqa: S307
            if isinstance(result, dict):
                return {
                    "is_answerable": result.get("is_answerable", True),
                    "answer_content": str(result.get("answer_content", "")).strip(),
                }
        except Exception:
            pass

    # Regex-extract the answer_content key alone
    answer_match = re.search(
        r'["\']answer_content["\']\s*:\s*["\']([^"\']*)["\']', str_dict
    )
    if answer_match:
        return {"is_answerable": True, "answer_content": answer_match.group(1).strip()}

    return {"is_answerable": True, "answer_content": cleaned.strip()}


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "musique.json"


def _load_prompt_templates() -> List[Dict[str, str]]:
    """Load the MuSiQue prompt templates from src/infer/prompts/musique.json.

    The JSON is byte-identical to the version that previously lived in
    baseline/MoreDocsSameLen/files/prompts/MusiQue.json — see
    tests/infer/test_prompts_extracted.py.
    """
    if not _PROMPT_PATH.exists():
        raise FileNotFoundError(f"Prompt file not found: {_PROMPT_PATH}")
    with open(_PROMPT_PATH) as f:
        return json.load(f)["prompts"]


def build_musique_prompt(
    question: str,
    documents: List[Dict],
    prompt_id: int = 0,
    attention_instruction: Optional[str] = None,
) -> str:
    """Build a MuSiQue-style prompt from a question and documents."""
    templates = _load_prompt_templates()
    template = templates[prompt_id % len(templates)]
    instructions = template["instructions"]
    output_format = template["output_format"]

    num_docs = len(documents)
    instructions = instructions.replace("20 documents", f"{num_docs} documents")
    instructions = instructions.replace("20 document", f"{num_docs} document")

    doc_texts = [
        f"Document {i}: {doc.get('title', '')}\n{doc.get('text', '')}"
        for i, doc in enumerate(documents, 1)
    ]
    documents_text = "\n\n".join(doc_texts)

    attention_text = f"\n{attention_instruction}\n" if attention_instruction else ""

    return (
        f"{instructions}{attention_text}\n\n"
        f"Question: {question}\n\n"
        f"Documents:\n{documents_text}\n\n"
        f"{output_format}\n\n"
        f'Please provide your answer in the following format:\n'
        f'{{"is_answerable": true/false, "answer_content": "your answer here"}}'
    )


# ---------------------------------------------------------------------------
# vLLM / OpenAI-compatible API call
# ---------------------------------------------------------------------------

def call_llm_api(
    prompt: str,
    api_base: str,
    model_name: str,
    *,
    temperature: float = 0.0,
    max_tokens: int = 3000,
    top_p: float = 1.0,
    top_k: int = -1,
    enable_thinking: bool = False,
    seed: Optional[int] = None,
    timeout: Optional[float] = 180.0,
    max_attempts: int = 10,
) -> Tuple[str, str]:
    """POST to an OpenAI-compatible chat completions endpoint.

    Returns (response_content, reasoning_content). reasoning_content is the
    model's chain-of-thought if the API returned one (Qwen3 thinking mode).

    Retries up to `max_attempts` times on network errors or non-200 responses.
    """
    url = f"{api_base.rstrip('/')}/chat/completions"

    # /no_think marker for Qwen3 non-thinking mode
    prompt_text = prompt if enable_thinking else f"/no_think\n{prompt}"

    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if top_k != -1:
        payload["top_k"] = top_k
    if seed is not None:
        payload["seed"] = seed
    if enable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": True}

    last_err: Optional[str] = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            message = data["choices"][0]["message"]
            content = message.get("content", "") or ""
            reasoning = message.get("reasoning_content", "") or ""
            return content, reasoning
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
            if attempt < max_attempts:
                print(f"  Attempt {attempt} failed: {last_err}")

    raise RuntimeError(f"LLM API failed after {max_attempts} attempts: {last_err}")


# ---------------------------------------------------------------------------
# Attention instructions and mode entries
# ---------------------------------------------------------------------------

BUCKET_ORDER: List[str] = ["beginning", "midsection", "tail"]

UNMATCHED_TARGETS: Dict[str, List[str]] = {
    "beginning": ["midsection", "tail"],
    "midsection": ["beginning", "tail"],
    "tail": ["beginning", "midsection"],
}


def build_attention_instruction(doc_positions: Sequence[int]) -> Optional[str]:
    """Generate the "Please pay special attention to Document X" instruction.

    Args:
        doc_positions: 0-based slot positions (the function converts to 1-based).

    Returns:
        A natural-language instruction, or None if no positions given.
    """
    if not doc_positions:
        return None
    doc_refs = [f"Document {pos + 1}" for pos in doc_positions]
    doc_list = doc_refs[0] if len(doc_refs) == 1 else " and ".join(doc_refs)
    return f"Please pay special attention to {doc_list} when answering the question."


def compute_spread_unmatched_positions(
    distance: int, target_bucket: str
) -> List[int]:
    """Mirror gold positions [0, distance] into another bucket for spread unmatched mode."""
    target_slots = BUCKET_CONFIG[target_bucket]["slots"]
    if distance >= len(target_slots):
        raise ValueError(
            f"Distance {distance} out of range for bucket '{target_bucket}'"
        )
    return [target_slots[0], target_slots[distance]]


def _determine_unused_bucket(pair: Tuple[str, str]) -> str:
    for bucket in BUCKET_ORDER:
        if bucket not in pair:
            return bucket
    raise ValueError(f"Cannot determine unused bucket for pair={pair}")


def build_cross_unmatched_variants(
    pair: Tuple[str, str],
    local_index: int,
    gold_positions: List[int],
    seed: int,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Return (unused_bucket, variants) for cross-bucket unmatched mode.

    Three variants are produced:
      - gold1 mirrored into the unused bucket
      - gold2 mirrored into the unused bucket
      - two random positions in the unused bucket (seeded by `seed`)
    """
    unused_bucket = _determine_unused_bucket(pair)
    target_slots = BUCKET_CONFIG[unused_bucket]["slots"]
    if local_index >= len(target_slots):
        raise ValueError(
            f"Local index {local_index} exceeds slots in bucket '{unused_bucket}'"
        )

    mirror_slot = target_slots[local_index]
    variants: List[Dict[str, Any]] = [
        {
            "label": f"unmatched_gold1_{unused_bucket}mirror",
            "positions": [gold_positions[0], mirror_slot],
        },
        {
            "label": f"unmatched_gold2_{unused_bucket}mirror",
            "positions": [gold_positions[1], mirror_slot],
        },
    ]

    rng_seed = seed + 1000 * BUCKET_ORDER.index(unused_bucket) + local_index
    rng = random.Random(rng_seed)
    if len(target_slots) < 2:
        raise ValueError(f"Bucket '{unused_bucket}' has too few slots for random unmatched")
    random_positions = rng.sample(target_slots, 2)
    variants.append(
        {
            "label": f"unmatched_random_{unused_bucket}_seed{rng_seed}",
            "positions": random_positions,
        }
    )

    return unused_bucket, variants


def get_spread_mode_entries(
    bucket_name: str, distance: int, modes: List[str]
) -> List[Dict[str, Any]]:
    """Build (mode, label, attention_positions) entries for one spread config."""
    entries: List[Dict[str, Any]] = []
    bucket_slots = BUCKET_CONFIG[bucket_name]["slots"]
    gold_positions = [bucket_slots[0], bucket_slots[0] + distance]

    for mode in modes:
        if mode == "na":
            entries.append({"mode": "na", "label": "na", "attention_positions": []})
        elif mode == "matched":
            entries.append(
                {
                    "mode": "matched",
                    "label": "matched",
                    "attention_positions": gold_positions,
                }
            )
        elif mode == "unmatched":
            for target_bucket in UNMATCHED_TARGETS[bucket_name]:
                target_label = BUCKET_CONFIG[target_bucket]["label"]
                positions = compute_spread_unmatched_positions(distance, target_bucket)
                entries.append(
                    {
                        "mode": "unmatched",
                        "label": f"unmatched{target_label}",
                        "attention_positions": positions,
                    }
                )
        else:
            raise ValueError(f"Unsupported mode '{mode}'")
    return entries


def get_cross_mode_entries(
    pair: Tuple[str, str],
    local_index: int,
    modes: List[str],
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build (mode, label, attention_positions) entries for one cross config."""
    entries: List[Dict[str, Any]] = []
    gold_positions = [
        BUCKET_CONFIG[pair[0]]["slots"][local_index],
        BUCKET_CONFIG[pair[1]]["slots"][local_index],
    ]

    for mode in modes:
        if mode == "na":
            entries.append({"mode": "na", "label": "na", "attention_positions": []})
        elif mode == "matched":
            entries.append(
                {
                    "mode": "matched",
                    "label": "matched",
                    "attention_positions": gold_positions,
                }
            )
        elif mode == "unmatched":
            _, variants = build_cross_unmatched_variants(
                pair, local_index, gold_positions, seed
            )
            for v in variants:
                entries.append(
                    {
                        "mode": "unmatched",
                        "label": v["label"],
                        "attention_positions": v["positions"],
                    }
                )
        else:
            raise ValueError(f"Unsupported mode '{mode}'")
    return entries


# ---------------------------------------------------------------------------
# Result record construction
# ---------------------------------------------------------------------------

def build_result_record(
    *,
    idx: int,
    question_id: str,
    question: str,
    model: str,
    temperature: float,
    top_p: float,
    prompt_id: int,
    enable_thinking: bool,
    mode: str,
    mode_variant: str,
    attention_positions: List[int],
    gold_positions: List[int],
    num_documents: int,
    num_gold_docs: int,
    num_distractor_docs: int,
    gold_distance: Optional[int],
    gold_answer: str,
    is_answerable_gt: bool,
    response_content: str,
    reasoning_content: str,
    pred_dict: Dict[str, Any],
    config_name: str,
    prompt: str,
) -> Dict[str, Any]:
    """Assemble the trimmed result record (no `ctxs`, no `metadata`).

    Computes `correct` via src/evaluate/metrics.compute_exact — the same
    function the evaluation pipeline uses.
    """
    model_answer = str(pred_dict.get("answer_content", "")).strip()
    gold_positions_1b = [p + 1 for p in gold_positions]

    return {
        "idx": idx,
        "question_id": question_id,
        "question": question,
        "model": model,
        "model_temperature": temperature,
        "model_top_p": top_p,
        "prompt_id": prompt_id,
        "enable_thinking": enable_thinking,
        "mode": mode,
        "mode_variant": mode_variant,
        "attention_positions": attention_positions,
        "num_documents": num_documents,
        "num_gold_docs": num_gold_docs,
        "num_distractor_docs": num_distractor_docs,
        "gold_positions": gold_positions,
        "gold_positions_1b": gold_positions_1b,
        "gold_distance": gold_distance,
        "gold_answer": gold_answer,
        "reasoning_content": reasoning_content,
        "response_content": response_content,
        "model_answer": model_answer,
        "is_answerable_pred": bool(pred_dict.get("is_answerable", True)),
        "is_answerable_gt": is_answerable_gt,
        "correct": bool(compute_exact(gold_answer, model_answer)),
        "config": config_name,
        "prompt": prompt,
    }


def build_ablation_record(
    *,
    idx: int,
    question_id: str,
    question: str,
    model: str,
    temperature: float,
    top_p: float,
    prompt_id: int,
    enable_thinking: bool,
    num_documents: int,
    num_gold_docs: int,
    gold_answer: str,
    is_answerable_gt: bool,
    response_content: str,
    reasoning_content: str,
    pred_dict: Dict[str, Any],
    experiment_type: str,
    prompt: str,
) -> Dict[str, Any]:
    """Assemble a record for gold_only or no_doc ablations.

    Schema is slimmer than spread/cross (no bucket/distance fields,
    no attention positions).
    """
    model_answer = str(pred_dict.get("answer_content", "")).strip()
    return {
        "idx": idx,
        "question_id": question_id,
        "question": question,
        "model": model,
        "model_temperature": temperature,
        "model_top_p": top_p,
        "prompt_id": prompt_id,
        "enable_thinking": enable_thinking,
        "num_gold_docs": num_gold_docs,
        "num_documents": num_documents,
        "gold_answer": gold_answer,
        "reasoning_content": reasoning_content,
        "response_content": response_content,
        "model_answer": model_answer,
        "is_answerable_pred": bool(pred_dict.get("is_answerable", True)),
        "is_answerable_gt": is_answerable_gt,
        "correct": bool(compute_exact(gold_answer, model_answer)),
        "experiment_type": experiment_type,
        "prompt": prompt,
    }


# ---------------------------------------------------------------------------
# Ablation document selection helpers
# ---------------------------------------------------------------------------

def gold_only_docs(entry: Dict) -> Tuple[List[Dict], List[int]]:
    """Return (just the gold docs, [0, 1]) — used by gold_only ablation."""
    gold_docs = [copy.deepcopy(doc) for doc in entry["gold_docs"]]
    for i, doc in enumerate(gold_docs):
        doc["isgold"] = True
        doc["hasanswer"] = True
        doc["original_retrieval_index"] = i
    gold_positions = list(range(len(gold_docs)))
    return gold_docs, gold_positions


def no_docs(entry: Dict) -> Tuple[List[Dict], List[int]]:
    """Return ([], []) — used by no_doc ablation (question-only prompt)."""
    return [], []


# ---------------------------------------------------------------------------
# File-level experiment processor
# ---------------------------------------------------------------------------

SAVE_INTERVAL = 64


def load_bank(bank_file: Path, num_samples: Optional[int] = None) -> List[Dict]:
    """Read JSONL bank file, optionally truncating to `num_samples`."""
    examples: List[Dict] = []
    with open(bank_file) as f:
        for line in f:
            examples.append(json.loads(line))
            if num_samples and len(examples) >= num_samples:
                break
    return examples


def _count_existing_records(output_file: Path) -> int:
    if not output_file.exists():
        return 0
    with open(output_file) as f:
        return sum(1 for _ in f)


def _append_records(output_file: Path, records: List[Dict], lock: threading.Lock) -> None:
    with lock:
        with open(output_file, "a") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def process_experiment_file(
    *,
    examples: List[Dict],
    output_file: Path,
    assemble_fn: Callable[[Dict], Tuple[List[Dict], List[int]]],
    llm_fn: LLMFn,
    build_record: Callable[[int, Dict, List[Dict], List[int], str, str, Dict, str], Dict],
    attention_instruction: Optional[str],
    num_threads: int = 1,
    force_rewrite: bool = False,
    prompt_id: int = 0,
    use_baseline_prompt: bool = False,
) -> int:
    """Run inference for one (experiment-config, mode) combination.

    Args:
        examples: Bank entries for this file.
        output_file: Where to write JSONL.
        assemble_fn: Called as assemble_fn(example) -> (documents, gold_positions).
        llm_fn: Called as llm_fn(prompt) -> (response_content, reasoning_content).
        build_record: Called as build_record(idx, example, documents, gold_positions,
            response_content, reasoning_content, pred_dict, prompt) -> result record.
        attention_instruction: Attention-instruction text (or None).
        num_threads: Thread pool size for concurrent API calls.
        force_rewrite: If True, backup and overwrite the existing file.
        prompt_id: Index into MuSiQue.json prompt templates.
        use_baseline_prompt: If True, use the baseline-style prompt.

    Returns:
        Total number of records in the output file after running.
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Resume logic
    existing = _count_existing_records(output_file)
    if existing >= len(examples) and not force_rewrite:
        print(
            f"  ⚠️  Already complete: {existing}/{len(examples)} — skipping {output_file.name}"
        )
        return existing

    if force_rewrite and output_file.exists():
        backup = output_file.with_suffix(".jsonl.backup")
        if backup.exists():
            backup.unlink()
        output_file.rename(backup)
        print(f"  💾 Backed up existing file to {backup.name}")
        existing = 0

    to_process = examples[existing:]
    print(
        f"  Processing {len(to_process)} examples "
        f"(resuming from {existing}/{len(examples)})"
    )

    def work_one(idx: int, example: Dict) -> Dict:
        try:
            documents, gold_positions = assemble_fn(example)
            question = example["question"]
            if use_baseline_prompt:
                prompt = build_baseline_prompt(
                    question, documents, attention_instruction=attention_instruction
                )
            else:
                prompt = build_musique_prompt(
                    question,
                    documents,
                    prompt_id=prompt_id,
                    attention_instruction=attention_instruction,
                )
            response_content, reasoning_content = llm_fn(prompt)
            response_content = response_content or ""
            reasoning_content = reasoning_content or ""

            # Parse response, falling back to reasoning if necessary
            pred_dict: Dict[str, Any]
            if response_content.strip():
                try:
                    pred_dict = extract_answer_from_response(response_content)
                except Exception:
                    pred_dict = extract_answer_from_response(
                        reasoning_content + "\n" + response_content
                    )
            elif reasoning_content.strip():
                pred_dict = extract_answer_from_response(reasoning_content)
            else:
                pred_dict = {"is_answerable": True, "answer_content": ""}

            return build_record(
                idx, example, documents, gold_positions,
                response_content, reasoning_content, pred_dict, prompt,
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "idx": idx,
                "question_id": example.get("question_id", ""),
                "error": str(exc),
            }

    lock = threading.Lock()
    buffer: List[Dict] = []
    total_saved = existing

    def flush() -> None:
        nonlocal buffer, total_saved
        if not buffer:
            return
        _append_records(output_file, buffer, lock)
        total_saved += len(buffer)
        buffer = []

    if num_threads > 1:
        # Concurrent: maintain order by buffering results into a dict and draining sequentially
        results_dict: Dict[int, Dict] = {}
        next_idx = 0
        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            futures = {
                pool.submit(work_one, existing + i, ex): i
                for i, ex in enumerate(to_process)
            }
            for fut in as_completed(futures):
                local_i = futures[fut]
                results_dict[local_i] = fut.result()
                while next_idx in results_dict:
                    buffer.append(results_dict.pop(next_idx))
                    next_idx += 1
                    if len(buffer) >= SAVE_INTERVAL:
                        flush()
    else:
        for i, ex in enumerate(to_process):
            buffer.append(work_one(existing + i, ex))
            if len(buffer) >= SAVE_INTERVAL:
                flush()

    flush()
    return total_saved


# IMPORTANT: byte-identical to the literal in the OLD debug_musique_spread_cross.py.
# Trailing spaces are intentional — see test_baseline_prompt_byte_identical_to_old.
# Stored as a constant (not a triple-quoted literal in the function) so editors
# can't accidentally strip the trailing whitespace.
_BASELINE_INSTRUCTIONS = (
    "In this task, you are presented with a question and 18 documents that "
    "contain information related to the question. Your goal is to deduce your "
    "answer solely from the provided documents. You must not use any external "
    "data sources or prior knowledge. \n"
    "\n"
    "- Carefully read and analyze each document. \n"
    "- Identify relevant information to accurately answer the question. \n"
    "- Formulate a short, concise, and precise answer. \n"
    "- Exclude irrelevant details from your answer. \n"
    " \n"
    "Output format: \n"
    "Return your answer in the following JSON dictionary structure: \n"
    "- If the provided documents contain the answer: "
    '{ "is_answerable": true, "answer_content": "Your concise answer derived '
    'directly from the documents." } \n'
    "- If the provided documents do NOT contain sufficient information to "
    'answer the question: { "is_answerable": false } \n'
    "\n"
    "Important: \n"
    "- Ensure that your answer strictly adheres to the information in the "
    "provided documents. \n"
    "- Do not include speculation, external facts, or personal interpretations."
)


def build_baseline_prompt(
    question: str,
    documents: List[Dict],
    attention_instruction: Optional[str] = None,
) -> str:
    """Build the MuSiQue baseline-format prompt (byte-identical to the old version)."""
    instructions = _BASELINE_INSTRUCTIONS

    if attention_instruction:
        instructions = f"{instructions}\n\n{attention_instruction}"

    doc_strings = "\n".join(
        f"Document {j}: (Title: {doc.get('title', '')}) ```{doc.get('text', '')}```"
        for j, doc in enumerate(documents, start=1)
    )

    return (
        f"*Instructions*: {instructions}\n\n"
        f"*Question*: {question}\n"
        f"*The documents*:\n{doc_strings}\n"
    )

from __future__ import annotations

"""Helpers for locating NeoQA document spans and answer tokens in prompts."""

import re
from dataclasses import dataclass
from typing import Iterable, List, Tuple

from transformers import PreTrainedTokenizerBase


@dataclass
class ContextSpans:
    """Token-level regions used when pooling attention.

    Each attribute stores an inclusive start / exclusive end index in the tokenized
    prompt so downstream code can slice the attention vector for that span.
    """

    doc_token_spans: List[Tuple[int, int]]
    answer_token_idx: int
    task_token_span: Tuple[int, int]
    attention_token_span: Tuple[int, int]
    question_token_span: Tuple[int, int]
    answer_options_token_span: Tuple[int, int]


ANSWER_FORMAT_MARKER = "Please provide your answer in the following format:"
ATTENTION_SENTENCE_PREFIX = "Please pay special attention to"
IS_ANSWERABLE_PHRASE = "is_answerable"
MUSIQUE_DOC_PATTERN = re.compile(r"Document\s+(\d+)\s*:", re.IGNORECASE)
DOCUMENT_HEADER_PATTERN = re.compile(r"Document\s*(?:\[(\d+)\]|(\d+))", re.IGNORECASE)
QUESTION_LABEL = "Question:"
DOCUMENTS_LABEL = "Documents:"


def _trim_span(text: str, start: int, end: int) -> Tuple[int, int]:
    """Trim whitespace from a character span while keeping indices aligned."""
    start = max(0, min(len(text), start))
    end = max(start, min(len(text), end))
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _looks_like_musique_prompt(prompt: str) -> bool:
    """Heuristic check for MuSiQue-style prompts."""
    return (
        _find_ignore_case(prompt, DOCUMENTS_LABEL) != -1
        and _find_ignore_case(prompt, ANSWER_FORMAT_MARKER) != -1
        and re.search(r"Document\s+1\s*:", prompt) is not None
    )


def _split_musique_sections(prompt: str, num_docs: int):
    """Locate key regions inside a MuSiQue prompt."""
    question_idx = _find_ignore_case(prompt, QUESTION_LABEL)
    documents_idx = _find_ignore_case(prompt, DOCUMENTS_LABEL)
    answer_marker_idx = _find_ignore_case(prompt, ANSWER_FORMAT_MARKER)

    if question_idx == -1 or documents_idx == -1:
        raise ValueError("Unable to locate question/documents markers in prompt.")

    if answer_marker_idx == -1:
        answer_marker_idx = len(prompt)

    raw_task_span = (0, question_idx)
    # Do NOT strip leading whitespace here: BPE tokenizers (e.g. Qwen) glue the
    # space after "Question:" onto the following word (" Which" is one token),
    # so stripping the space would push the span past the first content token
    # and truncate the first word of the question.
    q_start = question_idx + len(QUESTION_LABEL)
    q_end = documents_idx
    q_start = max(0, min(len(prompt), q_start))
    q_end = max(q_start, min(len(prompt), q_end))
    while q_end > q_start and prompt[q_end - 1].isspace():
        q_end -= 1
    question_span = (q_start, q_end)

    docs_header_end = prompt.find("\n", documents_idx)
    if docs_header_end == -1:
        docs_header_end = documents_idx + len(DOCUMENTS_LABEL)
    documents_content_start = min(len(prompt), docs_header_end + 1)

    lower_prompt = prompt.lower()
    output_marker_idx = lower_prompt.find(IS_ANSWERABLE_PHRASE, documents_content_start)
    if output_marker_idx == -1:
        output_marker_idx = answer_marker_idx
    output_line_start = prompt.rfind("\n", documents_content_start, output_marker_idx)
    if output_line_start == -1:
        output_line_start = output_marker_idx
    else:
        output_line_start += 1

    documents_end = max(documents_content_start, output_line_start - 2)
    documents_span = _trim_span(prompt, documents_content_start, documents_end)

    doc_char_spans = _build_musique_doc_char_spans(prompt, documents_span[0], documents_span[1], num_docs)
    answer_span = _trim_span(prompt, output_line_start, len(prompt))

    task_block = prompt[raw_task_span[0]:raw_task_span[1]]
    attn_rel_idx = _find_ignore_case(task_block, ATTENTION_SENTENCE_PREFIX)
    if attn_rel_idx != -1:
        attention_span = _trim_span(
            prompt,
            raw_task_span[0] + attn_rel_idx,
            raw_task_span[1],
        )
        task_span = _trim_span(prompt, raw_task_span[0], raw_task_span[0] + attn_rel_idx)
    else:
        attention_span = (raw_task_span[1], raw_task_span[1])
        task_span = _trim_span(prompt, raw_task_span[0], raw_task_span[1])

    return {
        "task_span": task_span,
        "attention_span": attention_span,
        "question_span": question_span,
        "documents_span": documents_span,
        "answer_span": answer_span,
        "doc_char_spans": doc_char_spans,
    }


def _build_musique_doc_char_spans(
    prompt: str,
    doc_start: int,
    doc_end: int,
    num_docs: int,
) -> List[Tuple[int, int]]:
    """Return character spans for each `Document {i}:` block."""
    if doc_start >= doc_end:
        return []
    documents_block = prompt[doc_start:doc_end]
    matches = list(MUSIQUE_DOC_PATTERN.finditer(documents_block))
    if not matches:
        return []

    spans: List[Tuple[int, int]] = []
    total_matches = len(matches)
    for idx, match in enumerate(matches):
        start = doc_start + match.start()
        if idx + 1 < total_matches:
            end = doc_start + matches[idx + 1].start()
        else:
            end = doc_end
        spans.append(_trim_span(prompt, start, end))

    # If the prompt contains fewer doc headers than expected (rare),
    # keep the collected spans without enforcing the count so downstream
    # code can still operate on whatever regions were detected.
    return spans


def extract_musique_context_spans(
    prompt: str,
    tokenizer: PreTrainedTokenizerBase,
    num_docs: int,
) -> ContextSpans:
    """Specialized span extraction for MuSiQue prompts."""
    sections = _split_musique_sections(prompt, num_docs)
    doc_token_spans = char_to_token_spans(prompt, sections["doc_char_spans"], tokenizer)
    task_token_span, attention_token_span, question_token_span, answer_token_span = char_to_token_spans(
        prompt,
        [
            sections["task_span"],
            sections["attention_span"],
            sections["question_span"],
            sections["answer_span"],
        ],
        tokenizer,
    )

    tokens = tokenizer.convert_ids_to_tokens(
        tokenizer(prompt, add_special_tokens=False, return_tensors=None)["input_ids"]
    )
    answer_token_idx = find_answer_digit_token_idx(tokens)

    return ContextSpans(
        doc_token_spans=doc_token_spans,
        answer_token_idx=answer_token_idx,
        task_token_span=task_token_span,
        attention_token_span=attention_token_span,
        question_token_span=question_token_span,
        answer_options_token_span=answer_token_span,
    )


def find_answer_digit_token_idx(tokens: List[str]) -> int:
    """Locate the token index of the first digit after the *last* ``Answer`` token.

    The prompts can contain multiple occurrences of the word "Answer" (e.g. in the
    task description and the final response instruction). We want the index that
    corresponds to the final answer directive so that the attention from the last
    token aligns with the predicted option number.
    """
    # Track every occurrence of "answer" so we can locate the final directive.
    answer_indices = [i for i, tok in enumerate(tokens) if "answer" in tok.lower()]
    if answer_indices:
        answer_idx = answer_indices[-1]
    else:
        answer_idx = None
        # Fall back to the last numeric token if "answer" never appears.
        for i in range(len(tokens) - 1, -1, -1):
            if tokens[i].strip().isdigit():
                answer_idx = max(0, i - 1)
                break
    start = (answer_idx or 0) + 1
    for j in range(start, len(tokens)):
        # Stop as soon as we see a token that contains any digit.
        s = tokens[j].strip()
        if any(ch.isdigit() for ch in s):
            return j
    return len(tokens) - 1


def locate_document_char_spans(prompt: str, num_docs: int = 18) -> List[Tuple[int, int]]:
    """Return character boundaries for each document section in the prompt.
    
    Supports both legacy ``Document [i]``/``Document i:`` headers and the newer
    MuSiQue-style prompts that wrap each document in ``<article>...</article>``
    blocks.
    """
    doc_pattern = re.compile(
        r"^[ \t]*Document\s*(?:\[(\d+)\]|(\d+))(?:\s*[:.\-\)])?",
        re.IGNORECASE | re.MULTILINE,
    )
    matches = list(doc_pattern.finditer(prompt))
    doc_starts = {}
    for m in matches:
        target_id = m.group(1) or m.group(2)
        if not target_id:
            continue
        try:
            doc_id = int(target_id)
        except ValueError:
            continue
        if 1 <= doc_id <= num_docs and doc_id not in doc_starts:
            doc_starts[doc_id] = m.start()
    char_spans: List[Tuple[int, int]] = []
    for i in range(1, num_docs + 1):
        start = doc_starts.get(i)
        if start is None:
            char_spans.append((0, 0))
            continue
        next_candidates = [doc_starts[j] for j in range(i + 1, num_docs + 1) if j in doc_starts]
        if not next_candidates:
            tail_markers = []
            rel_answer = _find_ignore_case(prompt[start:], "Answer options:")
            if rel_answer != -1:
                tail_markers.append(start + rel_answer)
            rel_choice = prompt.find("\n[1]", start)
            if rel_choice != -1:
                tail_markers.append(rel_choice)
            rel_question = prompt.find("?", start)
            if rel_question != -1:
                tail_markers.append(rel_question + 1)
            rel_instruction = _find_ignore_case(prompt[start:], "Instructions:")
            if rel_instruction != -1:
                tail_markers.append(start + rel_instruction)
            rel_select = _find_ignore_case(prompt[start:], "Select the answer option")
            if rel_select != -1:
                tail_markers.append(start + rel_select)
            tail_markers.append(len(prompt))
            end = min(m for m in tail_markers if m >= start)
        else:
            end = min(next_candidates)
        char_spans.append((start, end))
    
    if any(end > start for start, end in char_spans):
        return char_spans
    
    # Fallback: MuSiQue-style <article> blocks
    article_pattern = re.compile(r"<article>.*?</article>", re.IGNORECASE | re.DOTALL)
    article_matches = list(article_pattern.finditer(prompt))
    if article_matches:
        fallback_spans: List[Tuple[int, int]] = []
        for i in range(num_docs):
            if i < len(article_matches):
                match = article_matches[i]
                fallback_spans.append((match.start(), match.end()))
            else:
                fallback_spans.append((0, 0))
        return fallback_spans
    
    return char_spans


def char_to_token_spans(
    prompt: str,
    char_spans: List[Tuple[int, int]],
    tokenizer: PreTrainedTokenizerBase,
) -> List[Tuple[int, int]]:
    """Convert character spans to token spans by tokenizing progressive slices.

    Strategy: tokenize text up to each boundary and count tokens to derive indices.
    """
    token_spans: List[Tuple[int, int]] = []
    # Pre-tokenize the full prompt for cross-check
    full_ids = tokenizer(prompt, add_special_tokens=False, return_tensors=None)["input_ids"]
    # Build cumulative boundaries
    boundaries = sorted(set([0] + [s for s, _ in char_spans] + [e for _, e in char_spans] + [len(prompt)]))
    char_to_tok = {}
    for b in boundaries:
        # Tokenize the prefix once per boundary to translate chars→tokens.
        prefix = prompt[:b]
        ids = tokenizer(prefix, add_special_tokens=False, return_tensors=None)["input_ids"]
        char_to_tok[b] = len(ids)
    for s, e in char_spans:
        token_spans.append((char_to_tok.get(s, 0), char_to_tok.get(e, len(full_ids))))
    return token_spans


def _find_ignore_case(text: str, pattern: str) -> int:
    """Case-insensitive ``str.find`` helper returning ``-1`` when absent."""
    return text.lower().find(pattern.lower())


def locate_instruction_char_spans(prompt: str, doc_char_spans: List[Tuple[int, int]]) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    """Return spans for task instructions, attention hints, question, and answer options.

    The span boundaries are anchored to the document section to avoid false matches in
    the introductory text. Answer options are detected either via an explicit header
    or by the first ``[1]`` option marker.
    """
    doc_start = doc_char_spans[0][0] if doc_char_spans else len(prompt)
    doc_end = doc_char_spans[-1][1] if doc_char_spans else len(prompt)

    select_idx = _find_ignore_case(prompt, "Select the answer option")
    attn_idx = prompt.lower().find("the answer is in", 0, doc_start)
    if attn_idx == -1:
        task_span = (0, doc_start)
        attention_span = (doc_start, doc_start)
    else:
        task_span = (0, attn_idx)
        attention_span = (attn_idx, doc_start)
    if select_idx != -1 and select_idx < task_span[1]:
        task_span = (0, select_idx)

    answer_label_idx = _find_ignore_case(prompt, "Answer options:")
    first_choice_idx = prompt.find("\n[1]", doc_end)
    options_start_candidates = [idx for idx in [answer_label_idx, first_choice_idx] if idx != -1]
    options_start = min(options_start_candidates) if options_start_candidates else len(prompt)

    question_start = doc_end
    question_end = options_start if options_start is not None else len(prompt)
    global_question_idx = _find_ignore_case(prompt, "Question:")
    if global_question_idx != -1 and (options_start is None or global_question_idx < options_start):
        question_start = global_question_idx + len("Question:")
        question_end = options_start if options_start is not None else len(prompt)
    else:
        if options_start is not None:
            q_end = prompt.rfind("?", doc_end, options_start)
            if q_end != -1:
                question_end = q_end + 1
                q_line = prompt.rfind("\n", doc_end, q_end)
                question_start = q_line + 1 if q_line != -1 else doc_end
        window = prompt[:question_end]
        sep = window.rfind("\n\n", doc_end, question_end)
        if sep != -1 and sep + 2 < question_end:
            question_start = max(question_start, sep + 2)
    if question_start > question_end:
        question_start = question_end
    question_span = (question_start, question_end)
    if doc_char_spans and question_start > doc_char_spans[-1][0]:
        last_start, last_end = doc_char_spans[-1]
        doc_char_spans[-1] = (last_start, min(question_start, last_end))

    instructions_idx = _find_ignore_case(prompt, "Instructions:")
    if instructions_idx == -1:
        instructions_idx = len(prompt)
    answer_options_start = options_start
    # Extend to include instructions and final directive - capture everything after options
    # The answer_options span should include all text from options through the final directive
    # We'll extend it to the end of the prompt (the answer token will be handled separately)
    answer_options_end = len(prompt)
    if answer_options_start > answer_options_end:
        answer_options_start = answer_options_end
    answer_options_span = (answer_options_start, answer_options_end)

    return task_span, attention_span, question_span, answer_options_span


def extract_context_spans(
    prompt: str,
    tokenizer: PreTrainedTokenizerBase,
    num_docs: int = 18,
) -> ContextSpans:
    """Convert all relevant prompt regions into token spans for attention pooling."""
    if _looks_like_musique_prompt(prompt):
        return extract_musique_context_spans(prompt, tokenizer, num_docs=num_docs)
    char_spans = locate_document_char_spans(prompt, num_docs=num_docs)
    task_char_span, attention_char_span, question_char_span, answer_options_char_span = locate_instruction_char_spans(prompt, char_spans)
    doc_token_spans = char_to_token_spans(prompt, char_spans, tokenizer)
    task_token_span, attention_token_span, question_token_span, answer_options_token_span = char_to_token_spans(
        prompt,
        [task_char_span, attention_char_span, question_char_span, answer_options_char_span],
        tokenizer,
    )
    tokens = tokenizer.convert_ids_to_tokens(
        tokenizer(prompt, add_special_tokens=False, return_tensors=None)["input_ids"]
    )
    answer_token_idx = find_answer_digit_token_idx(tokens)
    return ContextSpans(
        doc_token_spans=doc_token_spans,
        answer_token_idx=answer_token_idx,
        task_token_span=task_token_span,
        attention_token_span=attention_token_span,
        question_token_span=question_token_span,
        answer_options_token_span=answer_options_token_span,
    )


def detect_document_count(prompt: str, num_docs: int = 0) -> int:
    """Estimate how many document blocks appear inside the prompt."""
    matches = DOCUMENT_HEADER_PATTERN.findall(prompt)
    if not matches:
        return num_docs
    doc_ids = []
    for bracketed, plain in matches:
        candidate = bracketed or plain
        try:
            doc_ids.append(int(candidate))
        except (TypeError, ValueError):
            continue
    if not doc_ids:
        return num_docs
    return max(max(doc_ids), num_docs)


def to_one_based_doc_indices(indices):
    """Convert iterable of zero-based doc indices to one-based equivalents."""
    if indices is None:
        return []
    result = []
    for idx in indices:
        try:
            result.append(int(idx) + 1)
        except (TypeError, ValueError):
            continue
    return result


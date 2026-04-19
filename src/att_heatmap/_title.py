"""Shared title-formatting helpers for attention heatmap plots.

Produces short caption-style titles like:
    "Layer attention (Matched), NeoQA, n=100"
    "Layer attention difference (Matched vs NA), NeoQA, n=100"
    "Top-5 spans, NeoQA, n=100"
"""
from typing import Optional


def mode_display(mode: str) -> str:
    """Display-cased mode name: 'matched' -> 'Matched', 'na' -> 'NA'."""
    if not mode:
        return ""
    if mode.lower() == "na":
        return "NA"
    return mode.capitalize()


def single_mode_tag(mode: str) -> str:
    """Parenthesized single-mode tag, e.g. '(Matched)' or '(NA)'."""
    return f"({mode_display(mode)})" if mode else ""


def diff_mode_tag(ref: str, compare: str) -> str:
    """Parenthesized diff-mode tag, e.g. '(Matched vs NA)'."""
    return f"({mode_display(ref)} vs {mode_display(compare)})"


def build_title(
    base: str,
    mode_tag: str = "",
    dataset: str = "",
    n: Optional[int] = None,
) -> str:
    """Assemble a short caption-style title.

    Examples:
        build_title("Layer attention", "(Matched)", "NeoQA", 100)
            -> "Layer attention (Matched), NeoQA, n=100"
        build_title("Top-5 spans", "", "NeoQA", 100)
            -> "Top-5 spans, NeoQA, n=100"
    """
    head = f"{base} {mode_tag}" if mode_tag else base
    tail = []
    if dataset:
        tail.append(dataset)
    if n is not None:
        tail.append(f"n={n}")
    return f"{head}, {', '.join(tail)}" if tail else head

#!/usr/bin/env python3
"""
Compare top-K span attention percentages across modes (matched/na/unmatched).

This script reads layer_span_mean_{mode}.npy matrices produced by
extract_attention_data.py and visualizes the per-span attention share as
grouped bar charts so we can quickly see which spans gain or lose attention.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

try:
    from ._title import build_title
except ImportError:
    from _title import build_title


def build_span_labels(num_docs: int) -> List[str]:
    return [
        "task_instruction",
        "attention_instruction",
        "question",
        "answer_instruction",
        *[f"Document {i+1}" for i in range(num_docs)],
    ]


def format_span_label(idx: int, label: str, doc_offset: int, gold_docs: set[int]) -> str:
    if idx >= doc_offset:
        doc_idx = idx - doc_offset
        pretty = f"Document {doc_idx + 1}"
        if doc_idx in gold_docs:
            return f"{pretty}*"
        return pretty
    return label


def load_span_percentages(path: Path) -> np.ndarray:
    data = np.load(path)
    span_totals = data.mean(axis=0)
    total_mass = float(span_totals.sum())
    if total_mass == 0:
        return np.zeros_like(span_totals)
    return (span_totals / total_mass) * 100.0


def main():
    parser = argparse.ArgumentParser(description="Plot grouped bar charts for span attention percentages")
    parser.add_argument("--data-dir", required=True, help="Directory containing layer_span_mean_*.npy")
    parser.add_argument("--out-path", help="Output image path (default: span_bar_comparison.png inside data dir)")
    parser.add_argument("--modes", default="matched,na,unmatched", help="Comma-separated list of modes to compare")
    parser.add_argument("--topk", type=int, default=5, help="Number of top spans to display")
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    out_path = Path(args.out_path) if args.out_path else data_dir / "span_bar_comparison.png"
    
    metadata_path = data_dir / "attention_metadata.json"
    if not metadata_path.exists():
        print(f"Error: {metadata_path} not found")
        return
    
    with open(metadata_path) as f:
        metadata = json.load(f)
    
    comparison_label = metadata.get("comparison_label") or ""
    dataset = metadata.get("dataset") or ""
    doc_offset = metadata.get("doc_offset", 4)
    num_docs = metadata.get("num_documents", 18)
    gold_docs = set(metadata.get("gold_positions", []))
    num_examples: Dict[str, int] = {
        mode: int(count) for mode, count in metadata.get("num_examples", {}).items()
    }
    
    span_labels = build_span_labels(num_docs)
    requested_modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    
    span_percentages: Dict[str, np.ndarray] = {}
    active_modes: List[str] = []
    for mode in requested_modes:
        mean_path = data_dir / f"layer_span_mean_{mode}.npy"
        if not mean_path.exists():
            print(f"Warning: {mean_path} missing; skipping mode '{mode}'")
            continue
        span_percentages[mode] = load_span_percentages(mean_path)
        active_modes.append(mode)
    
    if not active_modes:
        print("Error: no span data found for requested modes")
        return
    
    reference_mode = "matched" if "matched" in span_percentages else active_modes[0]
    ref_percentages = span_percentages[reference_mode]
    sorted_indices = np.argsort(-ref_percentages)
    top_indices = sorted_indices[: args.topk]
    top_indices = sorted(top_indices, key=lambda idx: ref_percentages[idx], reverse=True)
    
    x = np.arange(len(top_indices))
    width = 0.8 / len(active_modes)
    plt.figure(figsize=(max(6, len(top_indices) * 1.4), 5))
    
    for idx, mode in enumerate(active_modes):
        mode_values = span_percentages[mode][top_indices]
        offset = (idx - (len(active_modes) - 1) / 2) * width
        label_suffix = f"{mode}"
        if mode in num_examples:
            label_suffix += f" (n={num_examples[mode]})"
        bars = plt.bar(x + offset, mode_values, width=width, label=label_suffix)
        for bar in bars:
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.5,
                f"{height:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    
    xtick_labels = [
        format_span_label(i, span_labels[i], doc_offset, gold_docs) for i in top_indices
    ]
    plt.xticks(x, xtick_labels, rotation=30, ha="right")
    plt.ylabel("attention share (%)")
    active_counts = [num_examples[m] for m in active_modes if m in num_examples]
    n_for_title = max(active_counts) if active_counts else None
    plt.title(build_title(f"Top-{len(top_indices)} spans", "", dataset, n_for_title))
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()


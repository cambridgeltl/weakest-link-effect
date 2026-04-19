#!/usr/bin/env python3
"""
Generate Gold Focus Curves from saved attention data.

This script reads layer_span_mean_*.npy and layer_span_se_*.npy files
and generates gold focus curves showing attention to gold documents across layers.
"""

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

try:
    from ._title import build_title, single_mode_tag
except ImportError:
    from _title import build_title, single_mode_tag


def compute_group_curve(
    layer_span_mean: np.ndarray,
    layer_span_se: np.ndarray,
    doc_offset: int,
    doc_indices: tuple,
):
    if not doc_indices:
        return None, None
    cols = [doc_offset + idx for idx in doc_indices]
    group_mean = layer_span_mean[:, cols].mean(axis=1)
    if layer_span_se is not None:
        group_var = (layer_span_se[:, cols] ** 2).sum(axis=1) / (len(doc_indices) ** 2)
        group_ci = 1.96 * np.sqrt(group_var)
    else:
        group_ci = None
    return group_mean, group_ci


def plot_attention_groups(
    curves,
    out_path: Path,
    title: str,
    sample_count: int | None = None,
):
    if not curves:
        return
    layers = curves[0][1].shape[0]
    x = np.arange(layers)
    plt.figure(figsize=(10, 3))
    for label, mean_curve, ci_curve, color in curves:
        plt.plot(x, mean_curve, label=label, color=color)
        if ci_curve is not None:
            plt.fill_between(
                x,
                mean_curve - ci_curve,
                mean_curve + ci_curve,
                color=color,
                alpha=0.2,
            )
    plt.xlabel("layer")
    plt.ylabel("attention mass")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate gold focus curves from saved attention data")
    parser.add_argument("--data-dir", required=True, help="Directory containing layer_span_mean_*.npy files")
    parser.add_argument("--out-dir", help="Output directory (defaults to data-dir)")
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else data_dir
    
    # Load metadata
    metadata_path = data_dir / "attention_metadata.json"
    if not metadata_path.exists():
        print(f"Error: {metadata_path} not found")
        return
    
    with open(metadata_path) as f:
        metadata = json.load(f)
    
    comparison_label = metadata.get("comparison_label") or ""
    dataset = metadata.get("dataset") or ""
    gold_docs = tuple(metadata.get("gold_positions", []))
    doc_offset = metadata.get("doc_offset", 4)
    num_docs = metadata.get("num_documents", 18)
    attention_positions = metadata.get("attention_positions", {})
    
    if not gold_docs or len(gold_docs) < 2:
        print("Error: Need at least 2 gold document positions")
        return
    
    num_examples = metadata.get("num_examples", {})
    modes = metadata.get("modes") or ["matched", "unmatched", "na"]
    distractor_docs = tuple(idx for idx in range(num_docs) if idx not in gold_docs)

    for mode in modes:
        mean_path = data_dir / f"layer_span_mean_{mode}.npy"
        se_path = data_dir / f"layer_span_se_{mode}.npy"
        if not (mean_path.exists() and se_path.exists()):
            continue
        mean = np.load(mean_path)
        se = np.load(se_path)
        curves = []
        gold_mean, gold_ci = compute_group_curve(mean, se, doc_offset, gold_docs)
        if gold_mean is not None:
            curves.append(("gold (avg)", gold_mean, gold_ci, "tab:blue"))
        distr_mean, distr_ci = compute_group_curve(mean, se, doc_offset, distractor_docs)
        if distr_mean is not None:
            curves.append(("distractors (avg)", distr_mean, distr_ci, "tab:orange"))
        attended = tuple(idx for idx in attention_positions.get(mode, []) if 0 <= idx < num_docs)
        if attended:
            att_mean, att_ci = compute_group_curve(mean, se, doc_offset, attended)
            if att_mean is not None:
                curves.append((f"attended ({mode})", att_mean, att_ci, "tab:red"))
        if not curves:
            continue
        plot_attention_groups(
            curves,
            out_dir / f"gold_focus_curve_{mode}.png",
            build_title("Gold vs distractor attention", single_mode_tag(mode), dataset, num_examples.get(mode)),
            sample_count=num_examples.get(mode),
        )
    
    print(f"\nGold focus curves saved to: {out_dir}")


if __name__ == "__main__":
    main()
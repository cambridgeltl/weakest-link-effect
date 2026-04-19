#!/usr/bin/env python3
"""
Generate Per-Head Attention Heatmaps (all spans + documents only).

This script generates per-mode visuals (matched / unmatched / na):
1. Full span heatmaps (task, attention, question, answer_options, docs)
2. Documents-only heatmaps with normalized attention share annotations
3. Optional matched-vs-other difference heatmaps
"""

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from pathlib import Path

try:
    from ._title import build_title, single_mode_tag, diff_mode_tag
except ImportError:
    from _title import build_title, single_mode_tag, diff_mode_tag


def compute_span_percentages(matrix: np.ndarray) -> np.ndarray:
    totals = matrix.sum(axis=1)
    grand_total = totals.sum()
    if grand_total <= 0:
        return np.zeros_like(totals)
    return (totals / grand_total) * 100


def plot_full_span_head_heatmap(
    head_span_data: np.ndarray,
    span_labels: list,
    out_path: Path,
    title: str,
    mode_label: str,
    sample_count: int | None = None,
    gold_doc_indices: tuple = None,
    instructed_doc_indices: tuple = None,
    doc_offset: int = 4,
    cmap: str = "viridis",
    span_percentages: np.ndarray | None = None,
):
    """Plot per-head heatmap with all spans."""
    num_spans, num_heads = head_span_data.shape
    avg_column = head_span_data.sum(axis=1, keepdims=True) / num_heads
    data_with_avg = np.concatenate([head_span_data, avg_column], axis=1)
    
    plt.figure(figsize=(14, 8))
    eps = 1e-6
    data_plot = np.clip(data_with_avg, eps, None)
    finite_vals = data_plot[np.isfinite(data_plot)]
    if finite_vals.size == 0:
        finite_vals = np.array([eps], dtype=data_plot.dtype)
    vmin_val = float(np.nanmin(finite_vals))
    vmax_val = float(np.nanmax(finite_vals))
    if not np.isfinite(vmin_val) or vmin_val <= 0:
        vmin_val = eps
    if not np.isfinite(vmax_val) or vmax_val <= vmin_val:
        vmax_val = vmin_val * 10
    norm = LogNorm(vmin=vmin_val, vmax=vmax_val)
    plt.imshow(data_plot, aspect="auto", origin="lower", cmap=cmap, norm=norm)
    plt.colorbar(label="attention mass (log scale)")
    
    # Y-axis labels with markers
    modified_labels = []
    span_doc_indices = []
    for i, label in enumerate(span_labels):
        base_label = label
        doc_index = None
        if label.startswith("doc_"):
            doc_index = int(label.split("_")[1]) - 1
            if gold_doc_indices and doc_index in gold_doc_indices:
                base_label = f"*{base_label}*"
        if span_percentages is not None and i < len(span_percentages):
            modified_labels.append(f"{base_label} ({span_percentages[i]:.1f}%)")
        else:
            modified_labels.append(base_label)
        span_doc_indices.append(doc_index)
    
    fontsize = 9 if num_spans <= 24 else 7
    plt.yticks(range(num_spans), modified_labels, fontsize=fontsize)
    
    # Color instructed doc labels in red
    if instructed_doc_indices:
        ax = plt.gca()
        for i, tick_label in enumerate(ax.get_yticklabels()):
            doc_num = span_doc_indices[i]
            if doc_num is not None and doc_num in instructed_doc_indices:
                tick_label.set_color('red')
                tick_label.set_weight('bold')
    
    x_labels = [str(i) for i in range(num_heads)] + ["avg"]
    plt.xticks(range(len(x_labels)), x_labels)
    plt.xlabel("Attention Head")
    plt.ylabel("Span")
    plt.title(title)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def normalize_head_doc_matrix(head_span_data: np.ndarray, doc_offset: int, num_docs: int) -> np.ndarray:
    docs_data = head_span_data[doc_offset:doc_offset+num_docs, :]
    totals = docs_data.sum(axis=0, keepdims=True)
    totals = np.where(totals == 0, 1.0, totals)
    return docs_data / totals


def plot_docs_only_head_heatmap(
    head_span_data: np.ndarray,
    doc_offset: int,
    num_docs: int,
    out_path: Path,
    title: str,
    mode_label: str,
    sample_count: int | None = None,
    gold_doc_indices: tuple = None,
    instructed_doc_indices: tuple = None,
    scale: str = "linear",
    normalize: bool = False,
    docs_override: np.ndarray | None = None,
    doc_percentages_override: np.ndarray | None = None,
    signed_percentages: bool = False,
    center_zero: bool = False,
    cmap: str = "viridis",
    raw_diff_data: np.ndarray | None = None,
    raw_title: str | None = None,
):
    """Plot documents-only per-head heatmap with total attention percentage annotations."""
    # Extract only document rows
    if docs_override is not None:
        docs_plot = docs_override
    else:
        docs_plot = head_span_data[doc_offset:doc_offset+num_docs, :]
    if normalize and docs_override is None:
        docs_plot = normalize_head_doc_matrix(head_span_data, doc_offset, num_docs)
    num_docs_actual, num_heads = docs_plot.shape
    
    if doc_percentages_override is not None:
        doc_percentages = doc_percentages_override
    else:
        doc_percentages = normalize_head_doc_matrix(head_span_data, doc_offset, num_docs).mean(axis=1) * 100
    
    avg_column = docs_plot.sum(axis=1, keepdims=True) / num_heads
    docs_plot = np.concatenate([docs_plot, avg_column], axis=1)
    
    plt.figure(figsize=(14, 6))
    if scale == "log":
        eps = np.finfo(docs_plot.dtype).eps
        plot_data = np.where(docs_plot > eps, docs_plot, eps)
        finite_vals = plot_data[np.isfinite(plot_data)]
        if finite_vals.size == 0:
            finite_vals = np.array([eps], dtype=docs_plot.dtype)
        vmin = float(np.nanmin(finite_vals))
        vmax = float(np.nanmax(finite_vals))
        if not np.isfinite(vmin) or vmin <= 0:
            vmin = eps
        if not np.isfinite(vmax) or vmax <= vmin:
            vmax = vmin * 10
        norm = LogNorm(vmin=vmin, vmax=vmax)
        plt.imshow(plot_data, aspect="auto", origin="lower", cmap=cmap, norm=norm)
    else:
        if center_zero:
            finite_vals = docs_plot[np.isfinite(docs_plot)]
            vmax = float(np.max(np.abs(finite_vals))) if finite_vals.size else 1.0
            if vmax == 0:
                vmax = 1.0
            plt.imshow(docs_plot, aspect="auto", origin="lower", cmap=cmap, vmin=-vmax, vmax=vmax)
        else:
            plt.imshow(docs_plot, aspect="auto", origin="lower", cmap=cmap)
    plt.colorbar(label="attention mass (log scale)" if scale == "log" else "attention mass")
    
    # Y-axis labels with markers and percentages
    doc_labels = []
    for i in range(num_docs_actual):
        label = f"Document {i+1}"
        if gold_doc_indices and i in gold_doc_indices:
            label = f"*{label}*"
        pct = doc_percentages[i]
        if signed_percentages:
            label += f" ({pct:+.1f}%)"
        else:
            label += f" ({pct:.1f}%)"
        doc_labels.append(label)
    
    plt.yticks(range(num_docs_actual), doc_labels, fontsize=10)
    
    # Color instructed docs in red
    if instructed_doc_indices:
        ax = plt.gca()
        for i, tick_label in enumerate(ax.get_yticklabels()):
            if i in instructed_doc_indices:
                tick_label.set_color('red')
                tick_label.set_weight('bold')
    
    x_labels = [str(i) for i in range(num_heads)] + ["avg"]
    plt.xticks(range(len(x_labels)), x_labels)
    plt.xlabel("Attention Head")
    plt.ylabel("Document")
    plt.title(title)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")
    
    if raw_diff_data is not None:
        plt.figure(figsize=(14, 6))
        raw_plot = np.concatenate([raw_diff_data, raw_diff_data.mean(axis=1, keepdims=True)], axis=1)
        finite_vals = raw_plot[np.isfinite(raw_plot)]
        if finite_vals.size == 0:
            finite_vals = np.array([0.0])
        vmax = float(np.max(np.abs(finite_vals)))
        if vmax == 0:
            vmax = 1.0
        plt.imshow(raw_plot, aspect="auto", origin="lower", cmap="coolwarm", vmin=-vmax, vmax=vmax)
        plt.colorbar(label="attention mass difference")
        raw_labels = []
        for i in range(num_docs_actual):
            label = f"Document {i+1}"
            if gold_doc_indices and i in gold_doc_indices:
                label += "*"
            raw_labels.append(label)
        plt.yticks(range(num_docs_actual), raw_labels)
        x_labels = [str(i) for i in range(raw_diff_data.shape[1])] + ["avg"]
        plt.xticks(range(len(x_labels)), x_labels)
        plt.xlabel("Attention Head")
        plt.ylabel("Document")
        if instructed_doc_indices:
            ax = plt.gca()
            for i, tick_label in enumerate(ax.get_yticklabels()):
                if i in instructed_doc_indices:
                    tick_label.set_color('red')
                    tick_label.set_weight('bold')
        plt.title(raw_title if raw_title else title)
        plt.tight_layout()
        raw_path = out_path.with_name(out_path.stem.replace(".png", "") + "_raw.png")
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(raw_path, dpi=160, bbox_inches="tight")
        plt.close()
        print(f"Saved: {raw_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate per-head attention heatmaps")
    parser.add_argument("--data-dir", required=True, help="Directory containing head_span_mean_*.npy files")
    parser.add_argument("--out-dir", help="Output directory (defaults to data-dir)")
    parser.add_argument(
        "--baseline-mode",
        default=None,
        help="Override reference mode for difference plots (default: metadata reference)",
    )
    parser.add_argument(
        "--diff-modes",
        help="Comma-separated list of modes to compare against the baseline. Overrides metadata pairs.",
    )
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else data_dir
    
    # Load metadata
    metadata_path = data_dir / "head_analysis_metadata.json"
    if not metadata_path.exists():
        print(f"Error: {metadata_path} not found")
        return
    
    with open(metadata_path) as f:
        metadata = json.load(f)
    
    comparison_label = metadata.get("comparison_label") or ""
    dataset = metadata.get("dataset") or ""
    doc_offset = metadata.get("doc_offset", 4)
    num_docs = metadata.get("num_documents", 18)
    
    # Create span labels
    span_labels = [
        "task_instruction",
        "attention_instruction",
        "question",
        "answer_options",
        *[f"Document {i+1}" for i in range(num_docs)],
    ]
    
    gold_docs = tuple(metadata.get("gold_positions", []))
    attention_positions = metadata.get("attention_positions", {})
    num_examples = metadata.get("num_examples", {})
    available_modes = sorted(num_examples.keys())
    if not available_modes:
        available_modes = sorted(
            {
                p.stem.replace("head_span_mean_", "")
                for p in data_dir.glob("head_span_mean_*.npy")
                if p.stem.startswith("head_span_mean_") and "_diff_" not in p.stem
            }
        )
    if not available_modes:
        print("Error: no head_span_mean_<mode>.npy files found")
        return
    
    mode_means = {}
    for mode in available_modes:
        mean_path = data_dir / f"head_span_mean_{mode}.npy"
        if mean_path.exists():
            mode_means[mode] = np.load(mean_path)
        else:
            print(f"Warning: {mean_path} missing; skipping mode '{mode}'")
    if not mode_means:
        print("Error: no head attention matrices available for plotting")
        return
    
    metadata_reference = metadata.get("reference_mode")
    baseline_mode = args.baseline_mode or metadata_reference
    if baseline_mode not in mode_means:
        baseline_mode = next(iter(mode_means.keys()))
        print(f"⚠️  baseline mode not available; using '{baseline_mode}'")
    
    metadata_pairs = metadata.get("diff_pairs") or []
    if args.diff_modes:
        requested_diff = [
            mode.strip() for mode in args.diff_modes.split(",") if mode.strip()
        ]
        invalid = [mode for mode in requested_diff if mode not in mode_means]
        if invalid:
            print(f"Warning: diff modes {invalid} not found; they will be ignored.")
        diff_pairs = [[baseline_mode, mode] for mode in requested_diff if mode in mode_means and mode != baseline_mode]
    elif metadata_pairs:
        diff_pairs = metadata_pairs
    else:
        diff_pairs = [[baseline_mode, mode] for mode in mode_means if mode != baseline_mode]
    
    instructed_docs = {mode: tuple(attention_positions.get(mode, [])) for mode in mode_means}

    for mode, data in mode_means.items():
        sample_count = num_examples.get(mode)
        span_perc = compute_span_percentages(data)
        plot_full_span_head_heatmap(
            data,
            span_labels,
            out_dir / f"head_heatmap_full_{mode}.png",
            build_title("Per-head attention", single_mode_tag(mode), dataset, sample_count),
            mode,
            sample_count,
            gold_doc_indices=gold_docs,
            instructed_doc_indices=instructed_docs.get(mode),
            doc_offset=doc_offset,
            span_percentages=span_perc,
        )

        plot_docs_only_head_heatmap(
            data,
            doc_offset,
            num_docs,
            out_dir / f"head_heatmap_docs_only_{mode}.png",
            build_title("Per-head per-doc attention", single_mode_tag(mode), dataset, sample_count),
            mode,
            sample_count,
            gold_doc_indices=gold_docs,
            instructed_doc_indices=instructed_docs.get(mode),
            normalize=False,
            scale="log",
        )

    seen_pairs = set()
    for ref_mode, compare_mode in diff_pairs:
        key = (ref_mode, compare_mode)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        if ref_mode not in mode_means or compare_mode not in mode_means:
            continue
        ref_data = mode_means[ref_mode]
        compare_data = mode_means[compare_mode]
        diff = ref_data - compare_data
        diff_tag = diff_mode_tag(ref_mode, compare_mode)
        plot_full_span_head_heatmap(
            diff,
            span_labels,
            out_dir / f"head_heatmap_full_diff_{ref_mode}_vs_{compare_mode}.png",
            build_title("Per-head attention difference", diff_tag, dataset, None),
            f"{ref_mode}_vs_{compare_mode}",
            None,
            gold_doc_indices=gold_docs,
            instructed_doc_indices=instructed_docs.get(ref_mode),
            doc_offset=doc_offset,
            cmap="coolwarm",
        )

        ref_docs_norm = normalize_head_doc_matrix(ref_data, doc_offset, num_docs)
        other_docs_norm = normalize_head_doc_matrix(compare_data, doc_offset, num_docs)
        docs_diff = ref_docs_norm - other_docs_norm
        doc_percentages = docs_diff.mean(axis=1) * 100
        raw_diff = ref_data[doc_offset:doc_offset+num_docs, :] - compare_data[doc_offset:doc_offset+num_docs, :]
        plot_docs_only_head_heatmap(
            ref_data,
            doc_offset,
            num_docs,
            out_dir / f"head_heatmap_docs_only_diff_{ref_mode}_vs_{compare_mode}.png",
            build_title("Per-head per-doc attention difference", diff_tag, dataset, None),
            f"{ref_mode}_vs_{compare_mode}",
            None,
            gold_doc_indices=gold_docs,
            instructed_doc_indices=instructed_docs.get(ref_mode),
            normalize=False,
            docs_override=docs_diff,
            doc_percentages_override=doc_percentages,
            signed_percentages=True,
            center_zero=True,
            cmap="coolwarm",
            raw_diff_data=raw_diff,
            raw_title=build_title("Per-head per-doc attention difference, raw mass", diff_tag, dataset, None),
        )
    
    print(f"\nHead heatmaps saved to: {out_dir}")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Generate Layer-wise Attention Heatmaps (all spans + documents only).

This script produces per-mode visuals (matched / unmatched / na) using the
metadata emitted by extract_attention_data.py:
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
    totals = matrix.sum(axis=0)
    grand_total = totals.sum()
    if grand_total <= 0:
        return np.zeros_like(totals)
    return (totals / grand_total) * 100


def plot_full_span_heatmap(
    layer_span_mean: np.ndarray,
    span_labels: list,
    out_path: Path,
    title: str,
    mode_label: str,
    sample_count: int | None = None,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    scale: str = "linear",
    span_percentages: np.ndarray | None = None,
    avg_label: str = "sum",
    gold_doc_indices: tuple | None = None,
    doc_offset: int = 4,
    instructed_doc_indices: tuple | None = None,
):
    """Plot heatmap with all spans (task, attention, question, answer_options, docs)."""
    layers, num_spans = layer_span_mean.shape
    plt.figure(figsize=(10, 5))
    data = layer_span_mean
    avg_column = data.sum(axis=0, keepdims=True) / layers
    data_with_avg = np.concatenate([data, avg_column], axis=0)
    norm = None
    if scale == "log":
        eps = 1e-6
        data_plot = np.clip(data_with_avg, eps, None)
        vmin_data = float(np.nanmin(data_plot))
        vmax_data = float(np.nanmax(data_plot))
        if not np.isfinite(vmin_data):
            vmin_data = eps
        if not np.isfinite(vmax_data):
            vmax_data = vmin_data * 10
        if vmax_data <= vmin_data:
            vmax_data = vmin_data * 10
        norm = LogNorm(vmin=vmin_data, vmax=vmax_data)
        vmin = vmax = None
        plot_data = data_plot
    else:
        plot_data = data_with_avg
    plt.imshow(plot_data.T, aspect="auto", origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, norm=norm)
    plt.colorbar(label="attention mass (log scale)" if scale == "log" else "attention mass")
    ytick_labels = []
    span_doc_indices = []
    for idx, label in enumerate(span_labels):
        label_text = label
        doc_idx = None
        if idx >= doc_offset:
            doc_idx = idx - doc_offset
            if gold_doc_indices and doc_idx in gold_doc_indices:
                label_text = f"*{label_text}*"
        span_doc_indices.append(doc_idx)
        if span_percentages is not None and idx < len(span_percentages):
            ytick_labels.append(f"{label_text} ({span_percentages[idx]:.1f}%)")
            continue
        ytick_labels.append(label_text)
    fontsize = 8 if num_spans > 24 else 10
    plt.yticks(range(num_spans), ytick_labels, fontsize=fontsize)
    x_labels = [str(i) for i in range(layers)] + ["avg"]
    plt.xticks(range(len(x_labels)), x_labels)
    plt.xlabel("layer")
    plt.ylabel("span")
    if instructed_doc_indices:
        ax = plt.gca()
        for idx, tick_label in enumerate(ax.get_yticklabels()):
            doc_idx = span_doc_indices[idx]
            if doc_idx is not None and doc_idx in instructed_doc_indices:
                tick_label.set_color("red")
                tick_label.set_weight("bold")
    plt.title(title)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def compute_doc_share_matrix(
    layer_span_mean: np.ndarray,
    doc_offset: int,
    num_docs: int,
) -> np.ndarray:
    """Return per-layer doc attention shares (rows: layers, cols: docs)."""
    docs_data = layer_span_mean[:, doc_offset:doc_offset+num_docs]
    totals = docs_data.sum(axis=1, keepdims=True)
    totals = np.where(totals == 0, 1.0, totals)
    return docs_data / totals


def plot_docs_only_heatmap(
    layer_span_mean: np.ndarray,
    doc_offset: int,
    num_docs: int,
    out_path: Path,
    title: str,
    mode_label: str,
    sample_count: int | None = None,
    scale: str = "linear",
    cmap: str = "viridis",
    gold_doc_indices: tuple = None,
    instructed_doc_indices: tuple = None,
    normalize: bool = False,
    docs_override: np.ndarray | None = None,
    doc_percentages_override: np.ndarray | None = None,
    signed_percentages: bool = False,
    center_zero: bool = False,
    raw_diff_data: np.ndarray | None = None,
    raw_title: str | None = None,
):
    """Plot documents-only heatmap with total attention percentage annotations.
    
    Shows each document's total attention as a percentage of all spans' attention.
    """
    # Extract only document columns
    if docs_override is not None:
        docs_plot = docs_override
    else:
        docs_plot = layer_span_mean[:, doc_offset:doc_offset+num_docs]
    if normalize and docs_override is None:
        docs_plot = compute_doc_share_matrix(layer_span_mean, doc_offset, num_docs)
    layers, num_docs_actual = docs_plot.shape
    
    if doc_percentages_override is not None:
        doc_percentages = doc_percentages_override
    else:
        normalized_docs = compute_doc_share_matrix(layer_span_mean, doc_offset, num_docs)
        doc_percentages = normalized_docs.mean(axis=0) * 100
    
    avg_column = docs_plot.sum(axis=0) / layers
    plot_data_with_avg = np.concatenate([docs_plot.T, avg_column.reshape(-1, 1)], axis=1)
    
    # Normalized (percentage) plot
    plt.figure(figsize=(13, 6))
    if scale == "log":
        eps = np.finfo(docs_plot.dtype).eps
        plot_data = np.where(plot_data_with_avg > eps, plot_data_with_avg, eps)
        vmin = float(np.nanmin(plot_data[np.isfinite(plot_data)]))
        vmax = float(np.nanmax(plot_data[np.isfinite(plot_data)]))
        if not np.isfinite(vmin) or vmin <= 0:
            vmin = eps
        if not np.isfinite(vmax) or vmax <= vmin:
            vmax = vmin * 10
        norm = LogNorm(vmin=vmin, vmax=vmax)
        plt.imshow(plot_data, aspect="auto", origin="lower", cmap=cmap, norm=norm)
    else:
        if center_zero:
            finite_vals = plot_data_with_avg[np.isfinite(plot_data_with_avg)]
            vmax = float(np.max(np.abs(finite_vals))) if finite_vals.size else 1.0
            if vmax == 0:
                vmax = 1.0
            plt.imshow(plot_data_with_avg, aspect="auto", origin="lower", cmap=cmap, vmin=-vmax, vmax=vmax)
        else:
            plt.imshow(plot_data_with_avg, aspect="auto", origin="lower", cmap=cmap)
    plt.colorbar(label="attention mass (log scale)" if scale == "log" else "attention mass")
    
    # Create y-tick labels with markers and percentages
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
    
    # Create x-tick labels: layer numbers + "average" at the end
    x_labels = [str(i) for i in range(layers)] + ["sum"]
    plt.xticks(range(layers + 1), x_labels)
    
    # Color y-tick labels: red for instructed docs, black for others
    ax = plt.gca()
    if instructed_doc_indices:
        for i, tick_label in enumerate(ax.get_yticklabels()):
            if i in instructed_doc_indices:
                tick_label.set_color('red')
                tick_label.set_weight('bold')
    
    plt.xlabel("layer")
    plt.ylabel("document")
    plt.title(title)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")
    
    if raw_diff_data is not None:
        plt.figure(figsize=(13, 6))
        doc_totals = raw_diff_data.sum(axis=0) / max(1, raw_diff_data.shape[0])
        raw_plot = np.concatenate([raw_diff_data.T, doc_totals.reshape(-1, 1)], axis=1)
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
        x_labels = [str(i) for i in range(raw_diff_data.shape[0])] + ["avg"]
        plt.xticks(range(len(x_labels)), x_labels)
        plt.xlabel("layer")
        plt.ylabel("document")
        if instructed_doc_indices:
            ax = plt.gca()
            for i, tick_label in enumerate(ax.get_yticklabels()):
                if i in instructed_doc_indices:
                    tick_label.set_color("red")
                    tick_label.set_weight("bold")
        plt.title(raw_title if raw_title else title)
        plt.tight_layout()
        raw_path = out_path.with_name(out_path.stem.replace(".png", "") + "_raw.png")
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(raw_path, dpi=160, bbox_inches="tight")
        plt.close()
        print(f"Saved: {raw_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate layer-wise attention heatmaps")
    parser.add_argument("--data-dir", required=True, help="Directory containing layer_span_mean_*.npy files")
    parser.add_argument("--out-dir", help="Output directory (defaults to data-dir)")
    parser.add_argument("--scale", choices=["linear", "log"], default="linear", help="Color scale")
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
                p.stem.replace("layer_span_mean_", "")
                for p in data_dir.glob("layer_span_mean_*.npy")
                if p.stem.startswith("layer_span_mean_") and "_diff_" not in p.stem
            }
        )
    if not available_modes:
        print("Error: no layer_span_mean_<mode>.npy files found")
        return
    
    mode_means = {}
    for mode in available_modes:
        mean_path = data_dir / f"layer_span_mean_{mode}.npy"
        if mean_path.exists():
            mode_means[mode] = np.load(mean_path)
        else:
            print(f"Warning: {mean_path} missing; skipping mode '{mode}'")
    if not mode_means:
        print("Error: no attention matrices available for plotting")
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
        plot_full_span_heatmap(
            data,
            span_labels,
            out_dir / f"layer_heatmap_full_{mode}.png",
            build_title("Layer attention", single_mode_tag(mode), dataset, sample_count),
            mode,
            sample_count,
            scale="log",
            span_percentages=span_perc,
            avg_label="sum",
            gold_doc_indices=gold_docs,
            doc_offset=doc_offset,
            instructed_doc_indices=instructed_docs.get(mode),
        )

        plot_docs_only_heatmap(
            data,
            doc_offset,
            num_docs,
            out_dir / f"layer_heatmap_docs_only_{mode}.png",
            build_title("Per-document layer attention", single_mode_tag(mode), dataset, sample_count),
            mode,
            sample_count,
            scale="log",
            gold_doc_indices=gold_docs,
            instructed_doc_indices=instructed_docs.get(mode),
            normalize=False,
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
        plot_full_span_heatmap(
            diff,
            span_labels,
            out_dir / f"layer_heatmap_full_diff_{ref_mode}_vs_{compare_mode}.png",
            build_title("Layer attention difference", diff_tag, dataset, None),
            f"{ref_mode}_vs_{compare_mode}",
            None,
            cmap="coolwarm",
            scale="linear",
            gold_doc_indices=gold_docs,
            doc_offset=doc_offset,
            instructed_doc_indices=instructed_docs.get(ref_mode),
        )

        ref_docs_norm = compute_doc_share_matrix(ref_data, doc_offset, num_docs)
        other_docs_norm = compute_doc_share_matrix(compare_data, doc_offset, num_docs)
        docs_diff = ref_docs_norm - other_docs_norm
        doc_percentages = docs_diff.mean(axis=0) * 100
        raw_diff = ref_data[:, doc_offset:doc_offset+num_docs] - compare_data[:, doc_offset:doc_offset+num_docs]
        plot_docs_only_heatmap(
            ref_data,
            doc_offset,
            num_docs,
            out_dir / f"layer_heatmap_docs_only_diff_{ref_mode}_vs_{compare_mode}.png",
            build_title("Per-document attention difference", diff_tag, dataset, None),
            f"{ref_mode}_vs_{compare_mode}",
            None,
            scale="linear",
            gold_doc_indices=gold_docs,
            instructed_doc_indices=instructed_docs.get(ref_mode),
            normalize=False,
            docs_override=docs_diff,
            doc_percentages_override=doc_percentages,
            signed_percentages=True,
            cmap="coolwarm",
            center_zero=True,
            raw_diff_data=raw_diff,
            raw_title=build_title("Per-document attention difference, raw mass", diff_tag, dataset, None),
        )
    
    print(f"\nLayer heatmaps saved to: {out_dir}")


if __name__ == "__main__":
    main()
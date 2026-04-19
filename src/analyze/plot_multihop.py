"""Analysis and plotting for multihop (3-hop / 4-hop) placement experiments.

Scans results/musique/multihop/placement/{3hop,4hop}/{model}/ for JSONL files
with naming pattern: {nhop}_golds_{config}_{mode}.jsonl

Produces two plot types per hop count:
  1. Spread-like bar chart: same-bucket configs grouped by bucket (b/m/t)
  2. Cross-like bar chart: cross-bucket configs grouped by pair (e.g. 2B+1M)

Plus ablation tables (gold_only, no_doc) and bootstrap CIs / McNemar.

Usage:
    python -m src.analyze --dataset musique_multihop --analysis multihop
"""
from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.analyze.compute_stats import bootstrap_ci, run_mcnemar
from src.analyze.core import compute_label_positions, sort_models
from src.analyze.datasets import get_evaluator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------

# Bucket label → full name
BUCKET_NAMES = {"b": "beginning", "m": "midsection", "t": "tail"}


def parse_placement_filename(filename: str) -> Optional[Dict]:
    """Parse '{nhop}_golds_{config}_{mode}.jsonl' → dict or None.

    Returns: {'nhop': 3, 'config': 'b0b1b2', 'mode': 'matched'}
    """
    m = re.match(r"^(\d)hop_golds_([a-z0-9]+)_(na|matched|unmatched)\.jsonl$", filename)
    if not m:
        return None
    return {"nhop": int(m.group(1)), "config": m.group(2), "mode": m.group(3)}


def classify_config(config: str) -> Dict:
    """Classify a config label into category and properties.

    Returns: {
        'category': 'same_bucket' | 'cross_bucket',
        'bucket': 'beginning' | ... (for same_bucket only),
        'buckets_involved': ['beginning', 'midsection'],  (for cross_bucket)
        'positions': [(bucket_char, slot_idx), ...],
    }
    """
    # Parse positions: 'b0b1m2' → [('b',0), ('b',1), ('m',2)]
    positions = re.findall(r"([bmt])(\d)", config)
    if not positions:
        return {"category": "unknown", "positions": []}

    positions = [(c, int(i)) for c, i in positions]
    bucket_chars = set(c for c, _ in positions)

    if len(bucket_chars) == 1:
        bucket_char = bucket_chars.pop()
        return {
            "category": "same_bucket",
            "bucket": BUCKET_NAMES[bucket_char],
            "bucket_label": bucket_char,
            "positions": positions,
        }
    else:
        buckets = sorted(set(BUCKET_NAMES[c] for c in bucket_chars))
        # Build a pair-like label: count per bucket
        counts = defaultdict(int)
        for c, _ in positions:
            counts[BUCKET_NAMES[c]] += 1
        # e.g. "2B+1M" or "3B+1T"
        parts = []
        for b in ["beginning", "midsection", "tail"]:
            if counts[b] > 0:
                parts.append(f"{counts[b]}{b[0].upper()}")
        pair_label = "+".join(parts)
        return {
            "category": "cross_bucket",
            "buckets_involved": buckets,
            "pair_label": pair_label,
            "positions": positions,
        }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_scores(filepath: Path, evaluate_fn) -> List[int]:
    """Load JSONL and return list of 0/1 scores."""
    scores = []
    with open(filepath, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            scores.append(evaluate_fn(record))
    return scores


def scan_model_results(
    model_dir: Path, nhop: int, evaluate_fn
) -> Dict[str, Dict[str, List[int]]]:
    """Scan one model dir for all configs of a given hop count.

    Returns: {config_label: {mode: [scores]}}
    """
    results: Dict[str, Dict[str, List[int]]] = defaultdict(dict)
    for f in sorted(model_dir.glob(f"{nhop}hop_golds_*_*.jsonl")):
        parsed = parse_placement_filename(f.name)
        if parsed is None or parsed["nhop"] != nhop:
            continue
        scores = load_scores(f, evaluate_fn)
        results[parsed["config"]][parsed["mode"]] = scores
    return dict(results)


# ---------------------------------------------------------------------------
# Pooling
# ---------------------------------------------------------------------------


def pool_by_bucket(
    config_results: Dict[str, Dict[str, List[int]]]
) -> Dict[str, Dict[str, List[int]]]:
    """Pool same-bucket configs by bucket.

    Returns: {bucket_name: {mode: [pooled_scores]}}
    """
    pooled: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    for config, mode_scores in config_results.items():
        info = classify_config(config)
        if info["category"] != "same_bucket":
            continue
        bucket = info["bucket"]
        for mode, scores in mode_scores.items():
            pooled[bucket][mode].extend(scores)
    return {b: dict(ms) for b, ms in pooled.items()}


def pool_by_cross_pair(
    config_results: Dict[str, Dict[str, List[int]]]
) -> Dict[str, Dict[str, List[int]]]:
    """Pool cross-bucket configs by pair label.

    Returns: {pair_label: {mode: [pooled_scores]}}
    """
    pooled: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    for config, mode_scores in config_results.items():
        info = classify_config(config)
        if info["category"] != "cross_bucket":
            continue
        pair = info["pair_label"]
        for mode, scores in mode_scores.items():
            pooled[pair][mode].extend(scores)
    return {p: dict(ms) for p, ms in pooled.items()}


def pool_all(
    config_results: Dict[str, Dict[str, List[int]]]
) -> Dict[str, List[int]]:
    """Pool all configs (same + cross) into one group per mode.

    Returns: {mode: [all_scores]}
    """
    pooled: Dict[str, List[int]] = defaultdict(list)
    for config, mode_scores in config_results.items():
        for mode, scores in mode_scores.items():
            pooled[mode].extend(scores)
    return dict(pooled)


def scores_to_accuracy(scores: List[int]) -> float:
    """Convert 0/1 scores to percentage."""
    if not scores:
        return 0.0
    return 100.0 * sum(scores) / len(scores)


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------


def compute_group_stats(
    group_scores: Dict[str, List[int]]
) -> Dict[str, Dict]:
    """Compute accuracy, CI, and sample size for each mode in a group.

    Returns: {mode: {'acc': float, 'ci_lo': float, 'ci_hi': float, 'n': int}}
    """
    stats = {}
    for mode in ["na", "matched", "unmatched"]:
        scores = group_scores.get(mode, [])
        if not scores:
            continue
        acc = scores_to_accuracy(scores)
        ci_lo, ci_hi = bootstrap_ci(scores)
        stats[mode] = {
            "acc": acc,
            "ci_lo": ci_lo * 100,
            "ci_hi": ci_hi * 100,
            "n": len(scores),
        }
    return stats


def compute_mcnemar_for_group(
    group_scores: Dict[str, List[int]]
) -> Optional[Dict]:
    """McNemar NA vs matched for a group. Returns dict or None."""
    na = group_scores.get("na", [])
    matched = group_scores.get("matched", [])
    if not na or not matched:
        return None
    if len(na) != len(matched):
        n = min(len(na), len(matched))
        na, matched = na[:n], matched[:n]
    mn = run_mcnemar(na, matched)
    mn["n"] = len(na)
    mn["acc_na"] = scores_to_accuracy(na)
    mn["acc_matched"] = scores_to_accuracy(matched)
    return mn


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]

_BUCKET_ORDER = ["beginning", "midsection", "tail"]
_BUCKET_LABELS = {"beginning": "Beginning", "midsection": "Middle", "tail": "Tail"}
_BUCKET_COLORS = {"beginning": "#8FAADC", "midsection": "#A8D5BA", "tail": "#F4A460"}
_BLUE = "#4169E1"
_RED = "#DC143C"


def plot_spread_like(
    all_model_data: Dict[str, Dict[str, Dict[str, Dict]]],
    plot_dir: Path,
    nhop: int,
    y_label: str,
    model_order: List[str],
) -> None:
    """Bar chart: same-bucket configs, grouped by bucket.

    all_model_data: {model: {bucket: {mode: {'acc':..., 'ci_lo':..., 'ci_hi':..., 'n':...}}}}
    """
    models = sort_models(list(all_model_data.keys()), model_order)
    if not models:
        return

    buckets = [b for b in _BUCKET_ORDER if any(b in all_model_data[m] for m in models)]

    data = {b: {cond: [] for cond in ["na", "matched", "unmatched"]} for b in buckets}
    ci_data = {}

    for model in models:
        for bucket in buckets:
            for cond in ["na", "matched", "unmatched"]:
                stats = all_model_data[model].get(bucket, {}).get(cond, {})
                acc = stats.get("acc", 0.0)
                data[bucket][cond].append(acc)
                if "ci_lo" in stats and "ci_hi" in stats:
                    ci_data[(model, bucket, cond)] = (stats["ci_lo"], stats["ci_hi"])

    x = np.arange(len(models))
    width = 0.25
    fig, ax = plt.subplots(figsize=(14, 6))

    all_accs = []
    for b in buckets:
        for c in ["na", "matched", "unmatched"]:
            all_accs.extend(data[b][c])
    bar_baseline = max(0.0, min(all_accs) - 5) if all_accs else 0.0

    for i, bucket in enumerate(buckets):
        offset = (i - len(buckets) / 2 + 0.5) * width
        for j, model in enumerate(models):
            bar_x = x[j] + offset
            na_val = data[bucket]["na"][j]
            matched_val = data[bucket]["matched"][j]
            unmatched_val = data[bucket]["unmatched"][j]

            conditions = [
                ("na", na_val, _BUCKET_COLORS[bucket], f"NA - {_BUCKET_LABELS[bucket]}" if j == 0 else ""),
                ("matched", matched_val, _BLUE, "Matched" if i == 0 and j == 0 else ""),
                ("unmatched", unmatched_val, _RED, "Unmatched" if i == 0 and j == 0 else ""),
            ]
            sorted_conds = sorted(conditions, key=lambda c: -c[1])
            for z_idx, (cond, val, color, label) in enumerate(sorted_conds):
                height = max(0.0, val - bar_baseline)
                ax.bar(bar_x, height, width, bottom=bar_baseline,
                       label=label, color=color, alpha=0.85, edgecolor="black",
                       linewidth=0.8, zorder=2 + z_idx)

            na_y, matched_y, unmatched_y = compute_label_positions(na_val, matched_val, unmatched_val)
            err_dx = width * 0.25
            for cond, val, color, dx, label_y in [
                ("na", na_val, "black", -err_dx, na_y),
                ("matched", matched_val, _BLUE, 0.0, matched_y),
                ("unmatched", unmatched_val, _RED, err_dx, unmatched_y),
            ]:
                text_color = "white" if cond == "na" else color
                fg = "black" if cond == "na" else "white"
                ax.text(bar_x + dx, label_y, f"{val:.1f}", ha="center", va="bottom",
                        fontsize=8, color=text_color, weight="bold", zorder=10,
                        path_effects=[path_effects.withStroke(linewidth=2, foreground=fg)])
                ci_key = (model, bucket, cond)
                if ci_key in ci_data:
                    lo, hi = ci_data[ci_key]
                    ax.errorbar(bar_x + dx, val, yerr=[[max(0, val - lo)], [max(0, hi - val)]],
                                fmt="none", capsize=2, ecolor="black", linewidth=1.0, alpha=0.9, zorder=9)

    ax.set_ylabel(y_label, fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=0, ha="center")

    handles, labels = ax.get_legend_handles_labels()
    na_h, na_l, cond_h, cond_l = [], [], [], []
    for h, l in zip(handles, labels):
        if l.startswith("NA"):
            na_h.append(h); na_l.append(l)
        elif l in ["Matched", "Unmatched"]:
            cond_h.append(h); cond_l.append(l)
    leg1 = ax.legend(na_h, na_l, loc="upper left", ncol=3, fontsize=9, frameon=True)
    ax.add_artist(leg1)
    ax.legend(cond_h, cond_l, loc="upper left", bbox_to_anchor=(0, 0.92), ncol=2, fontsize=9, frameon=True)

    if all_accs:
        ax.set_ylim(max(0, min(all_accs) - 5), max(all_accs) + 5)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    plt.tight_layout()

    plot_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{nhop}hop_same_bucket_bar.png"
    plt.savefig(plot_dir / filename, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved %s", plot_dir / filename)


def plot_cross_like(
    all_model_data: Dict[str, Dict[str, Dict[str, Dict]]],
    plot_dir: Path,
    nhop: int,
    y_label: str,
    model_order: List[str],
) -> None:
    """Bar chart: cross-bucket configs, grouped by pair label.

    all_model_data: {model: {pair_label: {mode: {'acc':..., ...}}}}
    """
    models = sort_models(list(all_model_data.keys()), model_order)
    if not models:
        return

    all_pairs = sorted(set(
        p for m in models for p in all_model_data[m].keys()
    ))
    if not all_pairs:
        logger.warning("No cross-bucket configs found for %dhop", nhop)
        return

    pair_colors = {}
    color_cycle = ["#8FAADC", "#A8D5BA", "#F4A460", "#DDA0DD", "#87CEEB"]
    for i, p in enumerate(all_pairs):
        pair_colors[p] = color_cycle[i % len(color_cycle)]

    data = {p: {c: [] for c in ["na", "matched", "unmatched"]} for p in all_pairs}
    ci_data = {}
    for model in models:
        for pair in all_pairs:
            for cond in ["na", "matched", "unmatched"]:
                stats = all_model_data[model].get(pair, {}).get(cond, {})
                acc = stats.get("acc", 0.0)
                data[pair][cond].append(acc)
                if "ci_lo" in stats and "ci_hi" in stats:
                    ci_data[(model, pair, cond)] = (stats["ci_lo"], stats["ci_hi"])

    x = np.arange(len(models))
    width = 0.25
    fig, ax = plt.subplots(figsize=(14, 6))

    all_accs = []
    for p in all_pairs:
        for c in ["na", "matched", "unmatched"]:
            all_accs.extend(data[p][c])
    bar_baseline = max(0.0, min(all_accs) - 5) if all_accs else 0.0

    for i, pair in enumerate(all_pairs):
        offset = (i - len(all_pairs) / 2 + 0.5) * width
        for j, model in enumerate(models):
            bar_x = x[j] + offset
            na_val = data[pair]["na"][j]
            matched_val = data[pair]["matched"][j]
            unmatched_val = data[pair]["unmatched"][j]

            conditions = [
                ("na", na_val, pair_colors[pair], f"NA - {pair}" if j == 0 else ""),
                ("matched", matched_val, _BLUE, "Matched" if i == 0 and j == 0 else ""),
                ("unmatched", unmatched_val, _RED, "Unmatched" if i == 0 and j == 0 else ""),
            ]
            sorted_conds = sorted(conditions, key=lambda c: -c[1])
            for z_idx, (cond, val, color, label) in enumerate(sorted_conds):
                height = max(0.0, val - bar_baseline)
                ax.bar(bar_x, height, width, bottom=bar_baseline,
                       label=label, color=color, alpha=0.85, edgecolor="black",
                       linewidth=0.8, zorder=2 + z_idx)

            na_y, matched_y, unmatched_y = compute_label_positions(na_val, matched_val, unmatched_val)
            err_dx = width * 0.25
            for cond, val, color, dx, label_y in [
                ("na", na_val, "black", -err_dx, na_y),
                ("matched", matched_val, _BLUE, 0.0, matched_y),
                ("unmatched", unmatched_val, _RED, err_dx, unmatched_y),
            ]:
                text_color = "white" if cond == "na" else color
                fg = "black" if cond == "na" else "white"
                ax.text(bar_x + dx, label_y, f"{val:.1f}", ha="center", va="bottom",
                        fontsize=8, color=text_color, weight="bold", zorder=10,
                        path_effects=[path_effects.withStroke(linewidth=2, foreground=fg)])
                ci_key = (model, pair, cond)
                if ci_key in ci_data:
                    lo, hi = ci_data[ci_key]
                    ax.errorbar(bar_x + dx, val, yerr=[[max(0, val - lo)], [max(0, hi - val)]],
                                fmt="none", capsize=2, ecolor="black", linewidth=1.0, alpha=0.9, zorder=9)

    ax.set_ylabel(y_label, fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=0, ha="center")

    handles, labels = ax.get_legend_handles_labels()
    na_h, na_l, cond_h, cond_l = [], [], [], []
    for h, l in zip(handles, labels):
        if l.startswith("NA"):
            na_h.append(h); na_l.append(l)
        elif l in ["Matched", "Unmatched"]:
            cond_h.append(h); cond_l.append(l)
    leg1 = ax.legend(na_h, na_l, loc="upper left", ncol=len(all_pairs), fontsize=9, frameon=True)
    ax.add_artist(leg1)
    ax.legend(cond_h, cond_l, loc="upper left", bbox_to_anchor=(0, 0.92), ncol=2, fontsize=9, frameon=True)

    if all_accs:
        ax.set_ylim(max(0, min(all_accs) - 5), max(all_accs) + 5)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    plt.tight_layout()

    plot_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{nhop}hop_cross_bucket_bar.png"
    plt.savefig(plot_dir / filename, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved %s", plot_dir / filename)


def write_headline_table(
    all_model_pooled: Dict[str, Dict[str, Dict]],
    plot_dir: Path,
    nhop: int,
    model_order: List[str],
) -> None:
    """Write a markdown table: per-model pooled accuracy for all configs.

    all_model_pooled: {model: {mode: {'acc', 'ci_lo', 'ci_hi', 'n'}}}
    """
    models = sort_models(list(all_model_pooled.keys()), model_order)
    lines = [
        f"# {nhop}-hop headline results (all configs pooled)",
        "",
        "| Model | NA | Matched | Unmatched | Δ (Matched−NA) | n |",
        "|-------|-------|---------|-----------|----------------|---|",
    ]
    for model in models:
        stats = all_model_pooled[model]
        na = stats.get("na", {})
        mat = stats.get("matched", {})
        unm = stats.get("unmatched", {})
        delta = (mat.get("acc", 0) - na.get("acc", 0)) if na and mat else 0
        lines.append(
            f"| {model} | {na.get('acc',0):.2f} | {mat.get('acc',0):.2f} | "
            f"{unm.get('acc',0):.2f} | {delta:+.2f} | {na.get('n',0)} |"
        )
    lines.append("")

    plot_dir.mkdir(parents=True, exist_ok=True)
    path = plot_dir / f"{nhop}hop_headline.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved %s", path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(
    dataset_name: str,
    dataset_config: dict,
    global_config: dict,
    model_filter: str | None = None,
    output_dir: str | None = None,
    force: bool = False,
) -> None:
    """Run multihop placement analysis."""
    dataset_type = dataset_config["type"]
    evaluate_fn = get_evaluator(dataset_type)
    y_label = dataset_config.get("analysis", {}).get("y_label", "Exact Match (%)")
    model_order = global_config.get("models", [])
    models_to_run = dataset_config.get("models", model_order)
    path_template = dataset_config["path_template"]

    plots_dir = Path(
        output_dir
        or global_config.get("analysis", {})
        .get("plots_dir", "results_analysis/plots_new/{dataset}")
        .format(dataset=dataset_name)
    )

    experiments = dataset_config.get("experiments", [])

    for experiment in experiments:
        # experiment is like "placement/3hop" or "placement/4hop"
        if not experiment.startswith("placement/"):
            continue

        nhop_str = experiment.split("/")[-1]  # "3hop" or "4hop"
        nhop = int(nhop_str[0])
        logger.info("Analyzing %s %s (%d-hop)", dataset_name, experiment, nhop)

        # Collect per-model results
        spread_data = {}  # {model: {bucket: {mode: stats}}}
        cross_data = {}   # {model: {pair: {mode: stats}}}
        pooled_data = {}  # {model: {mode: stats}}

        for model in models_to_run:
            if model_filter and model != model_filter:
                continue
            model_dir = Path(path_template.format(experiment=experiment, model=model))
            if not model_dir.exists():
                logger.warning("Missing: %s", model_dir)
                continue

            config_results = scan_model_results(model_dir, nhop, evaluate_fn)
            if not config_results:
                logger.warning("No results for %s / %s", model, experiment)
                continue

            # Pool by bucket (same-bucket configs)
            bucket_pools = pool_by_bucket(config_results)
            model_spread = {}
            for bucket, mode_scores in bucket_pools.items():
                model_spread[bucket] = compute_group_stats(mode_scores)
            spread_data[model] = model_spread

            # Pool by pair (cross-bucket configs)
            pair_pools = pool_by_cross_pair(config_results)
            model_cross = {}
            for pair, mode_scores in pair_pools.items():
                model_cross[pair] = compute_group_stats(mode_scores)
            cross_data[model] = model_cross

            # Pool all
            all_scores = pool_all(config_results)
            pooled_data[model] = compute_group_stats(all_scores)

        if not spread_data:
            logger.warning("No data collected for %s %dhop", dataset_name, nhop)
            continue

        # Generate outputs
        plot_spread_like(spread_data, plots_dir, nhop, y_label, model_order)
        plot_cross_like(cross_data, plots_dir, nhop, y_label, model_order)
        write_headline_table(pooled_data, plots_dir, nhop, model_order)

        logger.info("Multihop %dhop analysis complete → %s", nhop, plots_dir)

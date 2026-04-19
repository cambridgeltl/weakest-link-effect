"""Core shared logic for the unified analysis pipeline."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]


def extract_bucket_pair_from_filename(filename: str) -> tuple[str, str] | None:
    """Extract bucket pair from cross filename.

    'gold_pair_bm_idx0_na.jsonl' -> ('b', 'm')
    """
    if "gold_pair_" not in filename:
        return None
    try:
        pair_str = filename.split("gold_pair_")[1].split("_idx")[0]
        if len(pair_str) == 2:
            return (pair_str[0], pair_str[1])
    except (IndexError, ValueError):
        pass
    return None


def extract_local_index_from_filename(filename: str) -> int | None:
    """Extract local index from cross filename.

    'gold_pair_bm_idx0_na.jsonl' -> 0
    """
    try:
        parts = filename.split("_idx")
        if len(parts) > 1:
            idx_str = parts[1].split("_")[0]
            return int(idx_str)
    except (IndexError, ValueError):
        pass
    return None


def sort_models(models: list[str], model_order: list[str]) -> list[str]:
    """Sort models according to model_order, remaining alphabetically."""
    ordered = []
    remaining = set(models)
    for model in model_order:
        if model in remaining:
            ordered.append(model)
            remaining.remove(model)
    ordered.extend(sorted(remaining))
    return ordered


def scan_and_evaluate(
    results_dir: Path,
    condition: str,
    evaluate_fn: Callable[[dict], int],
) -> dict[str, dict]:
    """Scan results_dir recursively for JSONL files matching condition.

    condition: 'na' matches *_na.jsonl (excluding unmatched*),
               'matched' matches *_matched.jsonl,
               'unmatched' matches *unmatched*.jsonl

    evaluate_fn: called per record, returns 1/0

    Returns: {filename: {'total': int, 'correct': int, 'accuracy': float (%)}}
    Skip .metrics.json files. Skip files with 0 records.
    """
    results = {}
    for jsonl_file in Path(results_dir).rglob("*.jsonl"):
        if ".metrics" in jsonl_file.name:
            continue
        filename = jsonl_file.name
        if condition == "na":
            if "_na.jsonl" not in filename or "unmatched" in filename:
                continue
        elif condition == "matched":
            if "_matched.jsonl" not in filename:
                continue
        elif condition == "unmatched":
            if "unmatched" not in filename:
                continue
        else:
            continue

        total = 0
        correct = 0
        with open(jsonl_file, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    total += 1
                    correct += evaluate_fn(record)
        if total == 0:
            continue
        results[filename] = {
            "total": total,
            "correct": correct,
            "accuracy": correct / total * 100,
        }
    return results


def categorize_by_bucket(results: dict[str, dict]) -> dict[str, dict]:
    """Aggregate scan_and_evaluate output by bucket label (b/m/t).

    Parses bucket from filenames like 'gold_at_b_dist1_na.jsonl' — the char
    after 'gold_at_' is the bucket label.

    Returns: {'b': {'total': int, 'correct': int, 'accuracy': float (%)}, ...}
    Accuracy is percentage (0-100).
    """
    buckets: dict[str, dict] = {
        "b": {"total": 0, "correct": 0, "accuracy": 0.0},
        "m": {"total": 0, "correct": 0, "accuracy": 0.0},
        "t": {"total": 0, "correct": 0, "accuracy": 0.0},
    }
    for filename, result in results.items():
        if result is None:
            continue
        if "gold_at_" not in filename:
            continue
        bucket = filename.split("gold_at_")[1][0]
        if bucket not in buckets:
            continue
        buckets[bucket]["total"] += result["total"]
        buckets[bucket]["correct"] += result["correct"]

    for bucket in buckets:
        t = buckets[bucket]["total"]
        c = buckets[bucket]["correct"]
        buckets[bucket]["accuracy"] = c / t * 100 if t > 0 else 0.0
    return buckets


def extract_distance_results(
    results: dict[str, dict],
) -> dict[str, dict[int, float]]:
    """Parse spread filenames to extract per-distance accuracy.

    'gold_at_b_dist3_na.jsonl' -> bucket='b', distance=3

    Returns: {bucket_label: {distance_int: accuracy_pct}}
    """
    distance_results: dict[str, dict[int, float]] = defaultdict(dict)
    for filename, result in results.items():
        if result is None:
            continue
        parts = filename.split("_")
        if len(parts) < 4 or parts[0] != "gold" or parts[1] != "at":
            continue
        bucket = parts[2][0] if parts[2] else None
        distance = None
        for part in parts:
            if part.startswith("dist"):
                try:
                    distance = int(part.replace("dist", ""))
                except ValueError:
                    pass
        if bucket and distance is not None:
            distance_results[bucket][distance] = result["accuracy"]
    return dict(distance_results)


def categorize_cross_results(
    results: dict[str, dict], condition: str
) -> dict:
    """Aggregate cross results by bucket and by (pair, local_index).

    Args:
        results: Output of scan_and_evaluate() for cross files.
        condition: 'na' or 'matched' — used for labeling only.

    Returns:
        {
            'buckets': {'b': {'total', 'correct', 'accuracy'}, ...},
            'by_idx': {'bm': {0: accuracy, 1: accuracy, ...}, ...},
        }
    """
    buckets: dict[str, dict] = {
        "b": {"total": 0, "correct": 0, "accuracy": 0.0},
        "m": {"total": 0, "correct": 0, "accuracy": 0.0},
        "t": {"total": 0, "correct": 0, "accuracy": 0.0},
    }
    by_idx: dict[str, dict[int, float]] = defaultdict(dict)

    for filename, result in results.items():
        if result is None:
            continue
        pair = extract_bucket_pair_from_filename(filename)
        local_idx = extract_local_index_from_filename(filename)
        if pair is None or local_idx is None:
            continue

        # Add totals to each individual bucket in the pair
        for bucket_char in pair:
            if bucket_char in buckets:
                buckets[bucket_char]["total"] += result["total"]
                buckets[bucket_char]["correct"] += result["correct"]

        # Track per-(pair, idx) accuracy
        pair_key = "".join(pair)
        by_idx[pair_key][local_idx] = result["accuracy"]

    # Recompute accuracy for each bucket
    for bucket in buckets:
        t = buckets[bucket]["total"]
        c = buckets[bucket]["correct"]
        buckets[bucket]["accuracy"] = c / t * 100 if t > 0 else 0.0

    return {"buckets": buckets, "by_idx": dict(by_idx)}


def load_ci_data(
    dataset: str, protocol: str, stats_csv_path: Path
) -> dict[tuple[str, str, str], tuple[float, float]]:
    """Load bootstrap CIs from CSV for error bars.

    Returns: {(model, bucket, condition): (ci_lower_pct, ci_upper_pct)}.
    Returns empty dict if CSV not found.
    CI values are converted from fractions (0-1) to percentages (0-100).
    """
    ci: dict[tuple[str, str, str], tuple[float, float]] = {}
    if not stats_csv_path.exists():
        return ci
    with open(stats_csv_path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["dataset"] == dataset and row["protocol"] == protocol:
                key = (row["model"], row["bucket"], row["condition"])
                ci[key] = (
                    float(row["ci_lower"]) * 100,
                    float(row["ci_upper"]) * 100,
                )
    return ci


def compute_label_positions(
    na_val: float, matched_val: float, unmatched_val: float
) -> tuple[float, float, float]:
    """Compute y-positions for NA / Matched / Unmatched bar-chart annotations.

    Labels start near their bars with small directional offsets (up if the
    value is at or above NA, down otherwise), then a minimum gap is enforced
    in label-space to prevent overlaps when values are close together.

    Returns: (na_y, matched_y, unmatched_y)
    """
    min_gap = 1.6
    initial_positions = {
        "na": na_val + 0.6,
        "matched": matched_val + (1.0 if matched_val >= na_val else -0.8),
        "unmatched": unmatched_val + (1.0 if unmatched_val >= na_val else -1.0),
    }

    # Enforce minimum gap by iterating in sorted order of initial positions.
    value_order = sorted(
        initial_positions.items(), key=lambda item: item[1]
    )
    label_positions: dict[str, float] = {}
    last_y: float | None = None
    for name, _pos in value_order:
        y = initial_positions[name]
        if last_y is not None and y <= last_y + min_gap:
            y = last_y + min_gap
        label_positions[name] = y
        last_y = y

    return (
        label_positions["na"],
        label_positions["matched"],
        label_positions["unmatched"],
    )


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------

_BUCKET_LETTER = {"b": "Beginning", "m": "Middle", "t": "Tail"}
_COLORS_BASE = {"b": "#8FAADC", "m": "#A8D5BA", "t": "#F4A460"}
_BLUE_COLOR = "#4169E1"
_RED_COLOR = "#DC143C"
_BUCKET_TO_NAME = {"b": "beginning", "m": "midsection", "t": "tail"}


def plot_grouped_bars(
    all_model_results: dict,
    plot_dir: Path,
    y_label: str,
    model_order: list[str],
    ci_data: dict | None = None,
    mode: str = "na-vs-matched",
) -> None:
    """Bar chart: models x buckets, NA vs Matched vs Unmatched.

    all_model_results: {model_name: {'na': bucket_dict, 'matched': bucket_dict,
        'unmatched': bucket_dict}}
    where bucket_dict = {'b': {'total', 'correct', 'accuracy'}, 'm': {...}, 't': {...}}

    ci_data: {(model, bucket_name, condition): (ci_lower_pct, ci_upper_pct)} or None
    bucket_name is full name like 'beginning', not label like 'b'
    """
    import numpy as np

    if ci_data is None:
        ci_data = {}

    models = sort_models(list(all_model_results.keys()), model_order)
    buckets = ["b", "m", "t"]

    data_na = {bucket: [] for bucket in buckets}
    data_matched = {bucket: [] for bucket in buckets}
    data_unmatched = {bucket: [] for bucket in buckets}

    for model in models:
        for bucket in buckets:
            na_acc = (
                all_model_results[model].get("na", {}).get(bucket, {}).get("accuracy", 0.0)
            )
            matched_acc = (
                all_model_results[model]
                .get("matched", {})
                .get(bucket, {})
                .get("accuracy", 0.0)
            )
            unmatched_acc = (
                all_model_results[model]
                .get("unmatched", {})
                .get(bucket, {})
                .get("accuracy", 0.0)
            )
            data_na[bucket].append(na_acc)
            data_matched[bucket].append(matched_acc)
            data_unmatched[bucket].append(unmatched_acc)

    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 6))

    if mode == "na-only":
        for i, bucket in enumerate(buckets):
            offset = (i - 1) * width
            bar = ax.bar(
                x + offset,
                data_na[bucket],
                width,
                label=_BUCKET_LETTER[bucket],
                color=_COLORS_BASE[bucket],
                alpha=0.8,
                edgecolor="black",
                linewidth=0.5,
            )
            for j, rect in enumerate(bar):
                height = rect.get_height()
                if height > 0:
                    ax.text(
                        rect.get_x() + rect.get_width() / 2.0,
                        height,
                        f"{data_na[bucket][j]:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                        weight="bold",
                    )
        filename = "neoqa_na_accuracy_by_bucket.png"

    elif mode == "na-vs-matched":
        # Pre-compute y_min so bars start from the axis baseline (not 0),
        # keeping the overlaid design correct when the axis doesn't start at 0.
        all_accs_precheck = []
        for b in buckets:
            all_accs_precheck.extend(data_na[b])
            all_accs_precheck.extend(data_matched[b])
            all_accs_precheck.extend(data_unmatched[b])
        bar_baseline = (
            max(0.0, min(all_accs_precheck) - 5) if all_accs_precheck else 0.0
        )

        for i, bucket in enumerate(buckets):
            offset = (i - 1) * width

            for j in range(len(models)):
                bar_x = x[j] + offset
                na_val = data_na[bucket][j]
                matched_val = data_matched[bucket][j]
                unmatched_val = data_unmatched[bucket][j]

                # Three overlaid bars from bar_baseline → value at the same x.
                # Each bar's top edge directly shows its accuracy.
                # zorder: tallest in back, shortest in front (shorter bars
                # are drawn on top so their top edge is visible).
                conditions = [
                    ("na", na_val, _COLORS_BASE[bucket], 0.85,
                     f"NA - {_BUCKET_LETTER[bucket]}" if j == 0 else ""),
                    ("matched", matched_val, _BLUE_COLOR, 0.85,
                     "Matched" if i == 0 and j == 0 else ""),
                    ("unmatched", unmatched_val, _RED_COLOR, 0.85,
                     "Unmatched" if i == 0 and j == 0 else ""),
                ]
                sorted_conds = sorted(conditions, key=lambda c: -c[1])
                for z_idx, (_cond, val, color, alpha, label) in enumerate(
                    sorted_conds
                ):
                    height = max(0.0, val - bar_baseline)
                    ax.bar(
                        bar_x,
                        height,
                        width,
                        bottom=bar_baseline,
                        label=label,
                        color=color,
                        alpha=alpha,
                        edgecolor="black",
                        linewidth=0.8,
                        zorder=2 + z_idx,
                    )

                # Error bars and labels share a horizontal offset per
                # condition so each number sits above its own error bar.
                err_dx = width * 0.25
                na_dx, matched_dx, unmatched_dx = -err_dx, 0.0, err_dx

                # Text labels with auto spacing (zorder above bars)
                na_label_y, matched_label_y, unmatched_label_y = compute_label_positions(
                    na_val, matched_val, unmatched_val
                )
                label_zorder = 10
                ax.text(
                    bar_x + na_dx,
                    na_label_y,
                    f"{na_val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color="white",
                    weight="bold",
                    zorder=label_zorder,
                    path_effects=[path_effects.withStroke(linewidth=2, foreground="black")],
                )
                ax.text(
                    bar_x + matched_dx,
                    matched_label_y,
                    f"{matched_val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color=_BLUE_COLOR,
                    weight="bold",
                    zorder=label_zorder,
                    path_effects=[path_effects.withStroke(linewidth=2, foreground="white")],
                )
                ax.text(
                    bar_x + unmatched_dx,
                    unmatched_label_y,
                    f"{unmatched_val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color=_RED_COLOR,
                    weight="bold",
                    zorder=label_zorder,
                    path_effects=[path_effects.withStroke(linewidth=2, foreground="white")],
                )

                # Error bars (bootstrap 95% CI). Each condition is offset
                # horizontally within the bar so the caps don't overlap when
                # NA/Matched/Unmatched values are close together.
                bname = _BUCKET_TO_NAME[bucket]
                model = models[j]
                for cond, val, ecolor, dx in [
                    ("na", na_val, "black", -err_dx),
                    ("matched", matched_val, "black", 0.0),
                    ("unmatched", unmatched_val, "black", err_dx),
                ]:
                    ci_key = (model, bname, cond)
                    if ci_key in ci_data:
                        lo, hi = ci_data[ci_key]
                        yerr_lo = max(0, val - lo)
                        yerr_hi = max(0, hi - val)
                        ax.errorbar(
                            bar_x + dx,
                            val,
                            yerr=[[yerr_lo], [yerr_hi]],
                            fmt="none",
                            capsize=2,
                            ecolor=ecolor,
                            linewidth=1.0,
                            alpha=0.9,
                            zorder=9,
                        )

        filename = "spread_matched_vs_na.png"
    else:
        raise ValueError(f"Invalid mode: {mode}. Must be 'na-only' or 'na-vs-matched'")

    ax.set_ylabel(y_label, fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=0, ha="center")

    if mode == "na-vs-matched":
        handles, labels = ax.get_legend_handles_labels()
        na_handles, na_labels, cond_handles, cond_labels = [], [], [], []
        for handle, label in zip(handles, labels):
            if label.startswith("NA -"):
                na_handles.append(handle)
                na_labels.append(label)
            elif label in ["Matched", "Unmatched"]:
                cond_handles.append(handle)
                cond_labels.append(label)
        legend1 = ax.legend(
            na_handles, na_labels, loc="upper left", ncol=3, fontsize=9, frameon=True
        )
        ax.add_artist(legend1)
        ax.legend(
            cond_handles,
            cond_labels,
            loc="upper left",
            bbox_to_anchor=(0, 0.92),
            ncol=2,
            fontsize=9,
            frameon=True,
        )
    else:
        ax.legend(loc="upper left", ncol=3, fontsize=9)

    all_accs = []
    for bucket in buckets:
        all_accs.extend(data_na[bucket])
        if mode == "na-vs-matched":
            all_accs.extend(data_matched[bucket])
            all_accs.extend(data_unmatched[bucket])
    # Auto-fit y range to the actual data with a 5-pt pad; floor at 0 so
    # negative axes don't appear when values are low.
    if all_accs:
        y_min = max(0.0, min(all_accs) - 5)
        y_max = max(all_accs) + 5
    else:
        y_min, y_max = 0, 100
    ax.set_ylim(y_min, y_max)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()
    plot_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_dir / filename, dpi=300, bbox_inches="tight")
    plt.close()


def plot_scatter_lines(
    all_model_results: dict,
    results_dir: Path,
    plot_dir: Path,
    y_label: str,
    model_order: list[str],
    evaluate_fn: Callable[[dict], int] | None = None,
    mode: str = "na-vs-matched",
) -> None:
    """3-subplot line plot: accuracy vs distance, one subplot per bucket.

    all_model_results: same structure as plot_grouped_bars
    results_dir: used to re-scan files for per-distance data
    evaluate_fn: record evaluator for re-scanning; defaults to MCQ if None
    """
    if evaluate_fn is None:
        evaluate_fn = lambda r: int(bool(r.get("correct", False)))  # noqa: E731

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    buckets = ["b", "m", "t"]
    bucket_names = {"b": "Beginning", "m": "Middle", "t": "Tail"}
    distances = [1, 2, 3, 4, 5]
    global_accs: list[float] = []

    models = sort_models(list(all_model_results.keys()), model_order)
    if len(models) == 0:
        print("Warning: No models found!")
        return

    colors = plt.cm.tab10(range(len(models)))
    model_colors = {model: colors[i] for i, model in enumerate(models)}

    for bucket_idx, bucket in enumerate(buckets):
        ax = axes[bucket_idx]

        for model in models:
            na_accuracies: list[float] = []
            matched_accuracies: list[float] = []
            na_has_data = False
            matched_has_data = False

            model_dir = results_dir / model

            if model_dir.exists():
                results_na = scan_and_evaluate(model_dir, condition="na", evaluate_fn=evaluate_fn)
                na_distance_data = extract_distance_results(results_na)

                matched_distance_data: dict = {}
                if mode == "na-vs-matched":
                    results_matched = scan_and_evaluate(
                        model_dir, condition="matched", evaluate_fn=evaluate_fn
                    )
                    matched_distance_data = extract_distance_results(results_matched)

                bucket_na_data = na_distance_data.get(bucket, {})
                bucket_matched_data = (
                    matched_distance_data.get(bucket, {}) if mode == "na-vs-matched" else {}
                )
                for dist in distances:
                    if dist in bucket_na_data:
                        na_acc = bucket_na_data[dist]
                        na_has_data = True
                        global_accs.append(na_acc)
                    else:
                        na_acc = 0.0
                    na_accuracies.append(na_acc)

                    if mode == "na-vs-matched":
                        if dist in bucket_matched_data:
                            matched_acc = bucket_matched_data[dist]
                            matched_has_data = True
                            global_accs.append(matched_acc)
                        else:
                            matched_acc = 0.0
                        matched_accuracies.append(matched_acc)
            else:
                print(f"Warning: Model directory not found: {model_dir}")
                na_accuracies = [0.0] * len(distances)
                if mode == "na-vs-matched":
                    matched_accuracies = [0.0] * len(distances)

            if na_has_data:
                ax.plot(
                    distances,
                    na_accuracies,
                    marker="o",
                    label=model,
                    color=model_colors[model],
                    linewidth=2.5,
                    markersize=6,
                    linestyle="-",
                    alpha=0.9,
                )
                if mode == "na-vs-matched" and matched_has_data:
                    ax.plot(
                        distances,
                        matched_accuracies,
                        marker="s",
                        color=model_colors[model],
                        linewidth=1.5,
                        markersize=4,
                        linestyle="--",
                        alpha=0.5,
                        label="_nolegend_",
                    )
                    ax.fill_between(
                        distances,
                        matched_accuracies,
                        na_accuracies,
                        color=model_colors[model],
                        alpha=0.15,
                    )

        ax.set_xlabel(bucket_names[bucket], fontsize=14)
        if bucket_idx == 0:
            ax.set_ylabel(y_label, fontsize=14)
        ax.set_xticks(distances)
        ax.tick_params(axis="both", labelsize=12)
        ax.grid(True, alpha=0.3, linestyle="--")

    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    sorted_handles = []
    sorted_labels = []
    for model in models:
        if model in by_label:
            sorted_handles.append(by_label[model])
            sorted_labels.append(model)

    fig.legend(
        sorted_handles,
        sorted_labels,
        loc="lower center",
        ncol=len(sorted_handles),
        bbox_to_anchor=(0.5, 0.02),
        fontsize=14,
        frameon=True,
    )

    if global_accs:
        y_min = min(global_accs) - 5
        y_max = max(global_accs) + 5
    else:
        y_min, y_max = 0, 100
    for axis in axes:
        axis.set_ylim(y_min, y_max)

    plt.tight_layout(rect=[0, 0.11, 1, 0.98])
    plot_dir.mkdir(parents=True, exist_ok=True)
    filename = "spread_distance.png"
    plt.savefig(plot_dir / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved scatter-line plot to {plot_dir / filename}")


_PAIR_ORDER = ["bm", "mt", "bt"]
_PAIR_LABELS = {"bm": "Beginning-Middle", "mt": "Middle-Tail", "bt": "Beginning-Tail"}
_PAIR_COLORS = {"bm": "#8FAADC", "mt": "#A8D5BA", "bt": "#F4A460"}


def plot_cross_by_bucket(
    all_model_results: dict,
    plot_dir: Path,
    y_label: str,
    model_order: list[str],
    ci_data: dict | None = None,
    filename: str = "cross_matched_vs_na.png",
    unmatched_field: str = "unmatched_per_pair",
) -> None:
    """Bar chart for cross results: models x pairs (bm/mt/bt).

    Each bar represents one bucket pair, pooled across:
    - NA / Matched: all 6 local indices of that pair
    - Unmatched: pooled variants selected by the caller via unmatched_field
      (by default all 3 variants; can also be restricted to random-only or
      mirrored-only by filling the field with different pooled accuracies).

    all_model_results: {model: {'na_per_pair': {'bm': acc, 'mt': acc, 'bt': acc},
                                 'matched_per_pair': {...},
                                 <unmatched_field>: {...}}}
    where each acc is a percentage (0-100).
    """
    import numpy as np

    if ci_data is None:
        ci_data = {}

    models = sort_models(list(all_model_results.keys()), model_order)

    data_na = {pair: [] for pair in _PAIR_ORDER}
    data_matched = {pair: [] for pair in _PAIR_ORDER}
    data_unmatched = {pair: [] for pair in _PAIR_ORDER}

    for model in models:
        model_data = all_model_results[model]
        na_per_pair = model_data.get("na_per_pair", {})
        matched_per_pair = model_data.get("matched_per_pair", {})
        unmatched_per_pair = model_data.get(unmatched_field, {})

        for pair in _PAIR_ORDER:
            data_na[pair].append(na_per_pair.get(pair, 0.0))
            data_matched[pair].append(matched_per_pair.get(pair, 0.0))
            data_unmatched[pair].append(unmatched_per_pair.get(pair, 0.0))

    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 6))

    # Pre-compute bar baseline so overlaid bars start at the axis baseline,
    # not zero.
    all_accs_precheck = []
    for p in _PAIR_ORDER:
        all_accs_precheck.extend(data_na[p])
        all_accs_precheck.extend(data_matched[p])
        all_accs_precheck.extend(data_unmatched[p])
    bar_baseline = (
        max(0.0, min(all_accs_precheck) - 5) if all_accs_precheck else 0.0
    )

    for i, pair in enumerate(_PAIR_ORDER):
        offset = (i - 1) * width

        for j in range(len(models)):
            bar_x = x[j] + offset
            na_val = data_na[pair][j]
            matched_val = data_matched[pair][j]
            unmatched_val = data_unmatched[pair][j]

            # Three overlaid bars from bar_baseline → value.
            # zorder: tallest in back, shortest in front.
            conditions = [
                ("na", na_val, _PAIR_COLORS[pair], 0.85,
                 f"NA - {_PAIR_LABELS[pair]}" if j == 0 else ""),
                ("matched", matched_val, _BLUE_COLOR, 0.85,
                 "Matched" if i == 0 and j == 0 else ""),
                ("unmatched", unmatched_val, _RED_COLOR, 0.85,
                 "Unmatched" if i == 0 and j == 0 else ""),
            ]
            sorted_conds = sorted(conditions, key=lambda c: -c[1])
            for z_idx, (_cond, val, color, alpha, label) in enumerate(
                sorted_conds
            ):
                height = max(0.0, val - bar_baseline)
                ax.bar(
                    bar_x,
                    height,
                    width,
                    bottom=bar_baseline,
                    label=label,
                    color=color,
                    alpha=alpha,
                    edgecolor="black",
                    linewidth=0.8,
                    zorder=2 + z_idx,
                )

            # Error bars and labels share a horizontal offset per condition
            # so each number sits above its own error bar.
            err_dx = width * 0.25
            na_dx, matched_dx, unmatched_dx = -err_dx, 0.0, err_dx

            # Text labels (zorder above bars)
            na_label_y, matched_label_y, unmatched_label_y = compute_label_positions(
                na_val, matched_val, unmatched_val
            )
            label_zorder = 10
            ax.text(
                bar_x + na_dx,
                na_label_y,
                f"{na_val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color="white",
                weight="bold",
                zorder=label_zorder,
                path_effects=[path_effects.withStroke(linewidth=2, foreground="black")],
            )
            ax.text(
                bar_x + matched_dx,
                matched_label_y,
                f"{matched_val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color=_BLUE_COLOR,
                weight="bold",
                zorder=label_zorder,
                path_effects=[path_effects.withStroke(linewidth=2, foreground="white")],
            )
            ax.text(
                bar_x + unmatched_dx,
                unmatched_label_y,
                f"{unmatched_val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color=_RED_COLOR,
                weight="bold",
                zorder=label_zorder,
                path_effects=[path_effects.withStroke(linewidth=2, foreground="white")],
            )

            # Error bars (bootstrap 95% CI) - ci keyed by pair label (bm/mt/bt).
            model = models[j]
            for cond, val, ecolor, dx in [
                ("na", na_val, "black", -err_dx),
                ("matched", matched_val, "black", 0.0),
                ("unmatched", unmatched_val, "black", err_dx),
            ]:
                ci_key = (model, pair, cond)
                if ci_key in ci_data:
                    lo, hi = ci_data[ci_key]
                    yerr_lo = max(0, val - lo)
                    yerr_hi = max(0, hi - val)
                    ax.errorbar(
                        bar_x + dx,
                        val,
                        yerr=[[yerr_lo], [yerr_hi]],
                        fmt="none",
                        capsize=2,
                        ecolor=ecolor,
                        linewidth=1.0,
                        alpha=0.9,
                        zorder=9,
                    )

    ax.set_ylabel(y_label, fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=0, ha="center")

    handles, labels = ax.get_legend_handles_labels()
    na_handles, na_labels, cond_handles, cond_labels = [], [], [], []
    for handle, label in zip(handles, labels):
        if label.startswith("NA -"):
            na_handles.append(handle)
            na_labels.append(label)
        elif label in ["Matched", "Unmatched"]:
            cond_handles.append(handle)
            cond_labels.append(label)
    legend1 = ax.legend(
        na_handles, na_labels, loc="upper left", ncol=3, fontsize=9, frameon=True
    )
    ax.add_artist(legend1)
    ax.legend(
        cond_handles,
        cond_labels,
        loc="upper left",
        bbox_to_anchor=(0, 0.92),
        ncol=2,
        fontsize=9,
        frameon=True,
    )

    all_accs = []
    for pair in _PAIR_ORDER:
        all_accs.extend(data_na[pair])
        all_accs.extend(data_matched[pair])
        all_accs.extend(data_unmatched[pair])
    # Auto-fit y range to the actual data with a 5-pt pad; floor at 0.
    if all_accs:
        y_min = max(0.0, min(all_accs) - 5)
        y_max = max(all_accs) + 5
    else:
        y_min, y_max = 0, 100
    ax.set_ylim(y_min, y_max)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()
    plot_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_dir / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved cross matched vs NA plot to {plot_dir / filename}")


def plot_cross_by_index(
    all_model_results: dict,
    plot_dir: Path,
    y_label: str,
    model_order: list[str],
) -> None:
    """3-subplot line plot: accuracy vs local_index, one subplot per pair (bm/mt/bt).

    all_model_results: {model: {'na_by_idx': {'bm': {0: acc, ...}, ...},
        'matched_by_idx': {...}}}
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    bucket_pairs = [("b", "m"), ("m", "t"), ("b", "t")]
    pair_labels = {"bm": "Beginning-Middle", "mt": "Middle-Tail", "bt": "Beginning-Tail"}
    pair_names = ["bm", "mt", "bt"]
    global_accs: list[float] = []

    models = sort_models(list(all_model_results.keys()), model_order)
    if len(models) == 0:
        print("Warning: No models found!")
        return

    observed: set[int] = set()
    for model in models:
        model_data = all_model_results[model]
        for pair_name in pair_names:
            observed.update(model_data.get("na_by_idx", {}).get(pair_name, {}).keys())
            observed.update(
                model_data.get("matched_by_idx", {}).get(pair_name, {}).keys()
            )
    local_indices = sorted(observed)
    if not local_indices:
        print("Warning: No cross local-idx data to plot!")
        return

    colors = plt.cm.tab10(range(len(models)))
    model_colors = {model: colors[i] for i, model in enumerate(models)}

    for pair_idx, (_bucket1, _bucket2) in enumerate(bucket_pairs):
        ax = axes[pair_idx]
        pair_name = pair_names[pair_idx]

        for model in models:
            model_data = all_model_results[model]
            na_idx_data = model_data.get("na_by_idx", {}).get(pair_name, {})
            matched_idx_data = model_data.get("matched_by_idx", {}).get(pair_name, {})

            na_xs = [idx for idx in local_indices if idx in na_idx_data]
            na_ys = [na_idx_data[idx] for idx in na_xs]
            matched_xs = [idx for idx in local_indices if idx in matched_idx_data]
            matched_ys = [matched_idx_data[idx] for idx in matched_xs]

            if na_ys:
                global_accs.extend(na_ys)
                ax.plot(
                    na_xs,
                    na_ys,
                    marker="o",
                    label=model,
                    color=model_colors[model],
                    linewidth=2.5,
                    markersize=6,
                    linestyle="-",
                    alpha=0.9,
                )
                if matched_ys:
                    global_accs.extend(matched_ys)
                    ax.plot(
                        matched_xs,
                        matched_ys,
                        marker="s",
                        color=model_colors[model],
                        linewidth=1.5,
                        markersize=4,
                        linestyle="--",
                        alpha=0.5,
                        label="_nolegend_",
                    )
                    if na_xs == matched_xs:
                        ax.fill_between(
                            na_xs,
                            matched_ys,
                            na_ys,
                            color=model_colors[model],
                            alpha=0.15,
                        )

        ax.set_xlabel(pair_labels[pair_name], fontsize=14)
        if pair_idx == 0:
            ax.set_ylabel(y_label, fontsize=14)
        ax.set_xticks(local_indices)
        ax.tick_params(axis="both", labelsize=12)
        ax.grid(True, alpha=0.3, linestyle="--")

    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    sorted_handles = []
    sorted_labels = []
    for model in models:
        if model in by_label:
            sorted_handles.append(by_label[model])
            sorted_labels.append(model)

    fig.legend(
        sorted_handles,
        sorted_labels,
        loc="lower center",
        ncol=len(sorted_handles),
        bbox_to_anchor=(0.5, 0.02),
        fontsize=14,
        frameon=True,
    )

    if global_accs:
        y_min = min(global_accs) - 5
        y_max = max(global_accs) + 5
    else:
        y_min, y_max = 0, 100
    for axis in axes:
        axis.set_ylim(y_min, y_max)

    plt.tight_layout(rect=[0, 0.11, 1, 0.98])
    plot_dir.mkdir(parents=True, exist_ok=True)
    filename = "cross_local_idx.png"
    plt.savefig(plot_dir / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved cross accuracy vs local-idx plot to {plot_dir / filename}")


UNMATCHED_VARIANT_ALIASES = {
    "gold1": "Gold1 Mirror",
    "gold2": "Gold2 Mirror",
    "random": "Random Foil",
}
_UNMATCHED_PAIR_ORDER = ["bm", "mt", "bt"]
_UNMATCHED_PAIR_LABELS = {
    "bm": "Beginning-Middle",
    "mt": "Middle-Tail",
    "bt": "Beginning-Tail",
}


def _extract_unmatched_variant(filename: str) -> str | None:
    """Parse the unmatched variant tag from a cross filename.

    e.g. 'gold_pair_bm_idx0_unmatched_gold1_tailmirror.jsonl' -> 'gold1'
    """
    if "_unmatched_" not in filename:
        return None
    remainder = filename.split("_unmatched_", 1)[1]
    for variant in UNMATCHED_VARIANT_ALIASES:
        if remainder.startswith(variant):
            return variant
    return None


def categorize_unmatched_variants(results: dict[str, dict]) -> dict:
    """Aggregate unmatched cross results by (pair, variant, local_index).

    Returns: {pair: {variant: {idx: accuracy_pct}}}
    where pair is in {'bm', 'mt', 'bt'} and variant in {'gold1', 'gold2', 'random'}.
    Only indices actually observed in the data are included (sparse-friendly).
    """
    agg: dict = {
        pair: {var: {} for var in UNMATCHED_VARIANT_ALIASES}
        for pair in _UNMATCHED_PAIR_ORDER
    }

    for filename, stats in results.items():
        if not stats:
            continue
        pair_tuple = extract_bucket_pair_from_filename(filename)
        idx = extract_local_index_from_filename(filename)
        variant = _extract_unmatched_variant(filename)
        if pair_tuple is None or idx is None or variant is None:
            continue
        pair = "".join(pair_tuple)
        if pair not in agg or variant not in agg[pair]:
            continue
        cell = agg[pair][variant].setdefault(idx, {"total": 0, "correct": 0})
        cell["total"] += stats["total"]
        cell["correct"] += stats["correct"]

    out: dict = {}
    for pair in _UNMATCHED_PAIR_ORDER:
        out[pair] = {}
        for variant in UNMATCHED_VARIANT_ALIASES:
            out[pair][variant] = {
                idx: 100.0 * cell["correct"] / cell["total"]
                for idx, cell in sorted(agg[pair][variant].items())
                if cell["total"]
            }
    return out


def plot_cross_unmatched_variants(
    all_model_variants: dict,
    plot_dir: Path,
    y_label: str,
    model_order: list[str],
) -> None:
    """3x3 grid: rows are bucket pairs, columns are unmatched variants.

    Each subplot shows accuracy vs local_index (0-5), one line per model.

    all_model_variants: {model: {pair: {variant: {idx: accuracy_pct}}}}
    """
    models = sort_models(list(all_model_variants.keys()), model_order)
    if not models:
        print("Warning: No models found for unmatched variants plot!")
        return

    colors = plt.cm.tab10(range(len(models)))
    model_colors = dict(zip(models, colors))

    observed: set[int] = set()
    for model in models:
        for pair in _UNMATCHED_PAIR_ORDER:
            for variant in UNMATCHED_VARIANT_ALIASES:
                observed.update(all_model_variants[model][pair][variant].keys())
    local_indices = sorted(observed)
    if not local_indices:
        print("Warning: No unmatched variant data to plot!")
        return

    fig, axes = plt.subplots(
        nrows=len(_UNMATCHED_PAIR_ORDER),
        ncols=len(UNMATCHED_VARIANT_ALIASES),
        figsize=(18, 10),
        sharex=True,
        sharey=True,
    )
    global_accs: list[float] = []

    variants = list(UNMATCHED_VARIANT_ALIASES.keys())

    for row, pair in enumerate(_UNMATCHED_PAIR_ORDER):
        for col, variant in enumerate(variants):
            ax = axes[row, col]
            for model in models:
                per_idx = all_model_variants[model][pair][variant]
                xs = [idx for idx in local_indices if idx in per_idx]
                ys = [per_idx[idx] for idx in xs]
                if not ys:
                    continue
                global_accs.extend(ys)
                ax.plot(
                    xs,
                    ys,
                    marker="o",
                    linewidth=2,
                    color=model_colors[model],
                    label=model if (row == 0 and col == 0) else "_nolegend_",
                )
            ax.set_title(
                f"{_UNMATCHED_PAIR_LABELS[pair]} - {UNMATCHED_VARIANT_ALIASES[variant]}",
                fontsize=12,
            )
            ax.set_xticks(local_indices)
            if col == 0:
                ax.set_ylabel(y_label)
            ax.grid(alpha=0.3, linestyle="--")

    if global_accs:
        y_min = min(global_accs) - 5
        y_max = max(global_accs) + 5
    else:
        y_min, y_max = 0, 100
    for axis in axes.flatten():
        axis.set_ylim(y_min, y_max)

    axes[-1, 1].set_xlabel("Local Index", fontsize=12)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=len(models),
    )
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plot_dir.mkdir(parents=True, exist_ok=True)
    filename = "cross_unmatched_variants.png"
    fig.savefig(plot_dir / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved cross unmatched variants plot to {plot_dir / filename}")

"""Cross-bucket analysis: bar charts by pair + line plots by local index."""
from __future__ import annotations

import logging
from pathlib import Path

from src.analyze.compute_stats import CROSS_PAIRS, _cross_files, _pool_scores
from src.analyze.core import (
    categorize_cross_results,
    categorize_unmatched_variants,
    load_ci_data,
    plot_cross_by_bucket,
    plot_cross_by_index,
    plot_cross_unmatched_variants,
    scan_and_evaluate,
)
from src.analyze.datasets import get_evaluator

logger = logging.getLogger(__name__)


def _pair_accuracy(scores: list[int]) -> float:
    """Return accuracy as percentage from a pooled score list."""
    if not scores:
        return 0.0
    return 100.0 * sum(scores) / len(scores)


def _pool_unmatched_subset_per_pair(
    model_dir: Path, evaluate_fn, suffix_filter,
) -> dict[str, float]:
    """Pool a subset of unmatched variants per pair.

    suffix_filter: callable(str) -> bool; selects which suffixes to include.
    Returns: {pair_label: accuracy_pct}
    """
    out: dict[str, float] = {}
    for pair_dir, (pair_label, unmatched_suffixes) in CROSS_PAIRS.items():
        pooled: list[int] = []
        for sfx in unmatched_suffixes:
            if not suffix_filter(sfx):
                continue
            files = _cross_files(model_dir, pair_dir, pair_label, sfx)
            pooled.extend(_pool_scores(files, evaluate_fn))
        out[pair_label] = _pair_accuracy(pooled)
    return out


def _pool_unmatched_per_pair(
    model_dir: Path, evaluate_fn,
) -> dict[str, float]:
    """Pool all 3 unmatched variants per pair (gold1 + gold2 mirror + random).

    Matches compute_stats.py. Returns: {pair_label: accuracy_pct}
    """
    return _pool_unmatched_subset_per_pair(model_dir, evaluate_fn, lambda s: True)


def _pool_unmatched_random_per_pair(
    model_dir: Path, evaluate_fn,
) -> dict[str, float]:
    """Pool only the random unmatched variant per pair.

    Returns: {pair_label: accuracy_pct}
    """
    return _pool_unmatched_subset_per_pair(
        model_dir, evaluate_fn, lambda s: "random" in s
    )


def _pool_unmatched_mirrored_per_pair(
    model_dir: Path, evaluate_fn,
) -> dict[str, float]:
    """Pool only the mirrored unmatched variants (gold1 + gold2) per pair.

    Returns: {pair_label: accuracy_pct}
    """
    return _pool_unmatched_subset_per_pair(
        model_dir, evaluate_fn, lambda s: "mirror" in s
    )


def _pool_na_matched_per_pair(
    model_dir: Path, evaluate_fn, suffix: str,
) -> dict[str, float]:
    """Pool all 6 local indices per pair for na or matched.

    Returns: {pair_label: accuracy_pct}
    """
    out: dict[str, float] = {}
    for pair_dir, (pair_label, _) in CROSS_PAIRS.items():
        files = _cross_files(model_dir, pair_dir, pair_label, suffix)
        scores = _pool_scores(files, evaluate_fn)
        out[pair_label] = _pair_accuracy(scores)
    return out


def run(
    dataset_name: str,
    dataset_config: dict,
    global_config: dict,
    model_filter: str | None = None,
    output_dir: str | None = None,
    force: bool = False,
) -> dict:
    """Run cross-bucket analysis for a dataset."""
    analysis = dataset_config.get("analysis", {})
    if "cross" not in analysis.get("experiments", []):
        logger.info("Skipping cross for %s", dataset_name)
        return {}

    dataset_type = dataset_config["type"]
    evaluate_fn = get_evaluator(dataset_type)
    y_label = analysis.get("y_label", "Accuracy (%)")
    model_order = global_config.get("models", [])
    models_to_run = dataset_config.get("models", model_order)

    path_template = dataset_config["path_template"]
    plots_dir = Path(
        output_dir
        or global_config.get("analysis", {})
        .get("plots_dir", "results_analysis/plots/{dataset}")
        .format(dataset=dataset_name)
    )
    plots_dir.mkdir(parents=True, exist_ok=True)

    stats_dir = Path(
        global_config.get("analysis", {}).get("stats_dir", "results_analysis/stats")
    )
    ci_data = load_ci_data(
        dataset_name, "cross", stats_dir / "stats_bootstrap_ci.csv"
    )

    all_model_results = {}
    all_unmatched_variants = {}

    for model in models_to_run:
        if model_filter and model != model_filter:
            continue
        cross_dir = Path(path_template.format(experiment="cross", model=model))
        if not cross_dir.exists():
            logger.warning("Missing cross dir: %s", cross_dir)
            continue

        logger.info("Scanning %s / %s cross", dataset_name, model)

        # For the line plot (accuracy vs local idx), we still use scan + categorize
        results_na = scan_and_evaluate(cross_dir, "na", evaluate_fn)
        results_matched = scan_and_evaluate(cross_dir, "matched", evaluate_fn)
        results_unmatched = scan_and_evaluate(cross_dir, "unmatched", evaluate_fn)

        cat_na = categorize_cross_results(results_na, "na")
        cat_matched = categorize_cross_results(results_matched, "matched")

        # For the bar chart, use the same per-pair pooling as compute_stats.py
        # so the plot exactly matches stats_bootstrap_ci.csv values.
        na_per_pair = _pool_na_matched_per_pair(cross_dir, evaluate_fn, "na")
        matched_per_pair = _pool_na_matched_per_pair(cross_dir, evaluate_fn, "matched")
        unmatched_per_pair = _pool_unmatched_per_pair(cross_dir, evaluate_fn)
        unmatched_random_per_pair = _pool_unmatched_random_per_pair(
            cross_dir, evaluate_fn
        )
        unmatched_mirrored_per_pair = _pool_unmatched_mirrored_per_pair(
            cross_dir, evaluate_fn
        )

        all_model_results[model] = {
            "na_per_pair": na_per_pair,
            "matched_per_pair": matched_per_pair,
            "unmatched_per_pair": unmatched_per_pair,
            "unmatched_random_per_pair": unmatched_random_per_pair,
            "unmatched_mirrored_per_pair": unmatched_mirrored_per_pair,
            "na_by_idx": cat_na["by_idx"],
            "matched_by_idx": cat_matched["by_idx"],
        }

        if results_unmatched:
            all_unmatched_variants[model] = categorize_unmatched_variants(
                results_unmatched
            )

    if not all_model_results:
        logger.warning("No models found for %s cross", dataset_name)
        return {}

    # Three flavors of the cross bar chart, differing only in which
    # unmatched variants are pooled for the red bar.
    plot_cross_by_bucket(
        all_model_results,
        plots_dir,
        y_label,
        model_order,
        ci_data=ci_data,
        filename="cross_matched_vs_na.png",
        unmatched_field="unmatched_per_pair",
    )
    plot_cross_by_bucket(
        all_model_results,
        plots_dir,
        y_label,
        model_order,
        ci_data=None,  # stats CSV only has pooled CIs; omit error bars here
        filename="cross_matched_vs_na_random.png",
        unmatched_field="unmatched_random_per_pair",
    )
    plot_cross_by_bucket(
        all_model_results,
        plots_dir,
        y_label,
        model_order,
        ci_data=None,
        filename="cross_matched_vs_na_mirrored.png",
        unmatched_field="unmatched_mirrored_per_pair",
    )
    plot_cross_by_index(all_model_results, plots_dir, y_label, model_order)

    if all_unmatched_variants:
        plot_cross_unmatched_variants(
            all_unmatched_variants, plots_dir, y_label, model_order
        )

    logger.info("Cross plots saved to %s", plots_dir)
    return all_model_results

"""Spread analysis: bar charts by bucket + scatter lines by distance."""
from __future__ import annotations

import logging
from pathlib import Path

from src.analyze.core import (
    categorize_by_bucket,
    load_ci_data,
    plot_grouped_bars,
    plot_scatter_lines,
    scan_and_evaluate,
)
from src.analyze.datasets import get_evaluator

logger = logging.getLogger(__name__)


def run(
    dataset_name: str,
    dataset_config: dict,
    global_config: dict,
    model_filter: str | None = None,
    output_dir: str | None = None,
    force: bool = False,
) -> dict:
    """Run spread analysis for a dataset.

    Returns: {model: {bucket_label: {condition: {total, correct, accuracy}}}}
    """
    analysis = dataset_config.get("analysis", {})
    if "spread" not in analysis.get("experiments", []):
        logger.info("Skipping spread for %s (not in analysis.experiments)", dataset_name)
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
    ci_data = load_ci_data(dataset_name, "spread", stats_dir / "stats_bootstrap_ci.csv")

    all_model_results = {}
    all_accuracy_data = {}

    for model in models_to_run:
        if model_filter and model != model_filter:
            continue
        spread_dir = Path(path_template.format(experiment="spread", model=model))
        if not spread_dir.exists():
            logger.warning("Missing spread dir: %s", spread_dir)
            continue

        logger.info("Scanning %s / %s spread", dataset_name, model)

        results_na = scan_and_evaluate(spread_dir, "na", evaluate_fn)
        results_matched = scan_and_evaluate(spread_dir, "matched", evaluate_fn)
        results_unmatched = scan_and_evaluate(spread_dir, "unmatched", evaluate_fn)

        cat_na = categorize_by_bucket(results_na)
        cat_matched = categorize_by_bucket(results_matched)
        cat_unmatched = categorize_by_bucket(results_unmatched)

        all_model_results[model] = {
            "na": cat_na,
            "matched": cat_matched,
            "unmatched": cat_unmatched,
        }

        # Store for integration test comparison
        for cond_name, cat in [("na", cat_na), ("matched", cat_matched), ("unmatched", cat_unmatched)]:
            for bl in ("b", "m", "t"):
                all_accuracy_data.setdefault(model, {}).setdefault(bl, {})[cond_name] = {
                    "total": cat[bl]["total"],
                    "correct": cat[bl]["correct"],
                    "accuracy": cat[bl]["accuracy"],
                }

    if not all_model_results:
        logger.warning("No models found for %s spread", dataset_name)
        return all_accuracy_data

    # For scatter lines, we need the root spread dir (without model)
    # e.g. "results/neoqa/same_timeline/spread" — one level above model dirs
    first_model = models_to_run[0] if models_to_run else ""
    spread_root = Path(path_template.format(experiment="spread", model=first_model)).parent

    plot_grouped_bars(
        all_model_results, plots_dir, y_label, model_order, ci_data=ci_data
    )
    plot_scatter_lines(
        all_model_results, spread_root, plots_dir, y_label, model_order,
        evaluate_fn=evaluate_fn,
    )

    logger.info("Spread plots saved to %s", plots_dir)
    return all_accuracy_data

"""CLI entry point for the unified analysis pipeline.

Usage:
    python -m src.analyze --dataset neoqa --analysis spread
    python -m src.analyze --dataset all --analysis all
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from src.analyze import plot_spread, plot_cross, plot_multihop, compute_stats

logger = logging.getLogger(__name__)

ANALYSIS_COMMANDS = {
    "spread": plot_spread,
    "cross": plot_cross,
    "multihop": plot_multihop,
    "stats": compute_stats,
}


def load_config(config_path: Path | None = None) -> dict:
    if config_path is None:
        config_path = Path("config/evaluate.yaml")
    with open(config_path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Unified analysis pipeline")
    parser.add_argument("--dataset", required=True, help="Dataset key or 'all'")
    parser.add_argument(
        "--analysis",
        required=True,
        help="Analysis type: spread, cross, stats, all",
    )
    parser.add_argument("--model", default=None, help="Run for one model only")
    parser.add_argument("--output-dir", default=None, help="Override output path")
    parser.add_argument("--force", action="store_true", help="Force regeneration")
    parser.add_argument("--config", type=Path, default=None, help="Config YAML path")
    parser.add_argument(
        "--metric",
        default="em",
        choices=["em", "contains"],
        help="Scoring metric for open-ended datasets (stats only).",
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    config = load_config(args.config)
    datasets_config = config.get("datasets", {})

    if args.dataset == "all":
        dataset_names = list(datasets_config.keys())
    else:
        if args.dataset not in datasets_config:
            parser.error(
                f"Unknown dataset: {args.dataset}. "
                f"Available: {list(datasets_config.keys())}"
            )
        dataset_names = [args.dataset]

    if args.analysis == "all":
        analyses = list(ANALYSIS_COMMANDS.keys())
    else:
        if args.analysis not in ANALYSIS_COMMANDS:
            parser.error(
                f"Unknown analysis: {args.analysis}. "
                f"Available: {list(ANALYSIS_COMMANDS.keys()) + ['all']}"
            )
        analyses = [args.analysis]

    for dataset_name in dataset_names:
        ds_config = datasets_config[dataset_name]
        for analysis_name in analyses:
            cmd = ANALYSIS_COMMANDS[analysis_name]
            logger.info("Running %s for %s", analysis_name, dataset_name)
            kwargs = dict(
                dataset_name=dataset_name,
                dataset_config=ds_config,
                global_config=config,
                model_filter=args.model,
                output_dir=args.output_dir,
                force=args.force,
            )
            if analysis_name == "stats":
                kwargs["metric"] = args.metric
            cmd.run(**kwargs)


if __name__ == "__main__":
    main()

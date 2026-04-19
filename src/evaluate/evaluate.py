"""CLI entry point for the unified evaluation pipeline.

Usage:
    python -m src.evaluate.evaluate --dataset musique --experiment spread --model Qwen2.5-7B-Instruct
    python -m src.evaluate.evaluate --dataset musique --experiment all --model Qwen2.5-7B-Instruct
    python -m src.evaluate.evaluate --dataset musique --experiment spread --model Qwen2.5-7B-Instruct --force
"""
import argparse
import json
import logging
import os
from pathlib import Path
from collections import defaultdict

import yaml

from src.evaluate.datasets import neoqa, musique, twowiki

logger = logging.getLogger(__name__)

DATASET_EVALUATORS = {
    "multiple_choice": neoqa,
    "open_ended": musique,
    "neoqa": neoqa,
    "musique": musique,
    "2wiki": twowiki,
}


def load_config(config_path: Path | None = None) -> dict:
    if config_path is None:
        config_path = Path("config/evaluate.yaml")
    with open(config_path) as f:
        return yaml.safe_load(f)


def evaluate_directory(
    root_dir: Path,
    dataset_type: str,
    force: bool = False,
    dataset_name: str | None = None,
) -> list[dict]:
    """Evaluate all JSONL files under root_dir.

    Args:
        root_dir: root directory to search recursively for .jsonl files
        dataset_type: evaluator key — 'multiple_choice', 'open_ended',
            'neoqa', 'musique', or '2wiki'
        force: if True, overwrite existing .metrics.json
        dataset_name: unused; kept for API compatibility

    Returns:
        list of dicts with file path and EvalResult fields

    Raises:
        FileNotFoundError: if root_dir doesn't exist or has no .jsonl files
    """
    if not root_dir.exists():
        raise FileNotFoundError(
            f"Results directory does not exist: {root_dir}"
        )

    jsonl_files = sorted(root_dir.rglob("*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(
            f"No .jsonl files found under: {root_dir}"
        )

    evaluator = DATASET_EVALUATORS[dataset_type]

    results = []
    for jsonl_file in jsonl_files:
        metrics_file = jsonl_file.with_suffix(".metrics.json")

        if not force and metrics_file.exists():
            jsonl_mtime = jsonl_file.stat().st_mtime
            metrics_mtime = metrics_file.stat().st_mtime
            if metrics_mtime > jsonl_mtime:
                logger.info("Skipping (metrics fresh): %s", jsonl_file)
                continue

        logger.info("Evaluating: %s", jsonl_file)
        result = evaluator.evaluate_file(jsonl_file)

        with open(metrics_file, "w") as f:
            json.dump(result, f, indent=2)

        results.append({"file": str(jsonl_file), **result})

    return results


def print_summary(results: list[dict]) -> None:
    """Print a summary table grouped by sub-directory."""
    if not results:
        print("No files evaluated.")
        return

    groups = defaultdict(list)
    for r in results:
        parts = Path(r["file"]).parent.name
        groups[parts].append(r)

    print(
        f"\n{'Group':<25} {'Total':>6} {'Correct':>8} {'Acc':>8}"
        f" {'F1':>8} {'Fallback':>9}"
    )
    print("-" * 70)
    for group, items in sorted(groups.items()):
        total = sum(r["total"] for r in items)
        correct_sum = sum(r["correct"] for r in items)
        acc = correct_sum / total if total > 0 else 0
        f1_vals = [r["mean_f1"] for r in items if r["mean_f1"] is not None]
        f1_str = f"{sum(f1_vals)/len(f1_vals):.4f}" if f1_vals else "N/A"
        fb = sum(r["fallback_count"] for r in items)
        print(
            f"{group:<25} {total:>6} {correct_sum:>8} {acc:>8.4f}"
            f" {f1_str:>8} {fb:>9}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Unified evaluation pipeline"
    )
    parser.add_argument("--dataset", required=True, help="Dataset name")
    parser.add_argument(
        "--experiment",
        required=True,
        help="Experiment type (spread, cross, multihop, all)",
    )
    parser.add_argument("--model", required=True, help="Model name")
    parser.add_argument(
        "--force", action="store_true", help="Force re-evaluation"
    )
    parser.add_argument("--config", type=Path, help="Config YAML path")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    config = load_config(args.config)
    dataset_config = config["datasets"].get(args.dataset)
    if not dataset_config:
        parser.error(
            f"Unknown dataset: {args.dataset}. "
            f"Available: {list(config['datasets'].keys())}"
        )

    dataset_type = dataset_config["type"]
    experiments = (
        dataset_config["experiments"]
        if args.experiment == "all"
        else [args.experiment]
    )

    all_results = []
    for experiment in experiments:
        path_template = dataset_config["path_template"]
        root = Path(
            path_template.format(experiment=experiment, model=args.model)
        )
        if not root.exists():
            logger.warning("Directory not found, skipping: %s", root)
            continue

        try:
            results = evaluate_directory(
                root,
                dataset_type,
                force=args.force,
                dataset_name=args.dataset,
            )
            all_results.extend(results)
        except FileNotFoundError as e:
            logger.warning("%s", e)

    print_summary(all_results)


if __name__ == "__main__":
    main()

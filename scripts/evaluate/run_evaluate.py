#!/usr/bin/env python3
"""Orchestrator: runs evaluation across all models/datasets/experiments.

Usage:
    python scripts/evaluate/run_evaluate.py
    python scripts/evaluate/run_evaluate.py --force
    python scripts/evaluate/run_evaluate.py --dataset musique
"""
import argparse
import subprocess
import sys
from pathlib import Path

import yaml

PYTHON = sys.executable


def main():
    parser = argparse.ArgumentParser(
        description="Run evaluation across all configured combinations"
    )
    parser.add_argument("--force", action="store_true", help="Force re-evaluation")
    parser.add_argument("--dataset", help="Limit to a specific dataset")
    parser.add_argument(
        "--config", type=Path, default=Path("config/evaluate.yaml"),
        help="Config YAML path",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    global_models = config["models"]
    datasets = config["datasets"]

    if args.dataset:
        datasets = {k: v for k, v in datasets.items() if k == args.dataset}
        if not datasets:
            print(f"Unknown dataset: {args.dataset}")
            sys.exit(1)

    for ds_name, ds_config in datasets.items():
        models = ds_config.get("models", global_models)
        experiments = ds_config["experiments"]

        for model in models:
            for experiment in experiments:
                path_template = ds_config["path_template"]
                root = Path(path_template.format(experiment=experiment, model=model))
                if not root.exists():
                    print(f"  SKIP {ds_name}/{experiment}/{model} (dir not found)")
                    continue

                print(f"\n{'='*60}")
                print(f"  {ds_name} / {experiment} / {model}")
                print(f"{'='*60}")

                cmd = [
                    PYTHON, "-m", "src.evaluate.evaluate",
                    "--dataset", ds_name,
                    "--experiment", experiment,
                    "--model", model,
                    "--config", str(args.config),
                ]
                if args.force:
                    cmd.append("--force")

                result = subprocess.run(cmd)
                if result.returncode != 0:
                    print(f"  ERROR: exit code {result.returncode}")

    print("\nDone.")


if __name__ == "__main__":
    main()

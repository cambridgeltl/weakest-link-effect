"""Statistical tests for MFAI experiments.

Computes:
  1. 95% bootstrap CIs for each bar in the spread/cross result plots.
  2. McNemar's test for No-MFAI vs Matched MFAI recovery (per model/dataset/protocol/bucket).

Outputs (written to stats_dir from global_config, or output_dir override):
  stats_bootstrap_ci.csv  — rows per model/dataset/protocol/bucket/condition
  stats_mcnemar.csv       — rows per model/dataset/protocol/bucket

Usage via CLI:
  python -m src.analyze --dataset neoqa --analysis stats

MuSiQue/2Wiki scoring: re-computed via compute_exact() / extract_answer_content()
from src.evaluate.metrics.
NeoQA scoring: reads the pre-computed `correct` boolean field directly.
"""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import numpy as np
from statsmodels.stats.contingency_tables import mcnemar as _statsmodels_mcnemar

from src.analyze.datasets import get_evaluator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Bucket / pair definitions
# ---------------------------------------------------------------------------

# Spread: bucket name → (single-char label, list of unmatched suffixes to pool)
BUCKETS = {
    "beginning": ("b", ["unmatchedm", "unmatchedt"]),
    "midsection": ("m", ["unmatchedb", "unmatchedt"]),
    "tail": ("t", ["unmatchedb", "unmatchedm"]),
}

# Cross: directory name → (pair label, list of unmatched condition suffixes)
#
# Random suffixes omit the trailing "_seed####" because the seed is
# idx-dependent (seed2042 for idx0, seed2043 for idx1, ...). _cross_files
# detects "unmatched_random_" suffixes and globs for the matching file per
# idx. Mirror suffixes are fixed strings and matched exactly.
CROSS_PAIRS = {
    "beginning_midsection": ("bm", [
        "unmatched_gold1_tailmirror",
        "unmatched_gold2_tailmirror",
        "unmatched_random_tail",
    ]),
    "beginning_tail": ("bt", [
        "unmatched_gold1_midsectionmirror",
        "unmatched_gold2_midsectionmirror",
        "unmatched_random_midsection",
    ]),
    "midsection_tail": ("mt", [
        "unmatched_gold1_beginningmirror",
        "unmatched_gold2_beginningmirror",
        "unmatched_random_beginning",
    ]),
}

# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------


def bootstrap_ci(
    scores: list[int], B: int = 10_000, seed: int = 42
) -> tuple[float, float]:
    """Return (ci_lower, ci_upper) as fractions in [0, 1]."""
    arr = np.array(scores, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(B, len(arr)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_mcnemar(scores_na: list[int], scores_matched: list[int]) -> dict:
    """Run McNemar's test (with continuity correction) on paired binary outcomes.

    Returns dict with keys: a, b_worse, c_better, d, p_value
    """
    na = np.array(scores_na, dtype=int)
    mat = np.array(scores_matched, dtype=int)
    a = int(((na == 1) & (mat == 1)).sum())
    b = int(((na == 1) & (mat == 0)).sum())   # got worse under Matched
    c = int(((na == 0) & (mat == 1)).sum())   # got better under Matched
    d = int(((na == 0) & (mat == 0)).sum())
    result = _statsmodels_mcnemar([[a, b], [c, d]], exact=False, correction=True)
    return {"a": a, "b_worse": b, "c_better": c, "d": d, "p_value": float(result.pvalue)}


# ---------------------------------------------------------------------------
# Score loading helpers
# ---------------------------------------------------------------------------


def _load_scores(filepath: Path, evaluate_fn) -> list[int]:
    """Return list of 0/1 per record from a JSONL file."""
    scores = []
    with open(filepath, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            scores.append(evaluate_fn(record))
    return scores


def _pool_scores(filepaths: list[Path], evaluate_fn) -> list[int]:
    """Concatenate scores from multiple JSONL files (order preserved for pairing)."""
    pooled = []
    for f in filepaths:
        if f.exists():
            pooled.extend(_load_scores(f, evaluate_fn))
        else:
            logger.warning("Missing file: %s", f)
    return pooled


# ---------------------------------------------------------------------------
# File-discovery helpers
# ---------------------------------------------------------------------------


def _spread_files(
    model_dir: Path, bucket_label: str, bucket_name: str, suffix: str
) -> list[Path]:
    """Return the distance files that exist for one (bucket, condition).

    Pattern: model_dir / bucket_name / gold_at_{bucket_label}_dist{d}_{suffix}.jsonl
    Auto-detects which distances are present rather than hardcoding 1..5,
    so sparsely-sampled datasets (e.g. 2Wiki uses dists 1, 3, 5) work
    without emitting missing-file warnings.
    """
    bucket_dir = model_dir / bucket_name
    if not bucket_dir.exists():
        return []
    pattern = f"gold_at_{bucket_label}_dist*_{suffix}.jsonl"
    return sorted(bucket_dir.glob(pattern))


def _cross_files(
    model_dir: Path, pair_dir: str, pair_label: str, suffix: str
) -> list[Path]:
    """Return the local-index files that exist for one (pair, condition).

    Pattern: model_dir / pair_dir / idx{i} / gold_pair_{pair_label}_idx{i}_{suffix}.jsonl
    Auto-detects available indices and only returns existing files.

    Special case for random unmatched variants: filenames include an
    idx-dependent seed (e.g. seed2042, seed2043, ... for idx 0, 1, ...).
    When suffix starts with "unmatched_random_", glob for the matching file
    per idx instead of requiring an exact filename match.
    """
    base = model_dir / pair_dir
    if not base.exists():
        return []
    is_random = suffix.startswith("unmatched_random_")
    found: list[Path] = []
    for idx_dir in sorted(base.iterdir()):
        if not idx_dir.is_dir() or not idx_dir.name.startswith("idx"):
            continue
        if is_random:
            matches = sorted(
                idx_dir.glob(
                    f"gold_pair_{pair_label}_{idx_dir.name}_{suffix}_seed*.jsonl"
                )
            )
            found.extend(matches)
        else:
            candidate = (
                idx_dir / f"gold_pair_{pair_label}_{idx_dir.name}_{suffix}.jsonl"
            )
            if candidate.exists():
                found.append(candidate)
    return found


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------


def _append_or_write_csv(path: Path, rows: list[dict], dataset_name: str) -> None:
    """Write rows to CSV, replacing any existing rows for dataset_name.

    If the CSV already exists, rows for other datasets are preserved.
    """
    if not rows:
        logger.warning("No rows to write for %s", path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())

    existing_rows: list[dict] = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if row.get("dataset") != dataset_name:
                    existing_rows.append(row)

    all_rows = existing_rows + rows
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    logger.info("Wrote %d rows → %s", len(all_rows), path)


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------


def _compute_spread(
    models: list[str],
    spread_root: Path,
    dataset: str,
    evaluate_fn,
) -> tuple[list[dict], list[dict]]:
    """Compute bootstrap CI and McNemar rows for spread experiments."""
    ci_rows: list[dict] = []
    mcnemar_rows: list[dict] = []

    for model in models:
        model_dir = spread_root / model
        if not model_dir.exists():
            logger.warning("Spread model dir missing: %s", model_dir)
            continue

        for bucket_name, (bucket_label, unmatched_suffixes) in BUCKETS.items():
            logger.info("  spread / %s / %s / %s", dataset, model, bucket_name)

            na_files = _spread_files(model_dir, bucket_label, bucket_name, "na")
            mat_files = _spread_files(model_dir, bucket_label, bucket_name, "matched")
            unm_files: list[Path] = []
            for sfx in unmatched_suffixes:
                unm_files += _spread_files(model_dir, bucket_label, bucket_name, sfx)

            na_scores = _pool_scores(na_files, evaluate_fn)
            mat_scores = _pool_scores(mat_files, evaluate_fn)
            unm_scores = _pool_scores(unm_files, evaluate_fn)

            for cond, scores in [
                ("na", na_scores),
                ("matched", mat_scores),
                ("unmatched", unm_scores),
            ]:
                if not scores:
                    logger.warning("Empty scores for %s/%s/%s/%s", dataset, model, bucket_name, cond)
                    continue
                mean_acc = float(np.mean(scores))
                ci_lo, ci_hi = bootstrap_ci(scores)
                ci_rows.append({
                    "model": model, "dataset": dataset, "protocol": "spread",
                    "bucket": bucket_name, "condition": cond, "n": len(scores),
                    "mean_acc": round(mean_acc, 6),
                    "ci_lower": round(ci_lo, 6),
                    "ci_upper": round(ci_hi, 6),
                })

            if na_scores and mat_scores:
                if len(na_scores) != len(mat_scores):
                    logger.warning(
                        "Length mismatch na=%d mat=%d", len(na_scores), len(mat_scores)
                    )
                    n = min(len(na_scores), len(mat_scores))
                    na_scores, mat_scores = na_scores[:n], mat_scores[:n]
                mn = run_mcnemar(na_scores, mat_scores)
                mcnemar_rows.append({
                    "model": model, "dataset": dataset, "protocol": "spread",
                    "bucket": bucket_name,
                    "n_examples": len(na_scores),
                    "acc_na": round(float(np.mean(na_scores)), 6),
                    "acc_matched": round(float(np.mean(mat_scores)), 6),
                    **mn,
                    "significant_05": mn["p_value"] < 0.05,
                    "significant_01": mn["p_value"] < 0.01,
                })

    return ci_rows, mcnemar_rows


def _compute_cross(
    models: list[str],
    cross_root: Path,
    dataset: str,
    evaluate_fn,
) -> tuple[list[dict], list[dict]]:
    """Compute bootstrap CI and McNemar rows for cross-bucket experiments."""
    ci_rows: list[dict] = []
    mcnemar_rows: list[dict] = []

    for model in models:
        model_dir = cross_root / model
        if not model_dir.exists():
            logger.warning("Cross model dir missing: %s", model_dir)
            continue

        for pair_dir, (pair_label, unmatched_suffixes) in CROSS_PAIRS.items():
            logger.info("  cross / %s / %s / %s", dataset, model, pair_dir)

            na_files = _cross_files(model_dir, pair_dir, pair_label, "na")
            mat_files = _cross_files(model_dir, pair_dir, pair_label, "matched")
            unm_files: list[Path] = []
            for sfx in unmatched_suffixes:
                unm_files += _cross_files(model_dir, pair_dir, pair_label, sfx)

            na_scores = _pool_scores(na_files, evaluate_fn)
            mat_scores = _pool_scores(mat_files, evaluate_fn)
            unm_scores = _pool_scores(unm_files, evaluate_fn)

            for cond, scores in [
                ("na", na_scores),
                ("matched", mat_scores),
                ("unmatched", unm_scores),
            ]:
                if not scores:
                    logger.warning("Empty scores for %s/%s/%s/%s", dataset, model, pair_dir, cond)
                    continue
                mean_acc = float(np.mean(scores))
                ci_lo, ci_hi = bootstrap_ci(scores)
                ci_rows.append({
                    "model": model, "dataset": dataset, "protocol": "cross",
                    "bucket": pair_label, "condition": cond, "n": len(scores),
                    "mean_acc": round(mean_acc, 6),
                    "ci_lower": round(ci_lo, 6),
                    "ci_upper": round(ci_hi, 6),
                })

            if na_scores and mat_scores:
                if len(na_scores) != len(mat_scores):
                    logger.warning(
                        "Length mismatch na=%d mat=%d", len(na_scores), len(mat_scores)
                    )
                    n = min(len(na_scores), len(mat_scores))
                    na_scores, mat_scores = na_scores[:n], mat_scores[:n]
                mn = run_mcnemar(na_scores, mat_scores)
                mcnemar_rows.append({
                    "model": model, "dataset": dataset, "protocol": "cross",
                    "bucket": pair_label,
                    "n_examples": len(na_scores),
                    "acc_na": round(float(np.mean(na_scores)), 6),
                    "acc_matched": round(float(np.mean(mat_scores)), 6),
                    **mn,
                    "significant_05": mn["p_value"] < 0.05,
                    "significant_01": mn["p_value"] < 0.01,
                })

    return ci_rows, mcnemar_rows


def _compute_cross_by_bucket(
    models: list[str],
    cross_root: Path,
    dataset: str,
    evaluate_fn,
) -> list[dict]:
    """Aggregate cross pair scores into individual buckets for CI rows."""
    ci_rows: list[dict] = []

    # b = bm + bt,  m = bm + mt,  t = bt + mt
    BUCKET_TO_PAIRS = {
        "b": ["beginning_midsection", "beginning_tail"],
        "m": ["beginning_midsection", "midsection_tail"],
        "t": ["beginning_tail", "midsection_tail"],
    }
    BUCKET_NAMES = {"b": "beginning", "m": "midsection", "t": "tail"}

    for model in models:
        model_dir = cross_root / model
        if not model_dir.exists():
            continue

        for bucket_letter, pair_dirs in BUCKET_TO_PAIRS.items():
            per_cond: dict[str, list[int]] = {"na": [], "matched": [], "unmatched": []}

            for pair_dir in pair_dirs:
                pair_label, unmatched_suffixes = CROSS_PAIRS[pair_dir]
                per_cond["na"].extend(
                    _pool_scores(
                        _cross_files(model_dir, pair_dir, pair_label, "na"), evaluate_fn
                    )
                )
                per_cond["matched"].extend(
                    _pool_scores(
                        _cross_files(model_dir, pair_dir, pair_label, "matched"), evaluate_fn
                    )
                )
                for sfx in unmatched_suffixes:
                    per_cond["unmatched"].extend(
                        _pool_scores(
                            _cross_files(model_dir, pair_dir, pair_label, sfx), evaluate_fn
                        )
                    )

            for cond, scores in per_cond.items():
                if not scores:
                    continue
                mean_acc = float(np.mean(scores))
                ci_lo, ci_hi = bootstrap_ci(scores)
                ci_rows.append({
                    "model": model, "dataset": dataset, "protocol": "cross_by_bucket",
                    "bucket": BUCKET_NAMES[bucket_letter], "condition": cond,
                    "n": len(scores),
                    "mean_acc": round(mean_acc, 6),
                    "ci_lower": round(ci_lo, 6),
                    "ci_upper": round(ci_hi, 6),
                })

    return ci_rows


# ---------------------------------------------------------------------------
# Command module entry point
# ---------------------------------------------------------------------------


def run(
    dataset_name: str,
    dataset_config: dict,
    global_config: dict,
    model_filter: str | None = None,
    output_dir: str | None = None,
    force: bool = False,
    metric: str = "em",
) -> None:
    """Compute bootstrap CI and McNemar stats for a dataset and write CSVs.

    Reads JSONL result files from paths resolved via dataset_config["path_template"].
    Writes stats_bootstrap_ci{_suffix}.csv and stats_mcnemar{_suffix}.csv to
    stats_dir (or output_dir). `metric` selects the record evaluator:
      - "em" (default): exact match (legacy behaviour, writes unsuffixed CSVs).
      - "contains": normalized-substring containment (writes _contains CSVs).
    """
    analysis = dataset_config.get("analysis", {})
    if not analysis.get("experiments"):
        logger.info("Skipping stats for %s (no analysis.experiments)", dataset_name)
        return

    dataset_type = dataset_config["type"]
    evaluate_fn = get_evaluator(dataset_type, metric)

    model_order = global_config.get("models", [])
    models = dataset_config.get("models", model_order)
    if model_filter:
        models = [m for m in models if m == model_filter]

    path_template = dataset_config["path_template"]

    stats_dir = Path(
        output_dir
        or global_config.get("analysis", {}).get("stats_dir", "results_analysis/stats")
    )

    experiments = analysis.get("experiments", [])

    all_ci_rows: list[dict] = []
    all_mcnemar_rows: list[dict] = []

    if "spread" in experiments:
        spread_root = Path(
            path_template.format(experiment="spread", model=models[0])
        ).parent if models else Path(path_template.format(experiment="spread", model=""))
        # Use the directory that contains per-model subdirs (parent of first model dir)
        spread_root = Path(path_template.format(experiment="spread", model="__MODEL__")).parent
        ci, mc = _compute_spread(models, spread_root, dataset_name, evaluate_fn)
        all_ci_rows.extend(ci)
        all_mcnemar_rows.extend(mc)

    if "cross" in experiments:
        cross_root = Path(path_template.format(experiment="cross", model="__MODEL__")).parent
        ci, mc = _compute_cross(models, cross_root, dataset_name, evaluate_fn)
        all_ci_rows.extend(ci)
        cross_by_bucket_ci = _compute_cross_by_bucket(
            models, cross_root, dataset_name, evaluate_fn
        )
        all_ci_rows.extend(cross_by_bucket_ci)
        all_mcnemar_rows.extend(mc)

    suffix = "" if metric == "em" else f"_{metric}"
    ci_path = stats_dir / f"stats_bootstrap_ci{suffix}.csv"
    mcnemar_path = stats_dir / f"stats_mcnemar{suffix}.csv"

    _append_or_write_csv(ci_path, all_ci_rows, dataset_name)
    _append_or_write_csv(mcnemar_path, all_mcnemar_rows, dataset_name)

    # Summary
    total_mc = len(all_mcnemar_rows)
    sig05 = sum(1 for r in all_mcnemar_rows if r.get("significant_05"))
    sig01 = sum(1 for r in all_mcnemar_rows if r.get("significant_01"))
    logger.info(
        "McNemar summary for %s: %d comparisons, p<0.05: %d, p<0.01: %d",
        dataset_name, total_mc, sig05, sig01,
    )
    logger.info("Bootstrap CI rows for %s: %d", dataset_name, len(all_ci_rows))

"""Phase 2 order-sensitivity analyzer: compare reversed runs against existing data.

Walks the Phase 2 reversed output tree under
    results_new/order_sensitivity/reversed/{dataset}/{model}/
and compares each cell to the corresponding existing saved file under
    results/neoqa/same_timeline/cross/{model}/     (NeoQA)
    results/musique/2hop/cross/{model}/            (MuSiQue)

For each cell computes old_acc, new_acc (reversed), delta, and reports:

    1. A full markdown table of all cells with pass/fail flags (|delta| ≤ 2 pp)
    2. Summary stats (min/max/mean |delta|, per-condition breakdown)
    3. A verdict: PASS (all |delta| ≤ 2 pp) / FAIL (any > 2 pp)

Output written to:
    docs/order_sensitivity_phase2_results.md

Run after all 4 Phase 2 sbatch jobs finish:

    conda run -n event python scripts/test/analyze_order_phase2.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REVERSED_ROOT = PROJECT_ROOT / "results_new" / "order_sensitivity" / "reversed"
EXISTING_ROOTS = {
    "neoqa": PROJECT_ROOT / "results" / "neoqa" / "same_timeline" / "cross",
    "musique": PROJECT_ROOT / "results" / "musique" / "2hop" / "cross",
}
REPORT_OUT = PROJECT_ROOT / "docs" / "order_sensitivity_phase2_results.md"

MODELS = ["Llama-3.1-8B-Instruct", "Qwen2.5-7B-Instruct"]
DATASETS = ["neoqa", "musique"]
PAIR_DIRS = [
    ("beginning_midsection", "bm"),
    ("beginning_tail", "bt"),
    ("midsection_tail", "mt"),
]
LOCAL_INDICES = [0, 3]
# Condition filename suffixes per pair (mirror unused-bucket suffix depends on pair)
CONDITIONS = {
    "bm": [
        "matched",
        "unmatched_gold1_tailmirror",
        "unmatched_gold2_tailmirror",
        "unmatched_random_tail",
    ],
    "bt": [
        "matched",
        "unmatched_gold1_midsectionmirror",
        "unmatched_gold2_midsectionmirror",
        "unmatched_random_midsection",
    ],
    "mt": [
        "matched",
        "unmatched_gold1_beginningmirror",
        "unmatched_gold2_beginningmirror",
        "unmatched_random_beginning",
    ],
}

PASS_THRESHOLD_PP = 2.0


def _accuracy(path: Path) -> Tuple[Optional[float], int]:
    if not path.exists():
        return None, 0
    total = 0
    correct = 0
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            total += 1
            if d.get("correct"):
                correct += 1
    if total == 0:
        return None, 0
    return 100.0 * correct / total, total


def _resolve_file(root: Path, model: str, pair_dir: str, idx: int, pair_label: str, condition: str) -> Path:
    """Locate a cell file, coping with the random-seed suffix that varies per idx."""
    base = root / model / pair_dir / f"idx{idx}"
    if condition.startswith("unmatched_random_"):
        # Random filenames include an idx-dependent seed (e.g. seed2042..seed2047);
        # glob to find the one present.
        matches = sorted(base.glob(f"gold_pair_{pair_label}_idx{idx}_{condition}*.jsonl"))
        return matches[0] if matches else base / f"gold_pair_{pair_label}_idx{idx}_{condition}_MISSING.jsonl"
    return base / f"gold_pair_{pair_label}_idx{idx}_{condition}.jsonl"


def collect_rows() -> List[Dict]:
    rows: List[Dict] = []
    for dataset in DATASETS:
        reversed_root = REVERSED_ROOT / dataset
        existing_root = EXISTING_ROOTS[dataset]
        for model in MODELS:
            for pair_dir, pair_label in PAIR_DIRS:
                for idx in LOCAL_INDICES:
                    for condition in CONDITIONS[pair_label]:
                        old_file = _resolve_file(existing_root, model, pair_dir, idx, pair_label, condition)
                        new_file = _resolve_file(reversed_root, model, pair_dir, idx, pair_label, condition)
                        old_acc, old_n = _accuracy(old_file)
                        new_acc, new_n = _accuracy(new_file)
                        delta = (new_acc - old_acc) if (old_acc is not None and new_acc is not None) else None
                        rows.append({
                            "dataset": dataset,
                            "model": model,
                            "pair": pair_label,
                            "idx": idx,
                            "condition": condition,
                            "old_acc": old_acc,
                            "new_acc": new_acc,
                            "old_n": old_n,
                            "new_n": new_n,
                            "delta": delta,
                            "new_file": str(new_file.relative_to(PROJECT_ROOT)) if new_file.is_absolute() else str(new_file),
                        })
    return rows


def format_report(rows: List[Dict]) -> Tuple[str, str]:
    """Return (markdown_report, verdict) where verdict is 'PASS' or 'FAIL' or 'MISSING'."""
    missing = [r for r in rows if r["delta"] is None]
    have = [r for r in rows if r["delta"] is not None]
    abs_deltas = [abs(r["delta"]) for r in have]
    max_abs = max(abs_deltas) if abs_deltas else 0.0
    mean_abs = sum(abs_deltas) / len(abs_deltas) if abs_deltas else 0.0
    max_cell = max(have, key=lambda r: abs(r["delta"])) if have else None
    pass_cells = sum(1 for r in have if abs(r["delta"]) <= PASS_THRESHOLD_PP)

    verdict = (
        "MISSING"
        if missing
        else ("PASS" if max_abs <= PASS_THRESHOLD_PP else "FAIL")
    )

    lines: List[str] = []
    lines.append("# Order-Sensitivity Phase 2 Results")
    lines.append("")
    lines.append(f"**Verdict:** {verdict}")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Total cells: {len(rows)}")
    lines.append(f"- Cells with data: {len(have)}")
    lines.append(f"- Cells missing: {len(missing)}")
    lines.append(f"- Pass threshold: ±{PASS_THRESHOLD_PP:.1f} pp")
    lines.append(f"- Cells passing: {pass_cells}/{len(have)}")
    lines.append(f"- Max |delta|: {max_abs:.4f} pp")
    lines.append(f"- Mean |delta|: {mean_abs:.4f} pp")
    if max_cell is not None:
        lines.append(
            f"- Max-delta cell: {max_cell['dataset']}/{max_cell['model']}/{max_cell['pair']}/idx{max_cell['idx']}/{max_cell['condition']} "
            f"(delta={max_cell['delta']:+.4f} pp)"
        )
    lines.append("")

    if missing:
        lines.append("## Missing cells")
        lines.append("")
        for r in missing:
            lines.append(
                f"- {r['dataset']}/{r['model']}/{r['pair']}/idx{r['idx']}/{r['condition']} "
                f"(old_n={r['old_n']}, new_n={r['new_n']}, new_file={r['new_file']})"
            )
        lines.append("")

    lines.append("## Per-cell detail")
    lines.append("")
    lines.append("| dataset | model | pair | idx | condition | old_acc | new_acc | delta | pass |")
    lines.append("|---------|-------|------|-----|-----------|---------|---------|-------|------|")
    for r in rows:
        old_s = f"{r['old_acc']:.2f}" if r["old_acc"] is not None else "—"
        new_s = f"{r['new_acc']:.2f}" if r["new_acc"] is not None else "—"
        delta_s = f"{r['delta']:+.2f}" if r["delta"] is not None else "—"
        pass_s = ("✓" if (r["delta"] is not None and abs(r["delta"]) <= PASS_THRESHOLD_PP) else "✗")
        lines.append(
            f"| {r['dataset']} | {r['model']} | {r['pair']} | {r['idx']} | {r['condition']} | "
            f"{old_s} | {new_s} | {delta_s} | {pass_s} |"
        )

    return "\n".join(lines) + "\n", verdict


def main() -> int:
    print("Collecting Phase 2 cells...")
    rows = collect_rows()
    print(f"Total cells: {len(rows)}")

    report, verdict = format_report(rows)

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(report, encoding="utf-8")
    print(f"Report written to {REPORT_OUT}")
    print()
    print(f"VERDICT: {verdict}")

    if verdict == "MISSING":
        return 3
    if verdict == "FAIL":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""One-time verification: compare new evaluation pipeline against old baseline.

Runs the new evaluator on existing results and compares accuracy values
against the old analysis-style evaluation (baseline normalize_answer +
compute_exact re-evaluation, same as plot scripts use).

For NeoQA (multiple-choice), compares against the pre-computed correct field
since both old and new use index comparison.

Output: results/verification/verification_report_YYYY-MM-DD.json
"""
import json
import sys
from datetime import datetime
from pathlib import Path

# Ensure project root is on sys.path when run as a script
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate.datasets import musique, neoqa
from src.evaluate.metrics import normalize_answer, compute_exact, extract_answer_content

RESULTS_ROOT = Path("results")
OUTPUT_DIR = RESULTS_ROOT / "verification"


def verify_neoqa(dataset_dir: Path) -> list[dict]:
    """Verify NeoQA: compare against pre-computed correct field (both use index match)."""
    details = []
    for jsonl_file in sorted(dataset_dir.rglob("*.jsonl")):
        new_result = neoqa.evaluate_file(jsonl_file)

        old_correct = 0
        old_total = 0
        with open(jsonl_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                old_total += 1
                if record.get("correct"):
                    old_correct += 1

        old_accuracy = old_correct / old_total if old_total > 0 else 0.0
        match = abs(new_result["accuracy"] - old_accuracy) < 1e-9
        details.append({
            "file": str(jsonl_file),
            "old_accuracy": round(old_accuracy, 6),
            "new_accuracy": round(new_result["accuracy"], 6),
            "old_correct": old_correct,
            "new_correct": new_result["correct"],
            "total": new_result["total"],
            "fallback_count": new_result["fallback_count"],
            "match": match,
        })
    return details


def verify_open_ended(dataset_dir: Path) -> list[dict]:
    """Verify MuSiQue/2Wiki: re-evaluate with normalize_answer + compute_exact
    (same as old analysis scripts do), then compare against new evaluator."""
    details = []
    for jsonl_file in sorted(dataset_dir.rglob("*.jsonl")):
        new_result = musique.evaluate_file(jsonl_file)

        # Old analysis style: re-evaluate with normalize_answer + compute_exact
        old_correct = 0
        old_total = 0
        with open(jsonl_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                old_total += 1
                model_answer = record.get("model_answer", "")
                gold_answer = record.get("gold_answer", "")
                if model_answer and gold_answer:
                    pred = extract_answer_content(model_answer, is_gold=False)
                    gold = extract_answer_content(gold_answer, is_gold=True)
                    if compute_exact(gold, pred):
                        old_correct += 1
                elif record.get("correct"):
                    old_correct += 1

        old_accuracy = old_correct / old_total if old_total > 0 else 0.0
        match = abs(new_result["accuracy"] - old_accuracy) < 1e-9
        details.append({
            "file": str(jsonl_file),
            "old_accuracy": round(old_accuracy, 6),
            "new_accuracy": round(new_result["accuracy"], 6),
            "old_correct": old_correct,
            "new_correct": new_result["correct"],
            "total": new_result["total"],
            "fallback_count": new_result["fallback_count"],
            "match": match,
        })
    return details


def main():
    all_details = []

    # Verify NeoQA (index comparison — use correct field)
    for exp in ["same_timeline/spread", "same_timeline/cross"]:
        exp_dir = RESULTS_ROOT / "neoqa" / exp
        if exp_dir.exists():
            print(f"Verifying neoqa/{exp}...")
            details = verify_neoqa(exp_dir)
            all_details.extend(details)

    # Verify MuSiQue (re-evaluate with normalize_answer + compute_exact)
    for exp in ["2hop/spread", "2hop/cross"]:
        exp_dir = RESULTS_ROOT / "musique" / exp
        if exp_dir.exists():
            print(f"Verifying musique/{exp}...")
            details = verify_open_ended(exp_dir)
            all_details.extend(details)

    # Verify 2Wiki (same as MuSiQue)
    for exp in ["composition/spread", "composition/cross"]:
        exp_dir = RESULTS_ROOT / "2wiki" / exp
        if exp_dir.exists():
            print(f"Verifying 2wiki/{exp}...")
            details = verify_open_ended(exp_dir)
            all_details.extend(details)

    mismatches = [d for d in all_details if not d["match"]]
    status = "PASS" if not mismatches else "FAIL"

    report = {
        "timestamp": datetime.now().isoformat(),
        "status": status,
        "files_checked": len(all_details),
        "mismatches": len(mismatches),
        "details": all_details,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now().strftime("%Y-%m-%d")
    output_path = OUTPUT_DIR / f"verification_report_{date_str}.json"
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Verification: {status}")
    print(f"Files checked: {len(all_details)}")
    print(f"Mismatches: {len(mismatches)}")
    print(f"Report: {output_path}")

    if mismatches:
        print("\nMismatched files:")
        for m in mismatches[:10]:
            print(
                f"  {m['file']}: old={m['old_accuracy']:.4f} "
                f"new={m['new_accuracy']:.4f} "
                f"fallback={m['fallback_count']}"
            )
        sys.exit(1)


if __name__ == "__main__":
    main()

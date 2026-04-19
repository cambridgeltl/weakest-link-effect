import json
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import re

# Config
base = Path('results/neoqa_spread/Qwen3-8B/tail')
idx_dir = Path('results_analysis/attn/Qwen3-8B/tail')
out_md_path = idx_dir / 'error_analysis_matched_wrong_both_unmatched_correct.md'
out_sum_path = idx_dir / 'error_analysis_summary.md'

# Heuristics
calc_markers = [
    'closest option',
    'not an exact match',
    'none of the provided',
    'none of the answer options',
    'most accurate answer',
    'no other option aligns',
    'no option matches',
]

uncertainty_markers = [
    'unanswerable',
    'cannot be answered',
    'cannot be determined',
    'not explicitly stated',
    'not provided',
]

def classify(rec):
    resp = (rec.get('model_response') or '').lower()
    pred_idx = rec.get('predicted_answer_idx')
    pred_text = None
    
    # Get the text of the predicted option
    if pred_idx is not None and rec.get('options'):
        try:
            pred_text = rec['options'][pred_idx]
        except Exception:
            pred_text = None
            
    # 1. Check if predicted option is explicitly "Unanswerable" (case-insensitive)
    if pred_text and 'unanswerable' in pred_text.lower():
        return 'unanswerable_choice'
        
    # 2. Check for calculation/option mismatch phrasing in reasoning
    if any(m in resp for m in calc_markers):
        return 'calc_or_option_mismatch'
        
    # 3. Check for general uncertainty phrasing in reasoning (if not chosen Unanswerable)
    if any(m in resp for m in uncertainty_markers):
        return 'uncertainty_claim'
        
    # 4. Check extraction mismatch (extracted answer index != predicted answer index)
    extracted = rec.get('extracted_answer')
    if extracted is not None and pred_idx is not None:
        try:
            # Simple digit extraction to compare 1-based extraction with 0-based prediction
            # Extracted is typically "1", "2", etc.
            val_ext = int(re.sub(r'\D', '', str(extracted)))
            if val_ext != int(pred_idx) + 1:
                return 'extraction_mismatch'
        except Exception:
            pass
            
    return 'other_reasoning_error'


def load_records(mode, dist):
    """Load records for a specific mode and distance into a dict keyed by idx."""
    path = base / f'gold_at_t_dist{dist}_{mode}.jsonl'
    data = {}
    if not path.exists():
        print(f"Warning: {path} not found.")
        return data
        
    with open(path) as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                data[obj['idx']] = obj
    return data

def main():
    lines = []
    lines.append('# NeoQA Error Analysis: matched wrong, both unmatched correct')
    lines.append('')
    lines.append('Scope: Qwen3-8B, tail bucket, spread, dist1-5. Each entry is a matched failure where both unmatchedm and unmatchedb are correct.')
    lines.append('')
    lines.append('Heuristic labels:')
    lines.append('- `unanswerable_choice`: predicted option contains "Unanswerable"')
    lines.append('- `calc_or_option_mismatch`: response mentions closest option / not exact match / no option aligns')
    lines.append('- `uncertainty_claim`: response includes uncertainty phrasing without selecting Unanswerable')
    lines.append('- `extraction_mismatch`: extracted answer index disagrees with predicted answer index')
    lines.append('- `other_reasoning_error`: none of the above')
    lines.append('')

    overall_counts = Counter()
    per_dist_counts = defaultdict(Counter)
    total_examples = 0

    for dist in range(1, 6):
        idx_file = idx_dir / f'matched_wrong_both_unmatched_correct_idx_dist{dist}.npy'
        if not idx_file.exists():
            continue
            
        try:
            idxs = [int(x) for x in np.load(idx_file).tolist()]
        except Exception as e:
            print(f"Error loading {idx_file}: {e}")
            continue
            
        if not idxs:
            continue

        print(f"Processing dist{dist} with {len(idxs)} examples...")
        
        # Load data for this distance
        matched = load_records('matched', dist)
        um = load_records('unmatchedm', dist)
        ub = load_records('unmatchedb', dist)

        if not matched:
            print(f"Skipping dist{dist} due to missing data.")
            continue

        lines.append(f'## dist{dist}')
        lines.append('')

        for idx in idxs:
            rec = matched.get(idx)
            if not rec:
                continue
                
            label = classify(rec)
            overall_counts[label] += 1
            per_dist_counts[dist][label] += 1
            total_examples += 1

            lines.append(f'### idx {idx}')
            lines.append('')
            lines.append(f'- **Label**: `{label}`')
            lines.append(f'- **Gold Index**: {rec.get("gold_answer_idx")}')
            lines.append(f'- **Predicted Index**: {rec.get("predicted_answer_idx")}')
            lines.append(f'- **Extracted Answer**: {rec.get("extracted_answer")}')
            lines.append(f'- **Matched Correct**: {rec.get("correct")}')
            lines.append(f'- **UnmatchedM Correct**: {um.get(idx, {}).get("correct")}')
            lines.append(f'- **UnmatchedB Correct**: {ub.get(idx, {}).get("correct")}')
            lines.append('')
            lines.append('**Question:**')
            lines.append(rec.get('question', '').strip())
            lines.append('')
            lines.append('**Options:**')
            for i, opt in enumerate(rec.get('options', []), start=1):
                lines.append(f'{i}. {opt}')
            lines.append('')
            lines.append('**Model Response:**')
            lines.append('```')
            lines.append((rec.get('model_response') or '').rstrip())
            lines.append('```')
            lines.append('')

    lines.append('## Summary counts')
    lines.append('')
    for label, count in overall_counts.most_common():
        lines.append(f'- {label}: {count}')
    lines.append('')
    
    lines.append('## Summary counts by dist')
    lines.append('')
    for dist in range(1, 6):
        if dist not in per_dist_counts:
            continue
        lines.append(f'### dist{dist}')
        for label, count in per_dist_counts[dist].most_common():
            lines.append(f'- {label}: {count}')
        lines.append('')

    out_md_path.write_text('\n'.join(lines))
    print(f'Wrote detailed analysis to {out_md_path}')

    # Generate Summary File
    summary_lines = []
    summary_lines.append('# Summary: matched wrong, both unmatched correct')
    summary_lines.append('')
    summary_lines.append(f'Total examples: {total_examples}')
    summary_lines.append('')
    summary_lines.append('## Label distribution')
    for label, count in overall_counts.most_common():
        summary_lines.append(f'- {label}: {count}')
    summary_lines.append('')
    summary_lines.append('## Dist breakdown')
    for dist in range(1, 6):
        if dist not in per_dist_counts:
            continue
        summary_lines.append(f'### dist{dist}')
        for label, count in per_dist_counts[dist].most_common():
            summary_lines.append(f'- {label}: {count}')
    summary_lines.append('')
    summary_lines.append('## Qualitative themes (Auto-detected)')
    summary_lines.append(f'- Explicit "Unanswerable" choices: {overall_counts["unanswerable_choice"]}')
    summary_lines.append(f'- Calculation/Option mismatch complaints: {overall_counts["calc_or_option_mismatch"]}')
    summary_lines.append(f'- Other uncertainty claims (without choosing Unanswerable): {overall_counts["uncertainty_claim"]}')
    summary_lines.append('')

    out_sum_path.write_text('\n'.join(summary_lines))
    print(f'Wrote summary to {out_sum_path}')

if __name__ == '__main__':
    main()


#!/usr/bin/env python3
"""
Compare position-level vs token-level attention results.

This script compares the effectiveness of two types of attention instructions:
- Position-level: "beginning", "midsection", "tail" (semantic position)
- Token-level: "1", "2", "3" (explicit document numbers)

Primarily for tied format (3-docs, 9-docs) which have both att9_position and att9_token folders.
Can be adapted for multiatten if both attention types are tested.

Usage:
    # For tied format (default)
    python compare_attention_levels.py \
        --model "Qwen/Qwen2.5-7B-Instruct" \
        --doc-count 3 \
        --output-dir analysis_output
    
    # For custom/multiatten (if both position and token exist)
    python compare_attention_levels.py \
        --model "Qwen2.5-7B" \
        --doc-count 6 \
        --no-doc-tied \
        --results-dir results_multiatten/Qwen_Qwen2_5-7B-Instruct \
        --output-dir analysis_output

Note: Multiatten experiments typically only use token-based attention,
so this comparison may not apply unless you test both types.
"""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_PATH = PROJECT_ROOT / "results_tied" / "neoqa_random_noise"

def evaluate_predictions(file_path):
    """Evaluate predictions from a single file"""
    correct = 0
    total = 0
    
    with open(file_path) as f:
        for line in f:
            example = json.loads(line)
            if example.get('correct') is not None:
                total += 1
                if example['correct']:
                    correct += 1
    
    return {
        'accuracy': correct / total if total > 0 else 0.0,
        'correct': correct,
        'total': total
    }

def load_attention_results(base_path, attention_level):
    """Load results for a specific attention level"""
    results_dir = os.path.join(base_path, f"att9_{attention_level}")
    
    if not os.path.exists(results_dir):
        print(f"Warning: {results_dir} not found")
        return None
    
    results = {
        'na': {},
        'matched': {},
        'unmatched': {}
    }
    
    # Define what's matched for each attention level
    if attention_level == "position":
        matched_map = {0: 'beginning', 1: 'midsection', 2: 'tail'}
        all_attentions = ['beginning', 'midsection', 'tail']
    else:  # token
        matched_map = {0: '1', 1: '2', 2: '3'}
        all_attentions = ['1', '2', '3']
    
    # Load files
    for gold_pos in [0, 1, 2]:
        # Baseline (na)
        na_file = os.path.join(results_dir, f"gold_at_{gold_pos}_na.jsonl")
        if os.path.exists(na_file):
            results['na'][gold_pos] = evaluate_predictions(na_file)
        
        # Matched and unmatched
        for attention in all_attentions:
            file_path = os.path.join(results_dir, f"gold_at_{gold_pos}_{attention}.jsonl")
            if os.path.exists(file_path):
                metrics = evaluate_predictions(file_path)
                
                # Determine if matched or unmatched
                if matched_map[gold_pos] == attention:
                    results['matched'][gold_pos] = metrics
                else:
                    key = (gold_pos, attention)
                    results['unmatched'][key] = metrics
    
    return results

def compute_summary_stats(results):
    """Compute overall statistics for each mode"""
    stats = {}
    
    for mode in ['na', 'matched', 'unmatched']:
        all_correct = 0
        all_total = 0
        
        for key, metrics in results[mode].items():
            all_correct += metrics['correct']
            all_total += metrics['total']
        
        stats[mode] = {
            'accuracy': all_correct / all_total if all_total > 0 else 0.0,
            'correct': all_correct,
            'total': all_total
        }
    
    return stats

def compare_attention_levels(position_results, token_results):
    """Compare position-level and token-level attention"""
    
    # Compute summary stats
    pos_stats = compute_summary_stats(position_results)
    tok_stats = compute_summary_stats(token_results)
    
    # Create comparison table
    comparison = []
    
    for mode in ['na', 'matched', 'unmatched']:
        pos_acc = pos_stats[mode]['accuracy']
        tok_acc = tok_stats[mode]['accuracy']
        difference = tok_acc - pos_acc
        
        comparison.append({
            'Mode': mode,
            'Position-Level': pos_acc,
            'Token-Level': tok_acc,
            'Difference (Token - Position)': difference,
            'Better': 'Token' if difference > 0 else ('Position' if difference < 0 else 'Equal')
        })
    
    return pd.DataFrame(comparison)

def compute_position_by_position_comparison(position_results, token_results):
    """Compare accuracy at each gold position"""
    
    comparison = []
    
    for gold_pos in [0, 1, 2]:
        # Baseline
        pos_na = position_results['na'].get(gold_pos, {}).get('accuracy', 0)
        tok_na = token_results['na'].get(gold_pos, {}).get('accuracy', 0)
        
        # Matched
        pos_matched = position_results['matched'].get(gold_pos, {}).get('accuracy', 0)
        tok_matched = token_results['matched'].get(gold_pos, {}).get('accuracy', 0)
        
        comparison.append({
            'Gold Position': gold_pos,
            'Position-Level (Baseline)': pos_na,
            'Token-Level (Baseline)': tok_na,
            'Position-Level (Matched)': pos_matched,
            'Token-Level (Matched)': tok_matched,
            'Baseline Diff': tok_na - pos_na,
            'Matched Diff': tok_matched - pos_matched
        })
    
    return pd.DataFrame(comparison)

def plot_comparison(position_results, token_results, output_dir):
    """Create comparison visualizations"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    pos_stats = compute_summary_stats(position_results)
    tok_stats = compute_summary_stats(token_results)
    
    # Plot 1: Overall accuracy comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left: Bar chart comparison
    ax1 = axes[0]
    modes = ['na', 'matched', 'unmatched']
    mode_labels = ['Baseline\n(na)', 'Matched\nAttention', 'Unmatched\nAttention']
    x = np.arange(len(modes))
    width = 0.35
    
    pos_accs = [pos_stats[m]['accuracy'] * 100 for m in modes]
    tok_accs = [tok_stats[m]['accuracy'] * 100 for m in modes]
    
    bars1 = ax1.bar(x - width/2, pos_accs, width, label='Position-Level', color='skyblue')
    bars2 = ax1.bar(x + width/2, tok_accs, width, label='Token-Level', color='lightcoral')
    
    ax1.set_title('Overall Accuracy: Position vs Token Attention', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', fontsize=11)
    ax1.set_xticks(x)
    ax1.set_xticklabels(mode_labels)
    ax1.legend()
    ax1.set_ylim(0, 100)
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
    
    # Right: Improvement from attention
    ax2 = axes[1]
    pos_improvement = (pos_stats['matched']['accuracy'] - pos_stats['na']['accuracy']) * 100
    tok_improvement = (tok_stats['matched']['accuracy'] - tok_stats['na']['accuracy']) * 100
    
    bars = ax2.bar(['Position-Level', 'Token-Level'], 
                   [pos_improvement, tok_improvement],
                   color=['skyblue', 'lightcoral'])
    ax2.set_title('Attention Benefit (Matched - Baseline)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Accuracy Improvement (%)', fontsize=11)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{height:.2f}%', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'attention_level_comparison.png'), dpi=300)
    print(f"Saved: {output_dir}/attention_level_comparison.png")
    plt.close()
    
    # Plot 2: Position-by-position comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    gold_positions = [0, 1, 2]
    
    # Baseline comparison
    pos_baseline = [position_results['na'].get(p, {}).get('accuracy', 0) * 100 for p in gold_positions]
    tok_baseline = [token_results['na'].get(p, {}).get('accuracy', 0) * 100 for p in gold_positions]
    
    ax1.plot(gold_positions, pos_baseline, 'o-', linewidth=2, markersize=10, 
            label='Position-Level', color='skyblue')
    ax1.plot(gold_positions, tok_baseline, 's-', linewidth=2, markersize=10, 
            label='Token-Level', color='lightcoral')
    ax1.set_title('Baseline Performance by Gold Position', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Gold Position', fontsize=11)
    ax1.set_ylabel('Accuracy (%)', fontsize=11)
    ax1.set_xticks(gold_positions)
    ax1.set_xticklabels(['Beginning (0)', 'Middle (1)', 'End (2)'])
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 100)
    
    # Matched attention comparison
    pos_matched = [position_results['matched'].get(p, {}).get('accuracy', 0) * 100 for p in gold_positions]
    tok_matched = [token_results['matched'].get(p, {}).get('accuracy', 0) * 100 for p in gold_positions]
    
    ax2.plot(gold_positions, pos_matched, 'o-', linewidth=2, markersize=10, 
            label='Position-Level', color='skyblue')
    ax2.plot(gold_positions, tok_matched, 's-', linewidth=2, markersize=10, 
            label='Token-Level', color='lightcoral')
    ax2.set_title('Matched Attention Performance by Gold Position', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Gold Position', fontsize=11)
    ax2.set_ylabel('Accuracy (%)', fontsize=11)
    ax2.set_xticks(gold_positions)
    ax2.set_xticklabels(['Beginning (0)', 'Middle (1)', 'End (2)'])
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 100)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'position_by_position_comparison.png'), dpi=300)
    print(f"Saved: {output_dir}/position_by_position_comparison.png")
    plt.close()

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Compare position-level vs token-level attention')
    parser.add_argument('--model', required=True, help='Model name (e.g., Qwen/Qwen2.5-7B-Instruct)')
    parser.add_argument('--doc-count', default='3', choices=['3', '9', '6', '18'], help='Document count')
    parser.add_argument('--doc-tied', action='store_true', default=True,
                       help='Use tied format structure (default). Use --no-doc-tied for multiatten format.')
    parser.add_argument('--no-doc-tied', dest='doc_tied', action='store_false',
                       help='Use multiatten format structure (results_multiatten)')
    parser.add_argument('--base-path', default=str(DEFAULT_BASE_PATH),
                       help='Base path to results (for tied format)')
    parser.add_argument('--results-dir', type=str, default=None,
                       help='Direct path to results directory (overrides base-path, for multiatten format)')
    parser.add_argument('--output-dir', default='./comparison_output', help='Output directory')
    args = parser.parse_args()
    
    print("=" * 80)
    print("POSITION-LEVEL VS TOKEN-LEVEL ATTENTION COMPARISON")
    print("=" * 80)
    print(f"Model: {args.model}")
    print(f"Document Count: {args.doc_count}")
    print(f"Format: {'Tied' if args.doc_tied else 'Untied/Multiatten'}")
    print()
    
    # Construct paths based on format
    if args.results_dir:
        # Direct path provided (multiatten format or custom)
        base_results_path = args.results_dir
        print(f"Using direct path: {base_results_path}")
    else:
        # Construct from base_path (tied format)
        model_clean = args.model.replace('/', '_').replace('.', '_')
        base_results_path = os.path.join(args.base_path, model_clean, f"{args.doc_count}docs")
        print(f"Using base path: {base_results_path}")
    
    # Load results
    print("\nLoading position-level results...")
    position_results = load_attention_results(base_results_path, "position")
    
    print("Loading token-level results...")
    token_results = load_attention_results(base_results_path, "token")
    
    if not position_results or not token_results:
        print("ERROR: Could not load results for both attention levels")
        sys.exit(1)
    
    # Compute statistics
    pos_stats = compute_summary_stats(position_results)
    tok_stats = compute_summary_stats(token_results)
    
    # Print overall comparison
    print("\n" + "=" * 80)
    print("OVERALL ACCURACY COMPARISON")
    print("=" * 80)
    
    comparison_df = compare_attention_levels(position_results, token_results)
    print(comparison_df.to_string(index=False))
    
    # Print position-by-position comparison
    print("\n" + "=" * 80)
    print("POSITION-BY-POSITION COMPARISON")
    print("=" * 80)
    
    position_df = compute_position_by_position_comparison(position_results, token_results)
    print(position_df.to_string(index=False))
    
    # Statistical significance test
    print("\n" + "=" * 80)
    print("STATISTICAL SIGNIFICANCE")
    print("=" * 80)
    
    # Test: Does matched attention benefit differ between position and token?
    pos_improvement = pos_stats['matched']['accuracy'] - pos_stats['na']['accuracy']
    tok_improvement = tok_stats['matched']['accuracy'] - tok_stats['na']['accuracy']
    
    print(f"Position-Level Attention Benefit: {pos_improvement:.4f} ({pos_improvement*100:.2f}%)")
    print(f"Token-Level Attention Benefit:    {tok_improvement:.4f} ({tok_improvement*100:.2f}%)")
    print(f"Difference:                       {tok_improvement - pos_improvement:.4f} ({(tok_improvement - pos_improvement)*100:.2f}%)")
    
    # Which is better?
    if tok_improvement > pos_improvement:
        print(f"\n✅ Token-Level attention is MORE effective (+{(tok_improvement - pos_improvement)*100:.2f}%)")
    elif pos_improvement > tok_improvement:
        print(f"\n✅ Position-Level attention is MORE effective (+{(pos_improvement - tok_improvement)*100:.2f}%)")
    else:
        print(f"\n➡️ Both attention levels are equally effective")
    
    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    
    comparison_df.to_csv(os.path.join(args.output_dir, 'attention_level_comparison.csv'), index=False)
    position_df.to_csv(os.path.join(args.output_dir, 'position_by_position_comparison.csv'), index=False)
    
    print(f"\n✅ Saved results to: {args.output_dir}")
    
    # Create visualizations
    print("\nCreating visualizations...")
    plot_comparison(position_results, token_results, args.output_dir)
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print(f"All outputs saved to: {args.output_dir}")

if __name__ == '__main__':
    main()


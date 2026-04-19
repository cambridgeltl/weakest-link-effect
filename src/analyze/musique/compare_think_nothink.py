#!/usr/bin/env python3
"""
Summarize MuSiQue evaluation results across all files.

This script provides:
1. Overall statistics for non-reasoning vs reasoning models
2. Comparison by configuration (matched, unmatched, etc.)
3. Response length distributions
4. Correctness rates

Usage:
    python summarize_musique_results.py \
        --results_base results \
        --results_reason_base results_reason \
        --model Qwen3-8B
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Any

# Import the analysis functions
from analyze_musique_results import analyze_file, load_results_from_file


def collect_all_files(base_dir: Path, pattern: str = "*.jsonl") -> List[Path]:
    """Collect all JSONL files recursively."""
    files = []
    for jsonl_file in base_dir.rglob(pattern):
        if jsonl_file.is_file():
            files.append(jsonl_file)
    return sorted(files)


def summarize_directory(
    base_dir: Path,
    model_name: str,
    is_reasoning: bool = False
) -> Dict[str, Any]:
    """Summarize all results in a directory."""
    print(f"\n{'='*80}")
    print(f"Summarizing {'Reasoning' if is_reasoning else 'Non-Reasoning'} Results")
    print(f"Directory: {base_dir}")
    print(f"{'='*80}")
    
    # Find all JSONL files - search recursively from base_dir
    # Structure: base_dir/musique_spread/model_name/... or base_dir/musique_cross/model_name/...
    files = collect_all_files(base_dir)
    
    # Filter to only files containing model_name in path
    files = [f for f in files if model_name in str(f)]
    
    if not files:
        print(f"⚠️  No files found in {base_dir / model_name}")
        return {}
    
    print(f"Found {len(files)} files")
    
    # Aggregate statistics
    all_lengths = []
    all_answer_lengths = []
    all_reasoning_lengths = []
    all_exact_matches = []
    all_f1_scores = []
    all_f1_content = []
    
    config_stats = defaultdict(lambda: {
        "count": 0,
        "exact_matches": 0,
        "lengths": [],
        "answer_lengths": [],
    })
    
    total_examples = 0
    
    for file_path in files:
        try:
            results = load_results_from_file(file_path)
            if not results:
                continue
            
            # Get config name from filename
            config_name = file_path.stem
            
            # Analyze this file
            analysis = analyze_file(file_path, is_reasoning)
            
            if not analysis:
                continue
            
            total_examples += analysis["num_examples"]
            
            # Aggregate length stats
            length_stats = analysis["length_stats"]
            if length_stats["response_length_chars"]["mean"] > 0:
                all_lengths.extend([
                    length_stats["response_length_chars"]["mean"]
                ] * analysis["num_examples"])
            
            if length_stats["answer_length_chars"]["mean"] > 0:
                all_answer_lengths.extend([
                    length_stats["answer_length_chars"]["mean"]
                ] * analysis["num_examples"])
            
            if is_reasoning and length_stats.get("reasoning_length_chars"):
                reasoning_stats = length_stats["reasoning_length_chars"]
                if reasoning_stats["mean"] > 0:
                    all_reasoning_lengths.extend([
                        reasoning_stats["mean"]
                    ] * analysis["num_examples"])
            
            # Aggregate correctness
            correctness = analysis["correctness_stats"]
            exact_match_rate = correctness["exact_match_rate"]
            all_exact_matches.append(exact_match_rate)
            all_f1_scores.append(correctness["mean_f1"])
            all_f1_content.append(correctness["mean_f1_content"])
            
            # Per-config stats
            config_stats[config_name]["count"] += analysis["num_examples"]
            config_stats[config_name]["exact_matches"] += correctness["exact_match_count"]
            config_stats[config_name]["lengths"].append(length_stats["response_length_chars"]["mean"])
            config_stats[config_name]["answer_lengths"].append(length_stats["answer_length_chars"]["mean"])
            
        except Exception as e:
            print(f"⚠️  Error processing {file_path}: {e}")
            continue
    
    # Calculate overall statistics
    import statistics
    
    summary = {
        "model": model_name,
        "is_reasoning": is_reasoning,
        "total_files": len(files),
        "total_examples": total_examples,
        "overall_exact_match_rate": statistics.mean(all_exact_matches) if all_exact_matches else 0,
        "overall_mean_f1": statistics.mean(all_f1_scores) if all_f1_scores else 0,
        "overall_mean_f1_content": statistics.mean(all_f1_content) if all_f1_content else 0,
        "avg_response_length": statistics.mean(all_lengths) if all_lengths else 0,
        "avg_answer_length": statistics.mean(all_answer_lengths) if all_answer_lengths else 0,
        "avg_reasoning_length": statistics.mean(all_reasoning_lengths) if all_reasoning_lengths else 0,
        "config_stats": {},
    }
    
    # Per-config statistics
    for config_name, stats in config_stats.items():
        summary["config_stats"][config_name] = {
            "count": stats["count"],
            "exact_match_rate": stats["exact_matches"] / stats["count"] if stats["count"] > 0 else 0,
            "avg_length": statistics.mean(stats["lengths"]) if stats["lengths"] else 0,
            "avg_answer_length": statistics.mean(stats["answer_lengths"]) if stats["answer_lengths"] else 0,
        }
    
    return summary


def print_summary(summary: Dict[str, Any]):
    """Print summary statistics."""
    if not summary:
        return
    
    print("\n" + "="*80)
    print(f"Summary: {summary['model']} ({'Reasoning' if summary['is_reasoning'] else 'Non-Reasoning'})")
    print("="*80)
    
    print(f"\nOverall Statistics:")
    print(f"  Total files analyzed: {summary['total_files']}")
    print(f"  Total examples: {summary['total_examples']}")
    print(f"  Overall Exact Match Rate: {summary['overall_exact_match_rate']:.4f}")
    print(f"  Overall Mean F1: {summary['overall_mean_f1']:.4f}")
    print(f"  Overall Mean F1 (Content): {summary['overall_mean_f1_content']:.4f}")
    
    print(f"\nResponse Lengths (characters):")
    print(f"  Average response length: {summary['avg_response_length']:.1f}")
    print(f"  Average answer length: {summary['avg_answer_length']:.1f}")
    if summary['is_reasoning'] and summary['avg_reasoning_length'] > 0:
        print(f"  Average reasoning length: {summary['avg_reasoning_length']:.1f}")
    
    if summary['config_stats']:
        print(f"\nPer-Configuration Statistics:")
        for config_name, stats in sorted(summary['config_stats'].items()):
            print(f"\n  {config_name}:")
            print(f"    Examples: {stats['count']}")
            print(f"    Exact Match Rate: {stats['exact_match_rate']:.4f}")
            print(f"    Avg Response Length: {stats['avg_length']:.1f}")
            print(f"    Avg Answer Length: {stats['avg_answer_length']:.1f}")


def compare_summaries(non_reasoning_summary: Dict[str, Any], reasoning_summary: Dict[str, Any]):
    """Compare non-reasoning vs reasoning summaries."""
    print("\n" + "="*80)
    print("Comparison: Non-Reasoning vs Reasoning")
    print("="*80)
    
    if not non_reasoning_summary or not reasoning_summary:
        print("⚠️  Cannot compare - missing summaries")
        return
    
    print(f"\nExact Match Rate:")
    print(f"  Non-Reasoning: {non_reasoning_summary['overall_exact_match_rate']:.4f}")
    print(f"  Reasoning:     {reasoning_summary['overall_exact_match_rate']:.4f}")
    improvement = reasoning_summary['overall_exact_match_rate'] - non_reasoning_summary['overall_exact_match_rate']
    print(f"  Improvement:   {improvement:+.4f} ({improvement/non_reasoning_summary['overall_exact_match_rate']*100:+.1f}%)")
    
    print(f"\nMean F1 Score:")
    print(f"  Non-Reasoning: {non_reasoning_summary['overall_mean_f1']:.4f}")
    print(f"  Reasoning:     {reasoning_summary['overall_mean_f1']:.4f}")
    improvement = reasoning_summary['overall_mean_f1'] - non_reasoning_summary['overall_mean_f1']
    print(f"  Improvement:   {improvement:+.4f} ({improvement/non_reasoning_summary['overall_mean_f1']*100:+.1f}%)")
    
    print(f"\nMean F1 (Content):")
    print(f"  Non-Reasoning: {non_reasoning_summary['overall_mean_f1_content']:.4f}")
    print(f"  Reasoning:     {reasoning_summary['overall_mean_f1_content']:.4f}")
    improvement = reasoning_summary['overall_mean_f1_content'] - non_reasoning_summary['overall_mean_f1_content']
    print(f"  Improvement:   {improvement:+.4f} ({improvement/non_reasoning_summary['overall_mean_f1_content']*100:+.1f}%)")
    
    print(f"\nResponse Lengths:")
    print(f"  Non-Reasoning avg response: {non_reasoning_summary['avg_response_length']:.1f} chars")
    print(f"  Reasoning avg response:     {reasoning_summary['avg_response_length']:.1f} chars")
    print(f"  Reasoning avg reasoning:   {reasoning_summary['avg_reasoning_length']:.1f} chars")
    print(f"  Reasoning avg answer:      {reasoning_summary['avg_answer_length']:.1f} chars")


def main():
    parser = argparse.ArgumentParser(
        description="Summarize MuSiQue evaluation results"
    )
    parser.add_argument(
        "--results_base",
        type=str,
        default="results",
        help="Base directory for non-reasoning results"
    )
    parser.add_argument(
        "--results_reason_base",
        type=str,
        default="results_reason",
        help="Base directory for reasoning results"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen3-8B",
        help="Model name (e.g., Qwen3-8B)"
    )
    
    args = parser.parse_args()
    
    results_base = Path(args.results_base)
    results_reason_base = Path(args.results_reason_base)
    
    # Summarize non-reasoning results
    non_reasoning_summary = None
    if results_base.exists():
        non_reasoning_summary = summarize_directory(
            results_base,
            args.model,
            is_reasoning=False
        )
        print_summary(non_reasoning_summary)
    else:
        print(f"⚠️  Results directory not found: {results_base}")
    
    # Summarize reasoning results
    reasoning_summary = None
    if results_reason_base.exists():
        reasoning_summary = summarize_directory(
            results_reason_base,
            args.model,
            is_reasoning=True
        )
        print_summary(reasoning_summary)
    else:
        print(f"⚠️  Reasoning results directory not found: {results_reason_base}")
    
    # Compare if both available
    if non_reasoning_summary and reasoning_summary:
        compare_summaries(non_reasoning_summary, reasoning_summary)


if __name__ == "__main__":
    main()


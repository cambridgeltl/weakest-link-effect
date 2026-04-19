"""Tests for src.analyze.core — data loading, categorization, and utilities."""
import pytest
from pathlib import Path

from src.analyze.core import (
    extract_bucket_pair_from_filename,
    extract_local_index_from_filename,
    sort_models,
    scan_and_evaluate,
    categorize_by_bucket,
    extract_distance_results,
    categorize_cross_results,
    load_ci_data,
    compute_label_positions,
)
from src.analyze.datasets import evaluate_record_mcq

FIXTURES = Path(__file__).parent / "fixtures"


class TestExtractBucketPair:
    def test_bm_pair(self):
        assert extract_bucket_pair_from_filename("gold_pair_bm_idx0_na.jsonl") == ("b", "m")

    def test_mt_pair(self):
        assert extract_bucket_pair_from_filename("gold_pair_mt_idx3_matched.jsonl") == ("m", "t")

    def test_bt_pair(self):
        assert extract_bucket_pair_from_filename("gold_pair_bt_idx5_na.jsonl") == ("b", "t")

    def test_no_gold_pair(self):
        assert extract_bucket_pair_from_filename("gold_at_b_dist1_na.jsonl") is None

    def test_malformed(self):
        assert extract_bucket_pair_from_filename("random_file.jsonl") is None


class TestExtractLocalIndex:
    def test_idx0(self):
        assert extract_local_index_from_filename("gold_pair_bm_idx0_na.jsonl") == 0

    def test_idx5(self):
        assert extract_local_index_from_filename("gold_pair_mt_idx5_matched.jsonl") == 5

    def test_no_idx(self):
        assert extract_local_index_from_filename("gold_at_b_dist1_na.jsonl") is None


class TestSortModels:
    def test_known_order(self):
        models = ["Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"]
        result = sort_models(models, ["Llama-3.1-8B-Instruct", "Qwen2.5-7B-Instruct"])
        assert result == ["Llama-3.1-8B-Instruct", "Qwen2.5-7B-Instruct"]

    def test_unknown_models_appended_alphabetically(self):
        models = ["Zebra-Model", "Llama-3.1-8B-Instruct", "Alpha-Model"]
        result = sort_models(models, ["Llama-3.1-8B-Instruct"])
        assert result == ["Llama-3.1-8B-Instruct", "Alpha-Model", "Zebra-Model"]

    def test_empty_list(self):
        assert sort_models([], ["Llama-3.1-8B-Instruct"]) == []


class TestScanAndEvaluate:
    def test_scan_na_files(self):
        results_dir = FIXTURES / "sample_neoqa_spread"
        results = scan_and_evaluate(results_dir, "na", evaluate_record_mcq)
        na_files = [f for f in results if "_na.jsonl" in f]
        assert len(na_files) == 2
        dist1 = results["gold_at_b_dist1_na.jsonl"]
        assert dist1["total"] == 3
        assert dist1["correct"] == 2
        assert abs(dist1["accuracy"] - 66.6667) < 0.01

    def test_scan_matched_files(self):
        results_dir = FIXTURES / "sample_neoqa_spread"
        results = scan_and_evaluate(results_dir, "matched", evaluate_record_mcq)
        assert len(results) == 1
        assert results["gold_at_b_dist1_matched.jsonl"]["correct"] == 3

    def test_scan_unmatched_files(self):
        results_dir = FIXTURES / "sample_neoqa_spread"
        results = scan_and_evaluate(results_dir, "unmatched", evaluate_record_mcq)
        assert len(results) == 1
        assert results["gold_at_b_dist1_unmatchedm.jsonl"]["correct"] == 1

    def test_scan_empty_dir(self, tmp_path):
        results = scan_and_evaluate(tmp_path, "na", evaluate_record_mcq)
        assert results == {}


class TestCategorizeByBucket:
    def test_single_bucket(self):
        results = {
            "gold_at_b_dist1_na.jsonl": {"total": 3, "correct": 2, "accuracy": 66.67},
            "gold_at_b_dist2_na.jsonl": {"total": 2, "correct": 1, "accuracy": 50.0},
        }
        cat = categorize_by_bucket(results)
        assert cat["b"]["total"] == 5
        assert cat["b"]["correct"] == 3
        assert abs(cat["b"]["accuracy"] - 60.0) < 0.01

    def test_multiple_buckets(self):
        results = {
            "gold_at_b_dist1_na.jsonl": {"total": 10, "correct": 8, "accuracy": 80.0},
            "gold_at_m_dist1_na.jsonl": {"total": 10, "correct": 5, "accuracy": 50.0},
            "gold_at_t_dist1_na.jsonl": {"total": 10, "correct": 3, "accuracy": 30.0},
        }
        cat = categorize_by_bucket(results)
        assert abs(cat["b"]["accuracy"] - 80.0) < 0.01
        assert abs(cat["m"]["accuracy"] - 50.0) < 0.01
        assert abs(cat["t"]["accuracy"] - 30.0) < 0.01

    def test_skips_none_results(self):
        results = {
            "gold_at_b_dist1_na.jsonl": None,
            "gold_at_b_dist2_na.jsonl": {"total": 2, "correct": 1, "accuracy": 50.0},
        }
        cat = categorize_by_bucket(results)
        assert cat["b"]["total"] == 2


class TestExtractDistanceResults:
    def test_parses_distances(self):
        results = {
            "gold_at_b_dist1_na.jsonl": {"total": 3, "correct": 2, "accuracy": 66.67},
            "gold_at_b_dist2_na.jsonl": {"total": 2, "correct": 1, "accuracy": 50.0},
        }
        dist = extract_distance_results(results)
        assert abs(dist["b"][1] - 66.67) < 0.01
        assert abs(dist["b"][2] - 50.0) < 0.01

    def test_skips_none(self):
        results = {"gold_at_b_dist1_na.jsonl": None}
        dist = extract_distance_results(results)
        assert "b" not in dist or 1 not in dist.get("b", {})


class TestCategorizeCrossResults:
    def test_aggregates_by_bucket(self):
        results = {
            "gold_pair_bm_idx0_na.jsonl": {"total": 10, "correct": 5, "accuracy": 50.0},
        }
        cat = categorize_cross_results(results, condition="na")
        assert cat["buckets"]["b"]["total"] == 10
        assert cat["buckets"]["m"]["total"] == 10
        assert cat["buckets"]["t"]["total"] == 0

    def test_by_index(self):
        results = {
            "gold_pair_bm_idx0_na.jsonl": {"total": 10, "correct": 5, "accuracy": 50.0},
            "gold_pair_bm_idx1_na.jsonl": {"total": 10, "correct": 8, "accuracy": 80.0},
        }
        cat = categorize_cross_results(results, condition="na")
        assert abs(cat["by_idx"]["bm"][0] - 50.0) < 0.01
        assert abs(cat["by_idx"]["bm"][1] - 80.0) < 0.01

    def test_scan_then_categorize_cross(self):
        results_dir = FIXTURES / "sample_neoqa_cross"
        results = scan_and_evaluate(results_dir, "na", evaluate_record_mcq)
        cat = categorize_cross_results(results, condition="na")
        assert abs(cat["by_idx"]["bm"][0] - 50.0) < 0.01
        assert abs(cat["by_idx"]["bm"][1] - 100.0) < 0.01


class TestLoadCiData:
    def test_loads_matching_rows(self, tmp_path):
        csv_path = tmp_path / "ci.csv"
        csv_path.write_text(
            "model,dataset,protocol,bucket,condition,n,mean_acc,ci_lower,ci_upper\n"
            "ModelA,neoqa,spread,beginning,na,100,0.75,0.70,0.80\n"
            "ModelA,musique,spread,beginning,na,100,0.60,0.55,0.65\n"
        )
        ci = load_ci_data("neoqa", "spread", csv_path)
        assert ("ModelA", "beginning", "na") in ci
        lo, hi = ci[("ModelA", "beginning", "na")]
        assert abs(lo - 70.0) < 0.01
        assert abs(hi - 80.0) < 0.01

    def test_filters_by_dataset_and_protocol(self, tmp_path):
        csv_path = tmp_path / "ci.csv"
        csv_path.write_text(
            "model,dataset,protocol,bucket,condition,n,mean_acc,ci_lower,ci_upper\n"
            "ModelA,neoqa,spread,beginning,na,100,0.75,0.70,0.80\n"
            "ModelA,musique,spread,beginning,na,100,0.60,0.55,0.65\n"
        )
        ci = load_ci_data("musique", "spread", csv_path)
        assert len(ci) == 1
        assert ("ModelA", "beginning", "na") in ci

    def test_missing_file_returns_empty(self, tmp_path):
        ci = load_ci_data("neoqa", "spread", tmp_path / "nonexistent.csv")
        assert ci == {}


class TestComputeLabelPositions:
    def test_no_overlap(self):
        p1, p2, p3 = compute_label_positions(10.0, 50.0, 90.0)
        assert abs(p1 - 10.0) < 5
        assert abs(p2 - 50.0) < 5
        assert abs(p3 - 90.0) < 5

    def test_close_values_get_spread(self):
        p1, p2, p3 = compute_label_positions(50.0, 51.0, 52.0)
        assert p2 > p1
        assert p3 > p2

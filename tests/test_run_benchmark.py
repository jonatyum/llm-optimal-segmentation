import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))

import run_benchmark


def test_boundary_metrics_are_perfect_for_the_reference():
    metrics = run_benchmark.boundary_metrics([3, 6], [3, 6], 9)
    assert metrics["pk"] == 0.0
    assert metrics["window_diff"] == 0.0
    assert metrics["f1_tolerance_0"] == 1.0


def test_boundary_metrics_are_skipped_without_reference():
    assert run_benchmark.boundary_metrics([3], [], 9) is None


def test_tolerance_rewards_near_misses():
    metrics = run_benchmark.boundary_metrics([4, 6], [3, 6], 9)
    assert metrics["f1_tolerance_0"] == pytest.approx(0.5)
    assert metrics["f1_tolerance_2"] == 1.0


def test_summarize_averages_per_method_and_counts_documents():
    def row(calls, pk_value):
        return {"num_calls": calls, "predicted_latency_ms": 10.0 * calls, "calibrated_cost_ms": 1.0,
                "processed_tokens": 100, "repeated_tokens": 0,
                "coherence": {"mean_cut_block_similarity": 0.5, "mean_cut_similarity": 0.4,
                              "weighted_coherence": None, "single_sentence_share": 0.0},
                "boundaries": None if pk_value is None else {
                    "pk": pk_value, "window_diff": pk_value, "f1_tolerance_0": 0.0, "f1_tolerance_2": 1.0}}
    records = [{"by_lmax": {"100": {"m": row(2, 0.2)}}}, {"by_lmax": {"100": {"m": row(4, None)}}}]
    summary = run_benchmark.summarize(records, (100,), ("m",))
    entry = summary["100"]["m"]
    assert entry["num_calls"] == 3
    assert entry["pk"] == pytest.approx(0.2)
    assert entry["weighted_coherence"] is None
    assert entry["documents"] == 2 and entry["documents_with_boundaries"] == 1


def test_missing_boundary_metrics_stop_the_benchmark():
    results = {"dp_calibrated": {"boundaries": {"pk": 0.1}}, "baseline": {"boundaries": None}}
    with pytest.raises(RuntimeError, match="baseline"):
        run_benchmark.require_boundary_metrics(results, [3], "doc", 1000)
    run_benchmark.require_boundary_metrics(results, [], "doc", 1000)
    run_benchmark.require_boundary_metrics({"sliding_window": {}}, [3], "doc", 1000)

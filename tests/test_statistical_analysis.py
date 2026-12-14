import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))

import statistical_analysis as stats


def test_holm_matches_manual_adjustment():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_paired_less_detects_a_consistent_improvement():
    control = np.array([0.50, 0.45, 0.60, 0.55, 0.48, 0.52, 0.58, 0.47, 0.51, 0.56, 0.49, 0.53])
    treatment = control - np.linspace(0.03, 0.08, 12)
    result = stats.paired_less(treatment, control)
    assert result["treatment_better"] == 12
    assert result["p_value"] < 0.01
    assert result["rank_biserial"] == pytest.approx(-1.0)


def test_paired_less_without_variation_reports_no_test():
    result = stats.paired_less([0.4, 0.4], [0.4, 0.4])
    assert result["test"] is None and result["p_value"] is None


def test_non_inferiority_accepts_equal_latency_and_rejects_a_slower_method():
    baseline = np.array([1000.0, 1200.0, 900.0, 1100.0, 1050.0, 980.0])
    equal = stats.non_inferiority(baseline * np.array([1.0, 1.01, 0.99, 1.0, 1.005, 0.995]), baseline)
    slower = stats.non_inferiority(baseline * 1.2, baseline)
    assert equal["non_inferior"]
    assert not slower["non_inferior"]
    assert slower["geometric_mean_ratio"] == pytest.approx(1.2)


def _benchmark():
    def row(calls, latency, pk):
        return {"num_calls": calls, "predicted_latency_ms": latency, "boundaries": {"pk": pk}}
    documents = []
    for i in range(6):
        documents.append({"by_lmax": {"1000": {
            "dp_calibrated": row(5, 1000.0 + i, 0.40 - 0.01 * i),
            "dp_no_coherence": row(5, 1000.0 + i, 0.50),
            "dp_quadratic": row(200, 20000.0 + i, 0.55),
            "baseline": row(5, 1001.0 + i, 0.45),
        }}})
    return {"params": {"lmax": [1000]}, "documents": documents}


def test_analyze_uses_predicted_latency_without_measurements():
    result = stats.analyze(_benchmark())
    assert result["h1_latency_vs_baseline"]["1000"]["source"] == "predicted"
    assert result["h1_latency_vs_baseline"]["1000"]["non_inferior"]
    assert result["h2_pk_vs_no_coherence"]["1000"]["treatment_better"] == 6
    assert result["h1_latency_vs_quadratic"]["1000"]["treatment_better"] == 6


def test_primary_h2_contrast_averages_pk_over_lmax_per_document():
    benchmark = _benchmark()
    for document in benchmark["documents"]:
        document["by_lmax"]["2000"] = document["by_lmax"]["1000"]
    benchmark["params"]["lmax"] = [1000, 2000]
    result = stats.analyze(benchmark)
    primary = result["h2_primary_mean_pk_over_lmax"]
    assert primary["n"] == 6
    assert primary["treatment_better"] == 6
    assert primary["p_value"] == pytest.approx(1 / 64)

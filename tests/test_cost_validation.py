import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))

import cost_validation


def record(document, method, repetition, predicted, latency, quadratic=1.0):
    return {"document": document, "lmax": 1000, "method": method, "repetition": repetition, "tokens": 10,
            "predicted_ms": predicted, "quadratic_cost": quadratic, "tokens_squared": 100, "latency_ms": latency}


def test_direct_fit_of_a_perfect_prediction():
    fit = cost_validation.direct_fit([100.0, 200.0, 300.0], [100.0, 200.0, 300.0])
    assert fit["r2"] == pytest.approx(1.0)
    assert fit["mae_ms"] == 0.0


def test_method_totals_use_the_median_over_repetitions():
    records = [record("doc", "dp", 0, 100.0, 90.0), record("doc", "dp", 0, 100.0, 95.0),
               record("doc", "dp", 1, 100.0, 300.0), record("doc", "dp", 2, 100.0, 200.0)]
    totals = cost_validation.method_totals(records)
    assert totals == [{"document": "doc", "lmax": 1000, "method": "dp", "predicted_ms": 200.0,
                       "quadratic_cost": 2.0, "latency_ms": 200.0, "repetitions": 3}]


def test_rank_agreement_detects_the_same_fastest_method():
    totals = [{"document": "doc", "lmax": 1000, "method": "dp", "predicted_ms": 100.0, "latency_ms": 110.0},
              {"document": "doc", "lmax": 1000, "method": "t2", "predicted_ms": 900.0, "latency_ms": 950.0}]
    agreement = cost_validation.rank_agreement(totals, "predicted_ms")
    assert agreement["same_fastest_method_share"] == 1.0
    assert agreement["mean_kendall_tau"] == pytest.approx(1.0)

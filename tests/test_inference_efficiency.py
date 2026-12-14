import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))

import inference_efficiency
from src.segmentation.cost import CalibratedCost

SPANS_BY_LMAX = {
    1000: {"dp_calibrated": [(0, 2), (2, 4)], "dp_quadratic": [(0, 1), (1, 2), (2, 3), (3, 4)]},
    2000: {"dp_calibrated": [(0, 4)], "dp_quadratic": [(0, 1), (1, 2), (2, 3), (3, 4)]},
}


@pytest.fixture
def fake_segmentation(monkeypatch):
    prepared = SimpleNamespace(span_tokens=lambda start, end: 100 * (end - start))
    monkeypatch.setattr(inference_efficiency, "prepare_document", lambda document: SimpleNamespace(prepared=prepared))
    monkeypatch.setattr(inference_efficiency, "segment_all",
                        lambda prepared, lmin, lmax, cost_model, methods: SPANS_BY_LMAX[lmax])


def test_identical_segmentations_across_lmax_are_measured_once(fake_segmentation):
    plans = inference_efficiency.plan_measurements(
        [{"id": "doc"}], 20, (1000, 2000), None, ("dp_calibrated", "dp_quadratic"))
    assert plans[0]["reused"] == {1000: {}, 2000: {"dp_quadratic": 1000}}


def test_estimate_skips_reused_and_already_measured_segmentations(fake_segmentation):
    cost_model = CalibratedCost(fixed_ms=1000.0, per_token_ms=0.0, per_token_squared_ms=0.0)
    methods = ("dp_calibrated", "dp_quadratic")
    plans = inference_efficiency.plan_measurements([{"id": "doc"}], 20, (1000, 2000), cost_model, methods)
    progress = {("doc", 1000, "dp_quadratic", 0): {}}
    hours = inference_efficiency.estimated_hours(plans, progress, cost_model, repetitions=2)
    expected_calls = 2 * 2 + 1 * 4 + 2 * 1
    assert hours == pytest.approx(expected_calls * 1000.0 / 3_600_000)

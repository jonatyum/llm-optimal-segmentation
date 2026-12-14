import pytest

from src.segmentation.cost import (
    CalibratedCost,
    QuadraticCost,
    average_coherence,
    partition_breakdown,
    partition_cost,
)
from src.segmentation.preprocess import prepare_from_arrays

TOKENS = [30, 40, 50, 20]
SIMS = [0.8, 0.2, 0.5]


def _prepared():
    return prepare_from_arrays(TOKENS, SIMS)


def test_quadratic_cost_matches_manual_value():
    model = QuadraticCost(coherence_lambda=0.5, fixed_cost=100.0)
    expected = (30 + 40) ** 2 * (1 + 0.5 * (1 - 0.8)) + 100.0
    assert model.segment_cost(_prepared(), 0, 2) == pytest.approx(expected)


def test_quadratic_cost_single_sentence_uses_configured_coherence():
    prepared = _prepared()
    original = QuadraticCost(coherence_lambda=0.5, fixed_cost=0.0, single_sentence_coherence=1.0)
    neutral = QuadraticCost(coherence_lambda=0.5, fixed_cost=0.0, single_sentence_coherence=0.5)
    assert original.segment_cost(prepared, 0, 1) == pytest.approx(900.0)
    assert neutral.segment_cost(prepared, 0, 1) == pytest.approx(900.0 * 1.25)


def test_average_coherence_uses_only_internal_pairs():
    prepared = _prepared()
    assert average_coherence(prepared.prefix_sims, 1, 4, 0.0) == pytest.approx((0.2 + 0.5) / 2)
    assert average_coherence(prepared.prefix_sims, 2, 3, 0.7) == 0.7


def test_calibrated_cost_matches_manual_value():
    model = CalibratedCost(fixed_ms=500.0, per_token_ms=1.0, per_token_squared_ms=0.001,
                           coherence_weight_ms=100.0)
    tokens = 50 + 20
    expected = 500.0 + tokens + 0.001 * tokens ** 2 + 100.0 * 0.2
    assert model.segment_cost(_prepared(), 2, 4) == pytest.approx(expected)


def test_calibrated_cost_first_segment_has_no_boundary_penalty():
    model = CalibratedCost(fixed_ms=500.0, per_token_ms=1.0, coherence_weight_ms=100.0)
    assert model.segment_breakdown(_prepared(), 0, 2)["coherence"] == 0.0


def test_calibrated_cost_clamps_negative_similarity():
    prepared = prepare_from_arrays([10, 10], [-0.4])
    model = CalibratedCost(fixed_ms=10.0, per_token_ms=1.0, coherence_weight_ms=100.0)
    assert model.segment_breakdown(prepared, 1, 2)["coherence"] == 0.0


def test_calibrated_cost_grows_with_tokens():
    model = CalibratedCost(fixed_ms=500.0, per_token_ms=1.0, per_token_squared_ms=0.001, coherence_weight_ms=0.0)
    prepared = _prepared()
    assert model.segment_cost(prepared, 0, 3) > model.segment_cost(prepared, 0, 2)


def test_partition_cost_is_sum_of_segments():
    model = CalibratedCost(fixed_ms=500.0, per_token_ms=1.0, per_token_squared_ms=0.001,
                           coherence_weight_ms=100.0)
    prepared = _prepared()
    spans = [(0, 1), (1, 3), (3, 4)]
    expected = sum(model.segment_cost(prepared, start, end) for start, end in spans)
    assert partition_cost(prepared, spans, model) == pytest.approx(expected)
    assert sum(partition_breakdown(prepared, spans, model).values()) == pytest.approx(expected)


def test_linear_component_is_the_same_for_every_partition():
    model = CalibratedCost(fixed_ms=0.0, per_token_ms=1.5, coherence_weight_ms=0.0)
    prepared = _prepared()
    whole = partition_cost(prepared, [(0, 4)], model)
    split = partition_cost(prepared, [(0, 1), (1, 2), (2, 4)], model)
    assert whole == pytest.approx(split) == pytest.approx(1.5 * sum(TOKENS))


def test_cost_without_quadratic_or_coherence_depends_only_on_segment_count():
    model = CalibratedCost(fixed_ms=500.0, per_token_ms=1.0, coherence_weight_ms=0.0)
    prepared = _prepared()
    two_a = partition_cost(prepared, [(0, 1), (1, 4)], model)
    two_b = partition_cost(prepared, [(0, 3), (3, 4)], model)
    three = partition_cost(prepared, [(0, 1), (1, 2), (2, 4)], model)
    assert two_a == pytest.approx(two_b)
    assert three - two_a == pytest.approx(500.0)


def test_predicted_latency_ignores_coherence_weight():
    model = CalibratedCost(fixed_ms=500.0, per_token_ms=1.0, coherence_weight_ms=100.0)
    assert model.predicted_latency_ms([70, 70]) == pytest.approx(2 * 570.0)


@pytest.mark.parametrize("kwargs", [
    {"fixed_ms": -1.0, "per_token_ms": 1.0},
    {"fixed_ms": 1.0, "per_token_ms": -1.0},
    {"fixed_ms": 1.0, "per_token_ms": 1.0, "per_token_squared_ms": -0.1},
    {"fixed_ms": 1.0, "per_token_ms": 1.0, "coherence_weight_ms": -5.0},
])
def test_calibrated_cost_rejects_negative_coefficients(kwargs):
    with pytest.raises(ValueError, match=next(iter(k for k, v in kwargs.items() if v < 0))):
        CalibratedCost(**kwargs)


def test_quadratic_cost_rejects_negative_parameters():
    with pytest.raises(ValueError, match="fixed_cost"):
        QuadraticCost(fixed_cost=-1.0)
    with pytest.raises(ValueError, match="coherence_lambda"):
        QuadraticCost(coherence_lambda=-0.1)


def test_calibrated_cost_uses_block_similarity_at_the_cut():
    prepared = prepare_from_arrays([10, 20, 30], sims=[0.9, 0.9], block_sims=[0.1, 0.4])
    model = CalibratedCost(fixed_ms=0.0, per_token_ms=0.0, coherence_weight_ms=100.0)
    assert model.segment_cost(prepared, 1, 3) == pytest.approx(10.0)
    assert model.segment_cost(prepared, 2, 3) == pytest.approx(40.0)


def test_default_cost_model_reads_the_official_calibration():
    import json

    from src.segmentation import config
    from src.segmentation.cost import default_cost_model
    with open(config.LATENCY_CALIBRATION_PATH, encoding="utf-8") as handle:
        calibration = json.load(handle)
    model = default_cost_model()
    assert model.fixed_ms == calibration["cost_model"]["fixed_ms"]
    assert model.per_token_ms == calibration["cost_model"]["per_token_ms"]
    assert model.per_token_squared_ms == calibration["cost_model"]["per_token_squared_ms"]
    assert model.coherence_weight_ms == config.COHERENCE_WEIGHT_MS
    assert calibration["design"]["cost_model_source"] == "task"
    assert calibration["task"]["environment"]["model_digest"]
    assert calibration["task"]["environment"]["processor"]


def test_dp_uses_the_calibrated_model_unless_quadratic_parameters_are_given():
    from src.segmentation.cost import QuadraticCost, default_cost_model
    from src.segmentation.dp import resolve_cost_model
    assert resolve_cost_model(None, None, None) is default_cost_model()
    assert isinstance(resolve_cost_model(None, None, 1000.0), QuadraticCost)
    assert resolve_cost_model(None, 0.3, None).coherence_lambda == 0.3

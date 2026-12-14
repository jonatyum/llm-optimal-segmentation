import random

import pytest

from src.segmentation.cost import CalibratedCost, QuadraticCost
from src.segmentation.methods import (
    BASELINE,
    DP_CALIBRATED,
    DP_NO_COHERENCE,
    METHOD_LABELS,
    PARTITION_METHODS,
    SLIDING_WINDOW,
    UNIFORM,
    describe_spans,
    segment_all,
)
from src.segmentation.preprocess import prepare_from_arrays

COST = CalibratedCost(fixed_ms=500.0, per_token_ms=1.0, coherence_weight_ms=300.0)


def _prepared(seed, n=60):
    rng = random.Random(seed)
    tokens = [rng.randint(10, 45) for _ in range(n)]
    sims = [rng.random() for _ in range(n - 1)]
    sentences = [f"Oración {i}." for i in range(n)]
    return prepare_from_arrays(tokens, sims, sentences=sentences)


@pytest.mark.parametrize("seed", range(5))
def test_partition_methods_cover_every_sentence_once(seed):
    prepared = _prepared(seed)
    spans = segment_all(prepared, 30, 300, COST, QuadraticCost())
    assert set(spans) == set(METHOD_LABELS)
    for method in PARTITION_METHODS:
        method_spans = spans[method]
        assert method_spans[0][0] == 0 and method_spans[-1][1] == prepared.num_sentences
        assert all(a[1] == b[0] for a, b in zip(method_spans, method_spans[1:]))


@pytest.mark.parametrize("seed", range(5))
def test_uniform_comparator_matches_dp_calls_and_dp_without_coherence_is_minimal(seed):
    prepared = _prepared(seed)
    spans = segment_all(prepared, 30, 300, COST, QuadraticCost())
    assert len(spans[DP_CALIBRATED]) == len(spans[UNIFORM])
    assert len(spans[DP_NO_COHERENCE]) <= len(spans[BASELINE])
    assert len(spans[DP_NO_COHERENCE]) <= len(spans[DP_CALIBRATED])


def test_high_coherence_weight_can_buy_an_extra_call():
    prepared = prepare_from_arrays([100] * 6, sims=[0.0, 0.0, 1.0, 0.0, 0.0])
    model = CalibratedCost(fixed_ms=500.0, per_token_ms=1.0, coherence_weight_ms=1000.0)
    spans = segment_all(prepared, 0, 300, model, methods=(DP_CALIBRATED, DP_NO_COHERENCE))
    assert spans[DP_NO_COHERENCE] == [(0, 3), (3, 6)]
    assert len(spans[DP_CALIBRATED]) == 3
    assert 3 not in [start for start, _ in spans[DP_CALIBRATED]]


def test_sliding_window_repeats_tokens():
    prepared = _prepared(1)
    spans = segment_all(prepared, 30, 300, COST, QuadraticCost())
    description = describe_spans(prepared, spans[SLIDING_WINDOW], COST)
    assert description["repeated_tokens"] > 0


def test_describe_spans_reports_consistent_totals():
    prepared = _prepared(2)
    spans = segment_all(prepared, 30, 300, COST, QuadraticCost(), methods=(DP_CALIBRATED,))
    description = describe_spans(prepared, spans[DP_CALIBRATED], COST)
    assert description["processed_tokens"] == prepared.total_tokens
    assert description["repeated_tokens"] == 0
    assert description["num_calls"] == len(description["cuts"]) + 1
    assert description["calibrated_cost_ms"] == pytest.approx(
        description["predicted_latency_ms"] + description["calibrated_cost_breakdown"]["coherence"])


def test_segment_all_respects_requested_methods():
    prepared = _prepared(3)
    spans = segment_all(prepared, 30, 300, COST, methods=(BASELINE, UNIFORM))
    assert list(spans) == [BASELINE, UNIFORM]


def test_every_method_rejects_a_sentence_longer_than_lmax_with_the_same_message():
    prepared = prepare_from_arrays([30, 200, 30], sims=[0.5, 0.5], sentences=["a", "b", "c"])
    for method in METHOD_LABELS:
        with pytest.raises(ValueError, match="La oración 1 tiene 200 tokens y supera lmax=100"):
            segment_all(prepared, 0, 100, COST, QuadraticCost(), methods=(method,))

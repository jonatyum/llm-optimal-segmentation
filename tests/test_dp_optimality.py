import itertools
import random

import pytest

from src.segmentation import config
from src.segmentation.baseline import greedy_cuts
from src.segmentation.corpus import load_corpus
from src.segmentation.cost import CalibratedCost, QuadraticCost, default_cost_model, partition_cost
from src.segmentation.dp import solve_partition, solve_partition_by_k, spans_from_cuts
from src.segmentation.methods import DP_CALIBRATED, PARTITION_METHODS, segment_all
from src.segmentation.preprocess import prepare, prepare_from_arrays, prepare_sentences
from src.segmentation.splitter import split_sentences

LMIN, LMAX = 20, 150
INSTANCES = 200

COST_MODELS = {
    "quadratic": QuadraticCost(coherence_lambda=0.5, fixed_cost=2000.0),
    "quadratic_neutral": QuadraticCost(coherence_lambda=0.5, fixed_cost=2000.0,
                                       single_sentence_coherence=0.5),
    "calibrated": CalibratedCost(fixed_ms=600.0, per_token_ms=0.9, per_token_squared_ms=0.00005,
                                 coherence_weight_ms=120.0),
    "calibrated_strong_quadratic": CalibratedCost(fixed_ms=20.0, per_token_ms=0.9,
                                                  per_token_squared_ms=0.05,
                                                  coherence_weight_ms=30.0),
    "calibrated_linear": CalibratedCost(fixed_ms=600.0, per_token_ms=0.9, coherence_weight_ms=0.0),
}


def random_instance(rng, max_sentences=10):
    n = rng.randint(2, max_sentences)
    tokens = [rng.randint(5, 60) for _ in range(n)]
    sims = [rng.uniform(-0.1, 1.0) for _ in range(n - 1)]
    return prepare_from_arrays(tokens, sims)


def feasible_partitions(prepared, lmin, lmax):
    n = prepared.num_sentences
    for size in range(n):
        for inner in itertools.combinations(range(1, n), size):
            cuts = [*inner, n]
            spans = spans_from_cuts(cuts)
            if all(lmin <= prepared.span_tokens(start, end) <= lmax for start, end in spans):
                yield cuts


def brute_force(prepared, lmin, lmax, model):
    costs = [partition_cost(prepared, spans_from_cuts(cuts), model)
             for cuts in feasible_partitions(prepared, lmin, lmax)]
    return min(costs) if costs else None


@pytest.mark.parametrize("name", COST_MODELS)
def test_dp_matches_exhaustive_search(name):
    model = COST_MODELS[name]
    rng = random.Random(0)
    solved = 0
    for _ in range(INSTANCES):
        prepared = random_instance(rng)
        expected = brute_force(prepared, LMIN, LMAX, model)
        if expected is None:
            with pytest.raises(ValueError):
                solve_partition(prepared, LMIN, LMAX, model)
            continue
        total, cuts = solve_partition(prepared, LMIN, LMAX, model)
        assert total == pytest.approx(expected)
        assert partition_cost(prepared, spans_from_cuts(cuts), model) == pytest.approx(expected)
        solved += 1
    assert solved > INSTANCES // 2


@pytest.mark.parametrize("name", COST_MODELS)
def test_dp_segments_respect_limits(name):
    rng = random.Random(1)
    for _ in range(INSTANCES):
        prepared = random_instance(rng, max_sentences=40)
        try:
            _, cuts = solve_partition(prepared, LMIN, LMAX, COST_MODELS[name])
        except ValueError:
            continue
        assert cuts[-1] == prepared.num_sentences
        for start, end in spans_from_cuts(cuts):
            assert LMIN <= prepared.span_tokens(start, end) <= LMAX


@pytest.mark.parametrize("name", COST_MODELS)
def test_dp_by_k_matches_dp(name):
    model = COST_MODELS[name]
    rng = random.Random(2)
    for _ in range(INSTANCES):
        prepared = random_instance(rng, max_sentences=20)
        try:
            total, cuts = solve_partition(prepared, LMIN, LMAX, model)
        except ValueError:
            continue
        cost_by_k, cuts_by_k = solve_partition_by_k(prepared, LMIN, LMAX, model)
        assert min(cost_by_k.values()) == pytest.approx(total)
        for k, k_cuts in cuts_by_k.items():
            assert len(k_cuts) == k
            assert partition_cost(prepared, spans_from_cuts(k_cuts), model) == pytest.approx(cost_by_k[k])


def test_per_token_coefficient_does_not_change_the_cuts():
    rng = random.Random(3)
    for _ in range(INSTANCES):
        prepared = random_instance(rng, max_sentences=30)
        low = CalibratedCost(fixed_ms=600.0, per_token_ms=0.1, per_token_squared_ms=0.00005,
                             coherence_weight_ms=120.0)
        high = CalibratedCost(fixed_ms=600.0, per_token_ms=7.0, per_token_squared_ms=0.00005,
                              coherence_weight_ms=120.0)
        try:
            _, cuts_low = solve_partition(prepared, LMIN, LMAX, low)
        except ValueError:
            continue
        _, cuts_high = solve_partition(prepared, LMIN, LMAX, high)
        assert cuts_low == cuts_high


def test_without_quadratic_term_dp_uses_minimum_number_of_segments():
    model = CalibratedCost(fixed_ms=600.0, per_token_ms=0.9, coherence_weight_ms=120.0)
    rng = random.Random(4)
    for _ in range(INSTANCES):
        prepared = random_instance(rng)
        counts = [len(cuts) for cuts in feasible_partitions(prepared, LMIN, LMAX)]
        if not counts:
            continue
        _, cuts = solve_partition(prepared, LMIN, LMAX, model)
        assert len(cuts) == min(counts)


def test_among_minimum_partitions_dp_cuts_where_similarity_is_lowest():
    model = CalibratedCost(fixed_ms=600.0, per_token_ms=0.9, coherence_weight_ms=120.0)
    rng = random.Random(5)
    for _ in range(INSTANCES):
        prepared = random_instance(rng)
        candidates = list(feasible_partitions(prepared, LMIN, LMAX))
        if not candidates:
            continue
        fewest = min(len(cuts) for cuts in candidates)

        def cut_similarity(cuts):
            return sum(max(0.0, prepared.sims[cut - 1]) for cut in cuts[:-1])

        best = min(cut_similarity(cuts) for cuts in candidates if len(cuts) == fewest)
        _, cuts = solve_partition(prepared, LMIN, LMAX, model)
        assert cut_similarity(cuts) == pytest.approx(best)


def test_text_that_fits_is_not_segmented():
    model = CalibratedCost(fixed_ms=600.0, per_token_ms=0.9, per_token_squared_ms=0.00005,
                           coherence_weight_ms=120.0)
    prepared = prepare_from_arrays([40, 35, 50, 20], [0.1, 0.0, 0.3])
    _, cuts = solve_partition(prepared, 20, 4096, model)
    assert cuts == [4]


def test_without_coherence_dp_uses_as_many_segments_as_greedy_baseline():
    model = CalibratedCost(fixed_ms=600.0, per_token_ms=0.9, coherence_weight_ms=0.0)
    rng = random.Random(6)
    for _ in range(INSTANCES):
        prepared = random_instance(rng, max_sentences=40)
        _, cuts = solve_partition(prepared, 0, LMAX, model)
        assert len(cuts) == len(greedy_cuts(prepared, LMAX))


def test_dp_cost_never_exceeds_greedy_baseline_cost():
    rng = random.Random(7)
    for name, model in COST_MODELS.items():
        for _ in range(50):
            prepared = random_instance(rng, max_sentences=40)
            total, _ = solve_partition(prepared, 0, LMAX, model)
            baseline = partition_cost(prepared, spans_from_cuts(greedy_cuts(prepared, LMAX)), model)
            assert total <= baseline + 1e-9, name


@pytest.mark.parametrize("lmin, lmax", [(-1, 100), (10, 0), (200, 100)])
def test_invalid_limits_are_rejected(lmin, lmax):
    prepared = prepare_from_arrays([30, 30], [0.5])
    with pytest.raises(ValueError, match="lmin|lmax"):
        solve_partition(prepared, lmin, lmax, COST_MODELS["calibrated"])


EXHAUSTIVE_MAX_SENTENCES = 12


@pytest.fixture(scope="module")
def control_texts():
    return [document["text"] for document in load_corpus(config.CORPUS_CONTROL_PATH)]


@pytest.mark.parametrize("model", [default_cost_model(), QuadraticCost()], ids=["calibrated", "quadratic"])
def test_dp_matches_exhaustive_search_on_the_first_sentences_of_each_control_text(control_texts, model):
    compared = 0
    for text in control_texts:
        prepared = prepare_sentences(split_sentences(text)[:EXHAUSTIVE_MAX_SENTENCES])
        expected = brute_force(prepared, LMIN, LMAX, model)
        if expected is None:
            continue
        total, _ = solve_partition(prepared, LMIN, LMAX, model)
        assert total == pytest.approx(expected)
        compared += 1
    assert compared == len(control_texts)


def test_calibrated_dp_costs_no_more_than_any_comparator_on_the_control_texts(control_texts):
    model = default_cost_model()
    for text in control_texts:
        prepared = prepare(text)
        spans = segment_all(prepared, LMIN, LMAX, model, methods=PARTITION_METHODS)
        dp_cost = partition_cost(prepared, spans[DP_CALIBRATED], model)
        for method, method_spans in spans.items():
            assert dp_cost <= partition_cost(prepared, method_spans, model) + 1e-9, method

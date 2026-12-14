import random

import pytest

from src.segmentation.cost import CalibratedCost
from src.segmentation.dp import spans_from_cuts
from src.segmentation.granularity import result_from_cuts, sentence_cuts, uniform_cuts
from src.segmentation.preprocess import prepare_from_arrays


def _random_prepared(seed, n=40):
    rng = random.Random(seed)
    tokens = [rng.randint(8, 40) for _ in range(n)]
    sims = [rng.random() for _ in range(n - 1)]
    return prepare_from_arrays(tokens, sims)


def _is_partition(prepared, cuts):
    spans = spans_from_cuts(cuts)
    return (spans[0][0] == 0 and spans[-1][1] == prepared.num_sentences
            and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
            and all(end > start for start, end in spans))


def test_sentence_cuts_without_minimum_isolate_every_sentence():
    prepared = prepare_from_arrays([10, 20, 30])
    assert sentence_cuts(prepared) == [1, 2, 3]


def test_sentence_cuts_group_until_the_minimum_is_reached():
    prepared = prepare_from_arrays([10, 15, 30, 5, 5, 40, 5])
    cuts = sentence_cuts(prepared, lmin=20)
    assert cuts == [2, 3, 7]
    assert all(prepared.span_tokens(s, e) >= 20 for s, e in spans_from_cuts(cuts))


@pytest.mark.parametrize("seed", range(20))
def test_sentence_cuts_are_a_valid_partition(seed):
    prepared = _random_prepared(seed)
    cuts = sentence_cuts(prepared, lmin=30)
    assert _is_partition(prepared, cuts)
    assert all(prepared.span_tokens(s, e) >= 30 for s, e in spans_from_cuts(cuts))


@pytest.mark.parametrize("seed", range(20))
def test_uniform_cuts_respect_count_and_limits(seed):
    prepared = _random_prepared(seed)
    cuts = uniform_cuts(prepared, 6, lmin=40, lmax=250)
    assert len(cuts) == 6
    assert _is_partition(prepared, cuts)
    assert all(40 <= prepared.span_tokens(s, e) <= 250 for s, e in spans_from_cuts(cuts))


def test_uniform_cuts_split_equal_sentences_evenly():
    prepared = prepare_from_arrays([10] * 12)
    assert uniform_cuts(prepared, 4, lmin=0, lmax=100) == [3, 6, 9, 12]


def test_uniform_cuts_reject_impossible_count():
    prepared = prepare_from_arrays([10] * 12)
    with pytest.raises(ValueError):
        uniform_cuts(prepared, 2, lmin=0, lmax=30)


def test_result_from_cuts_uses_the_given_cost_model():
    prepared = prepare_from_arrays([10, 20, 30], sims=[0.5, 0.5])
    model = CalibratedCost(fixed_ms=100.0, per_token_ms=1.0, coherence_weight_ms=0.0)
    result = result_from_cuts(prepared, [1, 3], model)
    assert result.num_segments == 2
    assert result.total_cost == pytest.approx(260.0)
    assert [segment.token_count for segment in result.segments] == [10, 50]

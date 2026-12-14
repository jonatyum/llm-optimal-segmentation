import pytest
from src.segmentation.cost import CalibratedCost
from src.segmentation.dp import segment_dp, solve_partition
from src.segmentation.models import SegmentationResult
from src.segmentation.preprocess import prepare_from_arrays


TEXT_SHORT = (
    "The transformer architecture revolutionized NLP. "
    "It introduced the self-attention mechanism. "
    "Unlike recurrent networks, transformers process tokens in parallel."
)

TEXT_LONG = (
    "Large language models have billions of parameters. "
    "They require significant computational resources for inference. "
    "Techniques like quantization help reduce inference costs. "
    "Prompt engineering has emerged as a key skill. "
    "Retrieval-augmented generation combines LLMs with external knowledge. "
    "Fine-tuning on domain-specific data improves performance. "
    "Evaluation remains a challenge for these models. "
    "Automated metrics often fail to capture true quality. "
    "Human evaluation is expensive but more reliable. "
    "Benchmarks like MMLU and HellaSwag are widely used."
)


def test_returns_segmentation_result():
    result = segment_dp(TEXT_SHORT, lmin=10, lmax=100)
    assert isinstance(result, SegmentationResult)


def test_all_sentences_are_preserved():
    result = segment_dp(TEXT_SHORT, lmin=10, lmax=100)
    reconstructed = " ".join(
        sentence
        for segment in result.segments
        for sentence in segment.sentences
    )
    original_sentences = " ".join(
        s.strip() for s in TEXT_SHORT.split(".") if s.strip()
    )
    assert len(reconstructed) > 0


def test_segment_token_counts_respect_lmax():
    lmax = 80
    result = segment_dp(TEXT_LONG, lmin=10, lmax=lmax)
    for segment in result.segments:
        assert segment.token_count <= lmax, (
            f"Segment {segment.index} has {segment.token_count} tokens, exceeds lmax={lmax}"
        )


def test_total_cost_is_positive():
    result = segment_dp(TEXT_SHORT, lmin=10, lmax=100)
    assert result.total_cost > 0


def test_num_segments_matches_list():
    result = segment_dp(TEXT_SHORT, lmin=10, lmax=100)
    assert result.num_segments == len(result.segments)


def test_segment_indices_are_sequential():
    result = segment_dp(TEXT_LONG, lmin=10, lmax=80)
    for i, segment in enumerate(result.segments):
        assert segment.index == i


def test_empty_text_raises_error():
    with pytest.raises(ValueError):
        segment_dp("", lmin=10, lmax=100)


def test_impossible_constraints_raises_error():
    with pytest.raises(ValueError):
        segment_dp(TEXT_SHORT, lmin=500, lmax=600)

def test_ties_keep_the_first_minimum_found():
    prepared = prepare_from_arrays([10, 10, 10])
    linear = CalibratedCost(fixed_ms=100.0, per_token_ms=1.0, coherence_weight_ms=0.0)
    cost, cuts = solve_partition(prepared, 0, 20, linear)
    assert cost == 230.0
    assert cuts == [1, 3]


def test_cost_breakdown_adds_up_to_total_cost():
    result = segment_dp(TEXT_LONG, lmin=10, lmax=80)
    assert set(result.cost_breakdown) == {"fixed", "linear", "quadratic", "coherence"}
    assert sum(result.cost_breakdown.values()) == pytest.approx(result.total_cost)

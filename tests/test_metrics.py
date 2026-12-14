import pytest
from src.segmentation.dp import segment_dp
from src.segmentation.baseline import segment_baseline
from src.segmentation.metrics import compute_metrics, compare, SegmentationMetrics, ComparisonReport


TEXT = (
    "Large language models have billions of parameters. "
    "They require significant computational resources for inference. "
    "Techniques like quantization help reduce inference costs. "
    "Prompt engineering has emerged as a key skill. "
    "Retrieval-augmented generation combines LLMs with external knowledge. "
    "Fine-tuning on domain-specific data improves performance. "
    "Evaluation remains a challenge for these models. "
    "Automated metrics often fail to capture true quality."
)


def test_compute_metrics_returns_correct_type():
    result = segment_dp(TEXT, lmin=10, lmax=100)
    metrics = compute_metrics(result)
    assert isinstance(metrics, SegmentationMetrics)


def test_compute_metrics_total_tokens_is_consistent():
    result = segment_dp(TEXT, lmin=10, lmax=100)
    metrics = compute_metrics(result)
    expected_total = sum(s.token_count for s in result.segments)
    assert metrics.total_tokens == expected_total


def test_compute_metrics_min_max_are_consistent():
    result = segment_dp(TEXT, lmin=10, lmax=100)
    metrics = compute_metrics(result)
    assert metrics.min_tokens <= metrics.avg_tokens_per_segment <= metrics.max_tokens


def test_compute_metrics_std_is_non_negative():
    result = segment_dp(TEXT, lmin=10, lmax=100)
    metrics = compute_metrics(result)
    assert metrics.std_tokens_per_segment >= 0


def test_compare_returns_correct_type():
    dp_result = segment_dp(TEXT, lmin=10, lmax=100)
    base_result = segment_baseline(TEXT, lmax=100)
    report = compare(dp_result, base_result)
    assert isinstance(report, ComparisonReport)


def test_compare_cost_reduction_is_valid_percentage():
    dp_result = segment_dp(TEXT, lmin=10, lmax=100)
    base_result = segment_baseline(TEXT, lmax=100)
    report = compare(dp_result, base_result)
    assert -100.0 <= report.cost_reduction_pct <= 100.0


def test_compare_segment_diff_is_integer():
    dp_result = segment_dp(TEXT, lmin=10, lmax=100)
    base_result = segment_baseline(TEXT, lmax=100)
    report = compare(dp_result, base_result)
    assert isinstance(report.segment_diff, int)

def test_single_sentence_segments_do_not_get_coherence_by_convention():
    from src.segmentation.metrics import compare, compute_metrics, format_optional
    from src.segmentation.models import Segment, SegmentationResult
    singles = SegmentationResult(
        segments=[Segment(index=i, sentences=[s], text=s, token_count=5) for i, s in enumerate(
            ["Primera oración.", "Segunda oración."])],
        total_cost=10.0, num_segments=2)
    metrics = compute_metrics(singles)
    assert metrics.avg_coherence is None
    assert metrics.weighted_coherence is None
    assert metrics.single_sentence_segments == 2
    assert compare(singles, singles).coherence_improvement is None
    assert format_optional(None, "+.4f") == "—"
    assert format_optional(0.25, "+.2f") == "+0.25"


def _prepared_for_summary():
    from src.segmentation.preprocess import prepare_from_arrays
    return prepare_from_arrays([10, 10, 10, 10, 10], sims=[0.9, 0.1, 0.8, 0.3],
                               block_sims=[0.7, 0.2, 0.6, 0.4])


def test_single_sentence_segment_does_not_change_weighted_coherence():
    from src.segmentation.metrics import coherence_summary
    prepared = _prepared_for_summary()
    with_single = coherence_summary(prepared, [(0, 2), (2, 3), (3, 5)])
    assert with_single["weighted_coherence"] == pytest.approx((0.9 + 0.3) / 2)
    assert with_single["single_sentence_segments"] == 1
    assert with_single["coherence_pairs"] == 2


def test_internal_and_cut_similarities_add_up_to_the_text_total():
    from src.segmentation.metrics import coherence_summary
    prepared = _prepared_for_summary()
    for spans in ([(0, 5)], [(0, 2), (2, 5)], [(0, 1), (1, 3), (3, 4), (4, 5)]):
        summary = coherence_summary(prepared, spans)
        internal = (summary["weighted_coherence"] or 0.0) * summary["coherence_pairs"]
        assert internal + summary["sum_cut_similarity"] == pytest.approx(sum(prepared.sims))


def test_cut_block_similarity_uses_block_values():
    from src.segmentation.metrics import coherence_summary
    summary = coherence_summary(_prepared_for_summary(), [(0, 2), (2, 5)])
    assert summary["mean_cut_similarity"] == pytest.approx(0.1)
    assert summary["mean_cut_block_similarity"] == pytest.approx(0.2)

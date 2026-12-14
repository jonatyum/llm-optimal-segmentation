from dataclasses import dataclass
from src.segmentation import config
from src.segmentation.cost import CostModel, QuadraticCost, partition_cost
from src.segmentation.embeddings import segment_coherence
from src.segmentation.models import SegmentationResult
from src.segmentation.preprocess import PreparedText, prepare_sentences


@dataclass
class SegmentationMetrics:
    num_segments: int
    total_cost: float
    avg_tokens_per_segment: float
    std_tokens_per_segment: float
    min_tokens: int
    max_tokens: int
    total_tokens: int
    avg_coherence: float | None
    weighted_coherence: float | None = None
    coherence_pairs: int = 0
    single_sentence_segments: int = 0


@dataclass
class ComparisonReport:
    dp: SegmentationMetrics
    baseline: SegmentationMetrics
    cost_reduction_pct: float
    segment_diff: int
    coherence_improvement: float | None


def compute_metrics(result: SegmentationResult) -> SegmentationMetrics:
    token_counts = [s.token_count for s in result.segments]
    n = len(token_counts)
    total = sum(token_counts)
    avg = total / n
    std = (sum((t - avg) ** 2 for t in token_counts) / n) ** 0.5

    coherence_scores = [
        score for score in (segment_coherence(s.sentences) for s in result.segments)
        if score is not None
    ]
    avg_coherence = sum(coherence_scores) / len(coherence_scores) if coherence_scores else None
    sentence_counts = [len(s.sentences) for s in result.segments]
    pairs = sum(count - 1 for count in sentence_counts if count > 1)
    internal_similarity = sum(
        segment_coherence(s.sentences) * (len(s.sentences) - 1)
        for s in result.segments if len(s.sentences) > 1
    )

    return SegmentationMetrics(
        num_segments=n,
        total_cost=result.total_cost,
        avg_tokens_per_segment=round(avg, 2),
        std_tokens_per_segment=round(std, 2),
        min_tokens=min(token_counts),
        max_tokens=max(token_counts),
        total_tokens=total,
        avg_coherence=round(avg_coherence, 4) if avg_coherence is not None else None,
        weighted_coherence=round(internal_similarity / pairs, 4) if pairs else None,
        coherence_pairs=pairs,
        single_sentence_segments=sum(1 for count in sentence_counts if count == 1),
    )


def format_optional(value: float | None, spec: str = "") -> str:
    if value is None:
        return "—"
    return format(value, spec)


def compare(
    dp_result: SegmentationResult,
    baseline_result: SegmentationResult,
) -> ComparisonReport:
    dp_metrics = compute_metrics(dp_result)
    baseline_metrics = compute_metrics(baseline_result)

    cost_reduction = (
        (baseline_metrics.total_cost - dp_metrics.total_cost)
        / baseline_metrics.total_cost
        * 100
    )

    coherence_improvement = (
        None if dp_metrics.avg_coherence is None or baseline_metrics.avg_coherence is None
        else dp_metrics.avg_coherence - baseline_metrics.avg_coherence
    )

    return ComparisonReport(
        dp=dp_metrics,
        baseline=baseline_metrics,
        cost_reduction_pct=round(cost_reduction, 2),
        segment_diff=baseline_metrics.num_segments - dp_metrics.num_segments,
        coherence_improvement=round(coherence_improvement, 4) if coherence_improvement is not None else None,
    )


def spans_from_result(result) -> list[tuple[int, int]]:
    if all(segment.start >= 0 for segment in result.segments):
        return [(segment.start, segment.end) for segment in result.segments]
    spans = []
    offset = 0
    for segment in result.segments:
        spans.append((offset, offset + len(segment.sentences)))
        offset += len(segment.sentences)
    return spans


def boundary_cuts(spans: list[tuple[int, int]]) -> list[int]:
    return sorted({start for start, _ in spans if start > 0})


def cost_from_spans(
    prepared: PreparedText,
    spans: list[tuple[int, int]],
    cost_model: CostModel,
) -> float:
    return partition_cost(prepared, spans, cost_model)


def coherence_summary(prepared: PreparedText, spans: list[tuple[int, int]]) -> dict:
    pairs = 0
    internal = 0.0
    single = 0
    for start, end in spans:
        if end - start < 2:
            single += 1
            continue
        pairs += end - start - 1
        internal += prepared.prefix_sims[end - 1] - prepared.prefix_sims[start]
    cuts = boundary_cuts(spans)
    cut_similarities = [prepared.sims[cut - 1] for cut in cuts]
    block_sims = prepared.block_sims or prepared.sims
    cut_block_similarities = [block_sims[cut - 1] for cut in cuts]
    return {
        "weighted_coherence": internal / pairs if pairs else None,
        "coherence_pairs": pairs,
        "single_sentence_segments": single,
        "single_sentence_share": single / len(spans) if spans else 0.0,
        "num_cuts": len(cuts),
        "mean_cut_similarity": sum(cut_similarities) / len(cuts) if cuts else None,
        "sum_cut_similarity": sum(cut_similarities),
        "mean_cut_block_similarity": sum(cut_block_similarities) / len(cuts) if cuts else None,
        "sum_cut_block_similarity": sum(cut_block_similarities),
        "mean_block_similarity": sum(block_sims) / len(block_sims) if block_sims else None,
        "mean_adjacent_similarity": (
            sum(prepared.sims) / len(prepared.sims) if prepared.sims else None
        ),
    }


def recompute_full_cost(
    result: SegmentationResult,
    coherence_lambda: float = config.QUADRATIC_COHERENCE_LAMBDA,
    fixed_cost: float = config.QUADRATIC_FIXED_COST,
    model: str = config.TOKENIZER_MODEL,
) -> float:
    """Re-evalúa el costo total de cualquier segmentación con la función completa del DP.

    Permite comparación justa entre DP y baseline porque ambos se evalúan con
    la misma función: t² * (1 + λ*(1-coh)) + Cf, en lugar del total_cost que
    el baseline calcula como pura suma de t².
    """
    sentences = [sentence for segment in result.segments for sentence in segment.sentences]
    if not sentences:
        return 0.0
    spans = []
    offset = 0
    for segment in result.segments:
        spans.append((offset, offset + len(segment.sentences)))
        offset += len(segment.sentences)
    prepared = prepare_sentences(sentences, model=model)
    quadratic = QuadraticCost(coherence_lambda=coherence_lambda, fixed_cost=fixed_cost)
    return cost_from_spans(prepared, spans, quadratic)


def compare_full_cost(
    dp_result: SegmentationResult,
    other_result: SegmentationResult,
    coherence_lambda: float = config.QUADRATIC_COHERENCE_LAMBDA,
    fixed_cost: float = config.QUADRATIC_FIXED_COST,
    model: str = config.TOKENIZER_MODEL,
) -> dict:
    """Compara dos segmentaciones usando la función de costo completa del DP.

    Retorna un dict con los costos recomputados y la reducción porcentual.
    """
    dp_cost = recompute_full_cost(dp_result, coherence_lambda, fixed_cost, model)
    other_cost = recompute_full_cost(other_result, coherence_lambda, fixed_cost, model)
    reduction_pct = (
        (other_cost - dp_cost) / other_cost * 100
        if other_cost > 0 else 0.0
    )
    return {
        "dp_cost": dp_cost,
        "other_cost": other_cost,
        "cost_reduction_pct": round(reduction_pct, 2),
    }

from dataclasses import dataclass
from src.segmentation import config
from src.segmentation.dp import segment_dp, segment_dp_2d, DP2DResult, resolve_cost_model
from src.segmentation.baseline import segment_baseline
from src.segmentation.overlap import segment_dp_overlap
from src.segmentation.sliding_window import segment_sliding_window
from src.segmentation.texttiling import segment_texttiling
from src.segmentation.metrics import compute_metrics, compare, cost_from_spans, spans_from_result
from src.segmentation.preprocess import prepare
from src.segmentation.evaluator import evaluate_segmentation


@dataclass
class FullReport:
    text_length_tokens: int
    num_sentences: int
    suggested_lambda: float
    dp_metrics: dict
    baseline_metrics: dict
    overlap_metrics: dict
    sliding_window_metrics: dict
    texttiling_metrics: dict
    dp_2d_metrics: dict
    dp_2d_analytical: dict
    dp_vs_baseline: dict
    dp_vs_sliding_window: dict
    dp_vs_texttiling: dict
    cost_function: str = "calibrated"
    cost_unit: str = "ms"


def generate_full_report(
    text: str,
    lmin: int = config.LMIN,
    lmax: int = config.LMAX,
    overlap: int = config.SLIDING_WINDOW_OVERLAP,
    model: str = config.TOKENIZER_MODEL,
    coherence_lambda: float | None = None,
    overlap_mu: float = config.OVERLAP_MU,
    fixed_cost: float | None = None,
    run_llm_evaluation: bool = False,
    llm_model: str = config.LLM_MODEL,
) -> FullReport:
    from src.segmentation.splitter import split_sentences
    from src.segmentation.tokenizer import count_tokens
    from src.segmentation.calibration import estimate_optimal_k, validate_calibration, suggest_lambda

    sentences = split_sentences(text)
    total_tokens = count_tokens(text, model=model)
    prepared = prepare(text, model=model)
    cost_model = resolve_cost_model(None, coherence_lambda, fixed_cost)
    quadratic_lambda = config.QUADRATIC_COHERENCE_LAMBDA if coherence_lambda is None else coherence_lambda
    quadratic_fixed_cost = config.QUADRATIC_FIXED_COST if fixed_cost is None else fixed_cost

    def common_cost(result) -> float:
        return cost_from_spans(prepared, spans_from_result(result), cost_model)

    def reduction_pct(other_cost: float, dp_cost: float) -> float:
        return round((other_cost - dp_cost) / other_cost * 100, 2) if other_cost > 0 else 0.0
    lambda_suggested = suggest_lambda(text)

    # correr todos los métodos
    dp_result = segment_dp(text, lmin=lmin, lmax=lmax, model=model, prepared=prepared, cost_model=cost_model)
    baseline_result = segment_baseline(text, lmin=lmin, lmax=lmax, model=model, prepared=prepared,
                                       cost_model=cost_model)
    overlap_result = segment_dp_overlap(
        text, lmin=lmin, lmax=lmax, model=model,
        coherence_lambda=quadratic_lambda,
        overlap_mu=overlap_mu,
        fixed_cost=quadratic_fixed_cost,
        prepared=prepared,
    )
    sw_result = segment_sliding_window(text, lmax=lmax, overlap=overlap, model=model, prepared=prepared,
                                       cost_model=cost_model)
    tt_result = segment_texttiling(text, lmin=lmin, lmax=lmax, model=model, prepared=prepared,
                                   cost_model=cost_model)
    dp2d_result = segment_dp_2d(text, lmin=lmin, lmax=lmax, model=model, prepared=prepared, cost_model=cost_model)
    dp_cost = common_cost(dp_result)
    baseline_cost = common_cost(baseline_result)
    sw_cost = common_cost(sw_result)
    tt_cost = common_cost(tt_result)

    # calibración analítica
    k_analytical = estimate_optimal_k(text, model=model, fixed_cost=quadratic_fixed_cost,
                                      coherence_lambda=quadratic_lambda)
    calibration = validate_calibration(
        text, lmin=lmin, lmax=lmax,
        coherence_lambda=quadratic_lambda,
        fixed_cost=quadratic_fixed_cost,
        model=model,
    )

    # métricas estáticas
    dp_metrics = compute_metrics(dp_result)
    baseline_metrics = compute_metrics(baseline_result)
    tt_metrics = compute_metrics(tt_result)

    dp_vs_baseline = compare(dp_result, baseline_result)
    dp_vs_tt = {
        "dp_cost": dp_cost,
        "other_cost": tt_cost,
        "cost_reduction_pct": reduction_pct(tt_cost, dp_cost),
    }
    dp_vs_sw = {
        "cost_reduction_pct": reduction_pct(sw_cost, dp_cost),
        "segment_diff": sw_result.num_segments - dp_result.num_segments,
        "overlap_token_diff": sw_result.total_overlap_tokens,
    }

    # métricas con LLM real (opcional)
    llm_dp = {}
    llm_baseline = {}
    llm_sw = {}

    if run_llm_evaluation:
        dp_segments = [s.text for s in dp_result.segments]
        base_segments = [s.text for s in baseline_result.segments]
        sw_segments = [s.text for s in sw_result.segments]

        llm_dp = evaluate_segmentation(dp_segments, method="dp", model=llm_model)
        llm_baseline = evaluate_segmentation(base_segments, method="baseline", model=llm_model)
        llm_sw = evaluate_segmentation(sw_segments, method="sliding_window", model=llm_model)

    return FullReport(
        text_length_tokens=total_tokens,
        num_sentences=len(sentences),
        suggested_lambda=lambda_suggested,
        dp_metrics={
            "num_segments": dp_metrics.num_segments,
            "total_cost": dp_cost,
            "avg_tokens": dp_metrics.avg_tokens_per_segment,
            "std_tokens": dp_metrics.std_tokens_per_segment,
            "avg_coherence": dp_metrics.avg_coherence,
            "llm_evaluation": llm_dp,
        },
        baseline_metrics={
            "num_segments": baseline_metrics.num_segments,
            "total_cost": baseline_cost,
            "avg_tokens": baseline_metrics.avg_tokens_per_segment,
            "std_tokens": baseline_metrics.std_tokens_per_segment,
            "avg_coherence": baseline_metrics.avg_coherence,
            "llm_evaluation": llm_baseline,
        },
        overlap_metrics={
            "num_segments": overlap_result.num_segments,
            "total_cost": overlap_result.total_cost,
            "total_overlap_tokens": overlap_result.total_overlap_tokens,
            "llm_evaluation": {},
        },
        sliding_window_metrics={
            "num_segments": sw_result.num_segments,
            "total_cost": sw_cost,
            "total_overlap_tokens": sw_result.total_overlap_tokens,
            "llm_evaluation": llm_sw,
        },
        texttiling_metrics={
            "num_segments": tt_metrics.num_segments,
            "total_cost": tt_cost,
            "avg_tokens": tt_metrics.avg_tokens_per_segment,
            "std_tokens": tt_metrics.std_tokens_per_segment,
            "avg_coherence": tt_metrics.avg_coherence,
        },
        dp_2d_metrics={
            "optimal_k": dp2d_result.num_segments,
            "total_cost": dp2d_result.total_cost,
            "cost_by_k": dp2d_result.cost_by_k,
            "k_analytical": k_analytical,
            "deviation_pct": calibration["deviation_pct"],
            "calibration_valid": calibration["valid"],
            "segments": [
                {
                    "index": s.index,
                    "token_count": s.token_count,
                    "num_sentences": len(s.sentences),
                }
                for s in dp2d_result.segments
            ],
        },
        dp_2d_analytical=calibration,
        dp_vs_baseline={
            "cost_reduction_pct": reduction_pct(baseline_cost, dp_cost),
            "coherence_improvement": dp_vs_baseline.coherence_improvement,
            "segment_diff": dp_vs_baseline.segment_diff,
        },
        dp_vs_sliding_window=dp_vs_sw,
        dp_vs_texttiling=dp_vs_tt,
        cost_function="calibrated" if cost_model.unit == "ms" else "quadratic",
        cost_unit=cost_model.unit,
    )

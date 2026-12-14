from src.segmentation import config
from src.segmentation.baseline import greedy_cuts
from src.segmentation.cost import CalibratedCost, QuadraticCost, partition_breakdown
from src.segmentation.dp import solve_partition, spans_from_cuts
from src.segmentation.granularity import sentence_cuts, uniform_cuts
from src.segmentation.metrics import boundary_cuts, coherence_summary, spans_from_result
from src.segmentation.preprocess import PreparedText
from src.segmentation.sliding_window import window_spans
from src.segmentation.texttiling import segment_texttiling

DP_CALIBRATED = "dp_calibrated"
DP_NO_COHERENCE = "dp_no_coherence"
DP_QUADRATIC = "dp_quadratic"
BASELINE = "baseline"
SLIDING_WINDOW = "sliding_window"
TEXTTILING = "texttiling"
UNIFORM = "uniform_same_k"
SENTENCES = "one_sentence"

METHOD_LABELS = {
    DP_CALIBRATED: "DP calibrado",
    DP_NO_COHERENCE: "DP sin coherencia",
    DP_QUADRATIC: "DP-t² (formulación original)",
    BASELINE: "Baseline",
    SLIDING_WINDOW: "Ventana deslizante",
    TEXTTILING: "TextTiling",
    UNIFORM: "Tamaño uniforme (mismo k)",
    SENTENCES: "Una oración por segmento",
}
MAIN_METHODS = (DP_CALIBRATED, DP_QUADRATIC, BASELINE, SLIDING_WINDOW, TEXTTILING)
PARTITION_METHODS = tuple(method for method in METHOD_LABELS if method != SLIDING_WINDOW)


def without_coherence(cost_model: CalibratedCost) -> CalibratedCost:
    return CalibratedCost(
        fixed_ms=cost_model.fixed_ms,
        per_token_ms=cost_model.per_token_ms,
        per_token_squared_ms=cost_model.per_token_squared_ms,
        coherence_weight_ms=0.0,
    )


def segment_all(
    prepared: PreparedText,
    lmin: int,
    lmax: int,
    cost_model: CalibratedCost,
    quadratic_model: QuadraticCost | None = None,
    overlap: int | None = None,
    methods: tuple[str, ...] = tuple(METHOD_LABELS),
) -> dict[str, list[tuple[int, int]]]:
    if quadratic_model is None:
        quadratic_model = QuadraticCost()
    if overlap is None:
        overlap = lmax * config.SLIDING_WINDOW_OVERLAP // config.LMAX
    builders = {
        DP_CALIBRATED: lambda: spans_from_cuts(solve_partition(prepared, lmin, lmax, cost_model)[1]),
        DP_NO_COHERENCE: lambda: spans_from_cuts(
            solve_partition(prepared, lmin, lmax, without_coherence(cost_model))[1]),
        DP_QUADRATIC: lambda: spans_from_cuts(solve_partition(prepared, lmin, lmax, quadratic_model)[1]),
        BASELINE: lambda: spans_from_cuts(greedy_cuts(prepared, lmax, lmin)),
        SLIDING_WINDOW: lambda: window_spans(prepared, lmax, overlap),
        TEXTTILING: lambda: spans_from_result(
            segment_texttiling("", lmin=lmin, lmax=lmax, prepared=prepared)),
        SENTENCES: lambda: spans_from_cuts(sentence_cuts(prepared, lmin, lmax)),
    }
    spans = {method: builders[method]() for method in methods if method in builders}
    if UNIFORM in methods:
        reference = spans.get(DP_CALIBRATED) or builders[DP_CALIBRATED]()
        spans[UNIFORM] = spans_from_cuts(uniform_cuts(prepared, len(reference), lmin, lmax))
    return {method: spans[method] for method in methods}


def describe_spans(
    prepared: PreparedText,
    spans: list[tuple[int, int]],
    cost_model: CalibratedCost,
    quadratic_model: QuadraticCost | None = None,
) -> dict:
    if quadratic_model is None:
        quadratic_model = QuadraticCost()
    token_counts = [prepared.span_tokens(start, end) for start, end in spans]
    calibrated = partition_breakdown(prepared, spans, cost_model)
    return {
        "num_calls": len(spans),
        "spans": [list(span) for span in spans],
        "cuts": boundary_cuts(spans),
        "token_counts": token_counts,
        "processed_tokens": sum(token_counts),
        "repeated_tokens": sum(token_counts) - prepared.total_tokens,
        "min_tokens": min(token_counts),
        "max_tokens": max(token_counts),
        "predicted_latency_ms": cost_model.predicted_latency_ms(token_counts),
        "calibrated_cost_ms": sum(calibrated.values()),
        "calibrated_cost_breakdown": calibrated,
        "quadratic_cost": sum(partition_breakdown(prepared, spans, quadratic_model).values()),
        "coherence": coherence_summary(prepared, spans),
    }

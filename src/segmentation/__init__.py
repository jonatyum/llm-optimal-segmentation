from src.segmentation.dp import segment_dp, segment_dp_2d, DP2DResult
from src.segmentation.baseline import segment_baseline
from src.segmentation.overlap import segment_dp_overlap
from src.segmentation.sliding_window import segment_sliding_window
from src.segmentation.texttiling import segment_texttiling
from src.segmentation.metrics import (
    compute_metrics,
    compare,
    recompute_full_cost,
    compare_full_cost,
    coherence_summary,
    cost_from_spans,
    format_optional,
    spans_from_result,
)
from src.segmentation.cost import CalibratedCost, QuadraticCost
from src.segmentation.preprocess import PreparedText, prepare
from src.segmentation.embeddings import segment_coherence, get_embeddings, clear_embedding_cache
from src.segmentation.tokenizer import count_tokens, count_tokens_batch
from src.segmentation.splitter import split_sentences
from src.segmentation.evaluator import evaluate_segmentation, compare_evaluations
from src.segmentation.report import generate_full_report, FullReport
from src.segmentation.models import Segment, SegmentationResult
from src.segmentation.calibration import (
    suggest_lambda,
    estimate_optimal_k,
    feasible_segment_counts,
    load_latency_calibration,
    validate_calibration,
)
from src.segmentation.segmentation_metrics import (
    boundaries_from_result,
    pk,
    window_diff,
)

__all__ = [
    "segment_dp",
    "segment_dp_2d",
    "DP2DResult",
    "segment_baseline",
    "segment_dp_overlap",
    "segment_sliding_window",
    "segment_texttiling",
    "compute_metrics",
    "compare",
    "recompute_full_cost",
    "compare_full_cost",
    "coherence_summary",
    "cost_from_spans",
    "format_optional",
    "spans_from_result",
    "CalibratedCost",
    "QuadraticCost",
    "PreparedText",
    "prepare",
    "segment_coherence",
    "get_embeddings",
    "clear_embedding_cache",
    "count_tokens",
    "count_tokens_batch",
    "split_sentences",
    "evaluate_segmentation",
    "compare_evaluations",
    "generate_full_report",
    "FullReport",
    "Segment",
    "SegmentationResult",
    "suggest_lambda",
    "estimate_optimal_k",
    "feasible_segment_counts",
    "load_latency_calibration",
    "validate_calibration",
    "boundaries_from_result",
    "pk",
    "window_diff",
]

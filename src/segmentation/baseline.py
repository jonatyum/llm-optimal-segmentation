from src.segmentation import config
from src.segmentation.cost import CostModel, default_cost_model, partition_cost
from src.segmentation.dp import build_segments, require_sentences_fit, spans_from_cuts, validate_limits
from src.segmentation.models import SegmentationResult
from src.segmentation.preprocess import PreparedText, prepare


def greedy_cuts(prepared: PreparedText, lmax: int, lmin: int = 0) -> list[int]:
    require_sentences_fit(prepared, lmax)
    cuts = []
    start = 0
    for index in range(prepared.num_sentences):
        if index > start and prepared.span_tokens(start, index + 1) > lmax:
            cuts.append(index)
            start = index
    cuts.append(prepared.num_sentences)
    if lmin > 0 and len(cuts) > 1 and prepared.span_tokens(cuts[-2], cuts[-1]) < lmin:
        _repair_short_tail(prepared, cuts, lmin, lmax)
    return cuts


def _repair_short_tail(prepared: PreparedText, cuts: list[int], lmin: int, lmax: int) -> None:
    previous_start = cuts[-3] if len(cuts) > 2 else 0
    end = cuts[-1]
    for cut in range(cuts[-2] - 1, previous_start, -1):
        tail = prepared.span_tokens(cut, end)
        if tail > lmax:
            return
        if tail >= lmin and prepared.span_tokens(previous_start, cut) >= lmin:
            cuts[-2] = cut
            return


def segment_baseline(
    text: str,
    lmax: int = config.LMAX,
    model: str = config.TOKENIZER_MODEL,
    lmin: int = 0,
    max_sentences: int | None = None,
    prepared: PreparedText | None = None,
    cost_model: CostModel | None = None,
) -> SegmentationResult:
    validate_limits(lmin, lmax)
    if prepared is None:
        prepared = prepare(text, model=model, max_sentences=max_sentences)
    cuts = greedy_cuts(prepared, lmax, lmin)
    segments = build_segments(prepared, cuts)
    total_cost = partition_cost(prepared, spans_from_cuts(cuts), cost_model or default_cost_model())
    return SegmentationResult(segments=segments, total_cost=total_cost, num_segments=len(segments))

# sliding_window.py — ventana deslizante con overlap fijo
from dataclasses import dataclass, field
from src.segmentation import config
from src.segmentation.cost import CostModel, default_cost_model, partition_cost
from src.segmentation.dp import require_sentences_fit
from src.segmentation.preprocess import PreparedText, prepare


@dataclass
class SlidingWindowSegment:
    index: int
    sentences: list[str]
    text: str
    token_count: int
    overlap_tokens: int
    overlap_sentences: list[str] = field(default_factory=list)
    start: int = -1
    end: int = -1


@dataclass
class SlidingWindowResult:
    segments: list[SlidingWindowSegment]
    total_cost: float
    num_segments: int
    total_overlap_tokens: int


def window_spans(prepared: PreparedText, lmax: int, overlap: int) -> list[tuple[int, int]]:
    require_sentences_fit(prepared, lmax)
    n = prepared.num_sentences
    spans = []
    start = 0
    while start < n:
        end = start
        while end < n and prepared.span_tokens(start, end + 1) <= lmax:
            end += 1
        if end == start:
            end = start + 1
        spans.append((start, end))
        if end >= n:
            break
        next_start = end
        while next_start - 1 > start and prepared.span_tokens(next_start - 1, end) <= overlap:
            next_start -= 1
        start = next_start
    return spans


def segment_sliding_window(
    text: str,
    lmax: int = config.LMAX,
    overlap: int = config.SLIDING_WINDOW_OVERLAP,
    model: str = config.TOKENIZER_MODEL,
    max_sentences: int | None = None,
    prepared: PreparedText | None = None,
    cost_model: CostModel | None = None,
) -> SlidingWindowResult:
    if overlap >= lmax:
        raise ValueError(
            f"overlap={overlap} must be smaller than lmax={lmax}."
        )

    if prepared is None:
        prepared = prepare(text, model=model, max_sentences=max_sentences)

    spans = window_spans(prepared, lmax, overlap)
    segments = []
    previous_end = 0
    for index, (start, end) in enumerate(spans):
        shared_end = max(start, min(previous_end, end))
        sentences = prepared.sentences[start:end]
        segments.append(SlidingWindowSegment(
            index=index,
            sentences=sentences,
            text=" ".join(sentences),
            token_count=prepared.span_tokens(start, end),
            overlap_tokens=prepared.span_tokens(start, shared_end),
            overlap_sentences=prepared.sentences[start:shared_end],
            start=start,
            end=end,
        ))
        previous_end = end

    total_cost = partition_cost(prepared, spans, cost_model or default_cost_model())
    total_overlap_tokens = sum(s.overlap_tokens for s in segments)

    return SlidingWindowResult(
        segments=segments,
        total_cost=total_cost,
        num_segments=len(segments),
        total_overlap_tokens=total_overlap_tokens,
    )

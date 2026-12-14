from dataclasses import dataclass

from src.segmentation.cost import CostModel, partition_cost
from src.segmentation.dp import (
    build_segments,
    require_sentences_fit,
    solve_partition_by_k,
    spans_from_cuts,
    validate_limits,
)
from src.segmentation.models import SegmentationResult
from src.segmentation.preprocess import PreparedText


@dataclass(frozen=True)
class UniformSizeCost:
    target_tokens: float
    unit: str = "tokens2"

    def segment_cost(self, prepared: PreparedText, start: int, end: int) -> float:
        return (prepared.span_tokens(start, end) - self.target_tokens) ** 2

    def segment_breakdown(self, prepared: PreparedText, start: int, end: int) -> dict[str, float]:
        return {"deviation": self.segment_cost(prepared, start, end)}


def sentence_cuts(prepared: PreparedText, lmin: int = 0, lmax: int | None = None) -> list[int]:
    if lmax is not None:
        require_sentences_fit(prepared, lmax)
    cuts = []
    start = 0
    for index in range(prepared.num_sentences):
        if prepared.span_tokens(start, index + 1) >= lmin:
            cuts.append(index + 1)
            start = index + 1
    if not cuts or cuts[-1] != prepared.num_sentences:
        if cuts:
            cuts.pop()
        cuts.append(prepared.num_sentences)
    return cuts


def uniform_cuts(prepared: PreparedText, num_segments: int, lmin: int, lmax: int) -> list[int]:
    validate_limits(lmin, lmax)
    if num_segments < 1:
        raise ValueError(f"num_segments debe ser mayor o igual que uno y vale {num_segments}.")
    model = UniformSizeCost(prepared.total_tokens / num_segments)
    _, cuts_by_k = solve_partition_by_k(prepared, lmin, lmax, model, max_k=num_segments)
    if num_segments not in cuts_by_k:
        raise ValueError(
            f"No existe una partición en {num_segments} segmentos con lmin={lmin} y lmax={lmax}."
        )
    return cuts_by_k[num_segments]


def result_from_cuts(prepared: PreparedText, cuts: list[int], cost_model: CostModel) -> SegmentationResult:
    segments = build_segments(prepared, cuts)
    total_cost = partition_cost(prepared, spans_from_cuts(cuts), cost_model)
    return SegmentationResult(segments=segments, total_cost=total_cost, num_segments=len(segments))

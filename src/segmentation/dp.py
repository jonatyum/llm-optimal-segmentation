import bisect
from dataclasses import dataclass, field
from typing import Callable

from src.segmentation import config
from src.segmentation.cost import CostModel, QuadraticCost, default_cost_model, partition_breakdown
from src.segmentation.models import Segment, SegmentationResult
from src.segmentation.preprocess import PreparedText, prepare

INF = float("inf")
SegmentCost = Callable[[int, int], float]


@dataclass
class DP2DResult:
    segments: list[Segment]
    total_cost: float
    num_segments: int
    cost_by_k: dict[int, float]
    breakdown_by_k: dict[int, dict[str, float]] = field(default_factory=dict)


def validate_limits(lmin: int, lmax: int) -> None:
    if lmin < 0:
        raise ValueError(f"lmin debe ser mayor o igual que cero y vale {lmin}.")
    if lmax <= 0:
        raise ValueError(f"lmax debe ser mayor que cero y vale {lmax}.")
    if lmin > lmax:
        raise ValueError(f"lmin={lmin} no puede ser mayor que lmax={lmax}.")


def resolve_cost_model(
    cost_model: CostModel | None,
    coherence_lambda: float | None,
    fixed_cost: float | None,
) -> CostModel:
    if cost_model is not None:
        return cost_model
    if coherence_lambda is None and fixed_cost is None:
        return default_cost_model()
    return QuadraticCost(
        coherence_lambda=config.QUADRATIC_COHERENCE_LAMBDA if coherence_lambda is None else coherence_lambda,
        fixed_cost=config.QUADRATIC_FIXED_COST if fixed_cost is None else fixed_cost,
    )


def require_sentences_fit(prepared: PreparedText, lmax: int) -> None:
    for index, tokens in enumerate(prepared.token_lens):
        if tokens > lmax:
            raise ValueError(
                f"La oración {index} tiene {tokens} tokens y supera lmax={lmax}; "
                f"ningún método puede enviarla en una sola llamada."
            )


def _no_segmentation_error(lmin: int, lmax: int) -> ValueError:
    return ValueError(
        f"No valid segmentation found with lmin={lmin}, lmax={lmax}. "
        f"Try relaxing the token constraints."
    )


def _solve(
    cumtok: list[int],
    lmin: int,
    lmax: int,
    segment_cost: SegmentCost,
) -> tuple[list[float], list[int]]:
    n = len(cumtok) - 1
    best = [INF] * (n + 1)
    back = [-1] * (n + 1)
    best[0] = 0.0
    for j in range(1, n + 1):
        i_start = bisect.bisect_left(cumtok, cumtok[j] - lmax, 0, j)
        for i in range(i_start, j):
            if cumtok[j] - cumtok[i] < lmin:
                break
            if best[i] == INF:
                continue
            cost = best[i] + segment_cost(i, j)
            if cost < best[j]:
                best[j] = cost
                back[j] = i
    return best, back


def _backtrack(back: list[int], n: int) -> list[int]:
    cuts = []
    current = n
    while current > 0:
        cuts.append(current)
        current = back[current]
    cuts.reverse()
    return cuts


def _solve_2d(
    cumtok: list[int],
    lmin: int,
    lmax: int,
    max_k: int,
    segment_cost: SegmentCost,
) -> tuple[list[list[float]], list[list[int]]]:
    n = len(cumtok) - 1
    best = [[INF] * (max_k + 1) for _ in range(n + 1)]
    back = [[-1] * (max_k + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    for k in range(1, max_k + 1):
        for j in range(k, n + 1):
            i_start = bisect.bisect_left(cumtok, cumtok[j] - lmax, k - 1, j)
            for i in range(i_start, j):
                if cumtok[j] - cumtok[i] < lmin:
                    break
                if best[i][k - 1] == INF:
                    continue
                cost = best[i][k - 1] + segment_cost(i, j)
                if cost < best[j][k]:
                    best[j][k] = cost
                    back[j][k] = i
    return best, back


def _backtrack_2d(back: list[list[int]], n: int, k: int) -> list[int]:
    cuts = []
    current = n
    while current > 0:
        cuts.append(current)
        current = back[current][k]
        k -= 1
    cuts.reverse()
    return cuts


def spans_from_cuts(cuts: list[int]) -> list[tuple[int, int]]:
    return list(zip([0] + cuts[:-1], cuts))


def build_segments(prepared: PreparedText, cuts: list[int]) -> list[Segment]:
    segments = []
    for index, (start, end) in enumerate(spans_from_cuts(cuts)):
        sentences = prepared.sentences[start:end]
        segments.append(Segment(
            index=index,
            sentences=sentences,
            text=" ".join(sentences),
            token_count=prepared.span_tokens(start, end),
            start=start,
            end=end,
        ))
    return segments


def default_max_k(prepared: PreparedText, lmin: int) -> int:
    if lmin <= 0:
        return prepared.num_sentences
    return max(1, min(prepared.num_sentences, prepared.total_tokens // lmin))


def solve_partition(
    prepared: PreparedText,
    lmin: int,
    lmax: int,
    cost_model: CostModel,
) -> tuple[float, list[int]]:
    validate_limits(lmin, lmax)
    require_sentences_fit(prepared, lmax)
    n = prepared.num_sentences
    best, back = _solve(
        prepared.cumtok, lmin, lmax,
        lambda start, end: cost_model.segment_cost(prepared, start, end),
    )
    if best[n] == INF:
        raise _no_segmentation_error(lmin, lmax)
    return best[n], _backtrack(back, n)


def solve_partition_by_k(
    prepared: PreparedText,
    lmin: int,
    lmax: int,
    cost_model: CostModel,
    max_k: int | None = None,
) -> tuple[dict[int, float], dict[int, list[int]]]:
    validate_limits(lmin, lmax)
    require_sentences_fit(prepared, lmax)
    n = prepared.num_sentences
    if max_k is None:
        max_k = default_max_k(prepared, lmin)
    best, back = _solve_2d(
        prepared.cumtok, lmin, lmax, max_k,
        lambda start, end: cost_model.segment_cost(prepared, start, end),
    )
    cost_by_k = {k: best[n][k] for k in range(1, max_k + 1) if best[n][k] < INF}
    if not cost_by_k:
        raise _no_segmentation_error(lmin, lmax)
    cuts_by_k = {k: _backtrack_2d(back, n, k) for k in cost_by_k}
    return cost_by_k, cuts_by_k


def segment_dp(
    text: str,
    lmin: int = config.LMIN,
    lmax: int = config.LMAX,
    model: str = config.TOKENIZER_MODEL,
    coherence_lambda: float | None = None,
    fixed_cost: float | None = None,
    max_sentences: int | None = None,
    cost_model: CostModel | None = None,
    prepared: PreparedText | None = None,
) -> SegmentationResult:
    validate_limits(lmin, lmax)
    if prepared is None:
        prepared = prepare(text, model=model, max_sentences=max_sentences)
    cost_model = resolve_cost_model(cost_model, coherence_lambda, fixed_cost)
    total_cost, cuts = solve_partition(prepared, lmin, lmax, cost_model)
    segments = build_segments(prepared, cuts)
    return SegmentationResult(segments=segments, total_cost=total_cost, num_segments=len(segments),
                              cost_breakdown=partition_breakdown(prepared, spans_from_cuts(cuts), cost_model))


def segment_dp_2d(
    text: str,
    lmin: int = config.LMIN,
    lmax: int = config.LMAX,
    model: str = config.TOKENIZER_MODEL,
    coherence_lambda: float | None = None,
    max_k: int | None = None,
    fixed_cost: float | None = None,
    max_sentences: int | None = None,
    cost_model: CostModel | None = None,
    prepared: PreparedText | None = None,
) -> DP2DResult:
    validate_limits(lmin, lmax)
    if prepared is None:
        prepared = prepare(text, model=model, max_sentences=max_sentences)
    cost_model = resolve_cost_model(cost_model, coherence_lambda, fixed_cost)
    cost_by_k, cuts_by_k = solve_partition_by_k(prepared, lmin, lmax, cost_model, max_k)
    best_k = min(cost_by_k, key=cost_by_k.get)
    return DP2DResult(
        segments=build_segments(prepared, cuts_by_k[best_k]),
        total_cost=cost_by_k[best_k],
        num_segments=best_k,
        cost_by_k=cost_by_k,
        breakdown_by_k={k: partition_breakdown(prepared, spans_from_cuts(cuts), cost_model)
                        for k, cuts in cuts_by_k.items()},
    )

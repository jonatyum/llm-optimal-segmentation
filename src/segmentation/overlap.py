# overlap.py — DP con overlap como variable de optimización
import bisect
from dataclasses import dataclass
from src.segmentation import config
from src.segmentation.cost import QuadraticCost
from src.segmentation.dp import validate_limits
from src.segmentation.preprocess import PreparedText, prepare

INF = float("inf")


@dataclass
class OverlapSegment:
    index: int
    sentences: list[str]
    text: str
    token_count: int
    overlap_sentences: list[str]
    overlap_tokens: int
    start: int = -1
    end: int = -1


@dataclass
class OverlapSegmentationResult:
    segments: list[OverlapSegment]
    total_cost: float
    num_segments: int
    total_overlap_tokens: int


def overlap_adjustment(
    overlap_tokens: int,
    sims: list[float],
    boundary: int,
    coherence_lambda: float,
    overlap_mu: float,
) -> float:
    if overlap_tokens <= 0 or boundary <= 0 or boundary - 1 >= len(sims):
        return 0.0
    return overlap_mu * overlap_tokens - coherence_lambda * sims[boundary - 1]


def segment_dp_overlap(
    text: str,
    lmin: int = config.LMIN,
    lmax: int = config.LMAX,
    model: str = config.TOKENIZER_MODEL,
    coherence_lambda: float = config.QUADRATIC_COHERENCE_LAMBDA,
    overlap_mu: float = config.OVERLAP_MU,
    max_overlap: int = config.MAX_OVERLAP_SENTENCES,
    fixed_cost: float = config.QUADRATIC_FIXED_COST,
    max_sentences: int | None = None,
    prepared: PreparedText | None = None,
) -> OverlapSegmentationResult:
    validate_limits(lmin, lmax)
    if prepared is None:
        prepared = prepare(text, model=model, max_sentences=max_sentences)
    sentences = prepared.sentences
    n = len(sentences)
    cumtok = prepared.cumtok
    sims = prepared.sims
    prefix_sims = prepared.prefix_sims
    quadratic = QuadraticCost(coherence_lambda=coherence_lambda, fixed_cost=fixed_cost)

    # dp[j][o] = costo mínimo llegando a oración j con o oraciones de overlap
    dp = [[INF] * (max_overlap + 1) for _ in range(n + 1)]
    back = [[(-1, -1)] * (max_overlap + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0

    for j in range(1, n + 1):
        target_min = cumtok[j] - lmax  # span ≤ lmax → cumtok[i] ≥ target_min
        i_start = bisect.bisect_left(cumtok, target_min, 0, j)
        for i in range(i_start, j):
            span = cumtok[j] - cumtok[i]
            if span < lmin:
                break  # span decrece al crecer i
            prev_o = min(range(max_overlap + 1), key=dp[i].__getitem__)
            if dp[i][prev_o] == INF:
                continue
            for o in range(max_overlap + 1):
                overlap_start = max(0, i - o)
                overlap_tokens = cumtok[i] - cumtok[overlap_start]
                cost = (dp[i][prev_o]
                        + quadratic.tokens_cost(span, prefix_sims, overlap_start, j)
                        + overlap_adjustment(overlap_tokens, sims, i, coherence_lambda, overlap_mu))
                if cost < dp[j][o]:
                    dp[j][o] = cost
                    back[j][o] = (i, prev_o)

    # seleccionar overlap óptimo para dp[n]
    best_cost = INF
    best_o = 0
    for o in range(max_overlap + 1):
        if dp[n][o] < best_cost:
            best_cost = dp[n][o]
            best_o = o

    if best_cost == INF:
        raise ValueError(
            f"No valid segmentation found with lmin={lmin}, lmax={lmax}. "
            f"Try relaxing the token constraints."
        )

    # backtracking — reconstruir segmentos con overlap
    cuts = []
    cur = n
    cur_o = best_o
    while cur > 0:
        prev_i, prev_o = back[cur][cur_o]
        cuts.append((cur, cur_o))
        cur = prev_i
        cur_o = prev_o
    cuts.reverse()

    # construir objetos OverlapSegment con metadatos de overlap
    segments = []
    prev = 0
    total_overlap_tokens = 0

    for idx, (cut, o) in enumerate(cuts):
        overlap_start = max(0, prev - o)
        overlap_sents = sentences[overlap_start:prev]
        overlap_toks = cumtok[prev] - cumtok[overlap_start]
        sents = sentences[prev:cut]

        segments.append(OverlapSegment(
            index=idx,
            sentences=sents,
            text=" ".join(sents),
            token_count=cumtok[cut] - cumtok[prev],
            overlap_sentences=overlap_sents,
            overlap_tokens=overlap_toks,
            start=prev,
            end=cut,
        ))
        total_overlap_tokens += overlap_toks
        prev = cut

    return OverlapSegmentationResult(
        segments=segments,
        total_cost=best_cost,
        num_segments=len(segments),
        total_overlap_tokens=total_overlap_tokens,
    )

# texttiling.py — TextTiling adaptado con embeddings semánticos (Hearst 1997, variante moderna)
import numpy as np

from src.segmentation import config
from src.segmentation.cost import CostModel, default_cost_model, partition_cost
from src.segmentation.dp import build_segments, require_sentences_fit, spans_from_cuts
from src.segmentation.embeddings import get_embeddings, cosine_similarity
from src.segmentation.models import SegmentationResult
from src.segmentation.preprocess import PreparedText, prepare


def _block_centroid(embeddings: np.ndarray, start: int, end: int) -> np.ndarray:
    """Centroide medio de embeddings[start:end]. Retorna vector cero si el rango está vacío."""
    if end <= start:
        return np.zeros(embeddings.shape[1] if embeddings.ndim > 1 else 1)
    block = embeddings[start:end]
    return block.mean(axis=0)


def _smooth(values: list[float], passes: int) -> list[float]:
    """Media móvil de ventana 3 aplicada `passes` veces."""
    result = list(values)
    for _ in range(passes):
        smoothed = result[:]
        for i in range(1, len(result) - 1):
            smoothed[i] = (result[i - 1] + result[i] + result[i + 1]) / 3.0
        result = smoothed
    return result


def _depth_scores(values: list[float]) -> list[float]:
    depth = []
    last = len(values) - 1
    for i, value in enumerate(values):
        left = i
        while left > 0 and values[left - 1] >= values[left]:
            left -= 1
        right = i
        while right < last and values[right + 1] >= values[right]:
            right += 1
        depth.append((values[left] - value) + (values[right] - value))
    return depth


def _boundary_candidates(depth: list[float]) -> list[int]:
    if not depth or max(depth) <= 0:
        return []
    cutoff = float(np.mean(depth)) - float(np.std(depth)) / 2.0
    last = len(depth) - 1
    candidates = []
    for i, value in enumerate(depth):
        if value <= 0 or value < cutoff:
            continue
        if i > 0 and depth[i - 1] > value:
            continue
        if i < last and depth[i + 1] > value:
            continue
        candidates.append(i)
    return candidates or [int(np.argmax(depth))]


def segment_texttiling(
    text: str,
    lmin: int = config.LMIN,
    lmax: int = config.LMAX,
    model: str = config.TOKENIZER_MODEL,
    window_size: int = config.TEXTTILING_WINDOW_SIZE,
    smoothing_passes: int = config.TEXTTILING_SMOOTHING_PASSES,
    max_sentences: int | None = None,
    prepared: PreparedText | None = None,
    cost_model: CostModel | None = None,
) -> SegmentationResult:
    """Segmentación TextTiling con comparación de bloques de embeddings semánticos.

    Posición k representa la frontera entre la oración k-1 y la oración k.
    block_sim[k] = coseno entre centroide de oraciones [k-window_size, k)
                   y centroide de oraciones [k, k+window_size).
    """
    if prepared is None:
        prepared = prepare(text, model=model, max_sentences=max_sentences)
    require_sentences_fit(prepared, lmax)
    cost_model = cost_model or default_cost_model()
    sentences = prepared.sentences
    token_lens = prepared.token_lens
    cumtok = prepared.cumtok
    n = len(sentences)

    if n == 1:
        return SegmentationResult(
            segments=build_segments(prepared, [1]),
            total_cost=partition_cost(prepared, [(0, 1)], cost_model),
            num_segments=1,
        )

    embeddings = get_embeddings(sentences)

    # block_sim[k] para k in [1, n-1]: posición de corte entre oración k-1 y k
    block_sim: list[float] = []
    gap_positions: list[int] = []  # índice k del gap (corte antes de oración k)

    for k in range(1, n):
        left_start = max(0, k - window_size)
        right_end = min(n, k + window_size)
        left_centroid = _block_centroid(embeddings, left_start, k)
        right_centroid = _block_centroid(embeddings, k, right_end)
        sim = cosine_similarity(left_centroid, right_centroid)
        block_sim.append(sim)
        gap_positions.append(k)

    # Suavizado
    smoothed = _smooth(block_sim, smoothing_passes)

    depth = _depth_scores(smoothed)
    candidates = [gap_positions[i] for i in _boundary_candidates(depth)]

    candidate_set = set(candidates)

    # Greedy: recorrer oraciones acumulando tokens; cortar en candidatos respetando lmin/lmax.
    # k is the index of the *next* sentence to be added; the segment so far is [seg_start, k).
    # We check whether adding sentence k would push us over lmax BEFORE adding it.
    cut_points: list[int] = []
    seg_start = 0

    for k in range(1, n):
        tokens_with_next = cumtok[k + 1] - cumtok[seg_start]
        tokens_so_far = cumtok[k] - cumtok[seg_start]

        if tokens_with_next > lmax and tokens_so_far >= lmin:
            # Adding sentence k would violate lmax; cut before sentence k
            cut_points.append(k)
            seg_start = k
            continue

        if tokens_so_far >= lmax:
            # Force cut even if segment would be under lmin (unavoidable)
            cut_points.append(k)
            seg_start = k
            continue

        if tokens_so_far >= lmin and k in candidate_set:
            cut_points.append(k)
            seg_start = k

    cuts = cut_points + [n]
    segments = build_segments(prepared, cuts)
    total_cost = partition_cost(prepared, spans_from_cuts(cuts), cost_model)
    return SegmentationResult(segments=segments, total_cost=total_cost, num_segments=len(segments))

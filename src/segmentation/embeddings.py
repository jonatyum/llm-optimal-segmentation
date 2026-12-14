# embeddings.py — coherencia semántica con sentence-transformers
import hashlib
import os
import warnings
from typing import TYPE_CHECKING

import numpy as np

from src.segmentation import config

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

QUIET_LOADING_ENVIRONMENT = {
    "TOKENIZERS_PARALLELISM": "false",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    "TRANSFORMERS_VERBOSITY": "error",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "HUGGINGFACE_HUB_VERBOSITY": "error",
    "TOKENIZERS_VERBOSITY": "error",
}

_model = None  # singleton — se carga una sola vez
DEFAULT_EMBEDDING_MODEL = config.EMBEDDING_MODEL

_fifo_embedding_cache: dict[str, np.ndarray] = {}
_FIFO_CACHE_MAX_SIZE = config.EMBEDDING_CACHE_SIZE


def _get_model() -> "SentenceTransformer":
    global _model
    if _model is None:
        for name, value in QUIET_LOADING_ENVIRONMENT.items():
            os.environ.setdefault(name, value)
        from sentence_transformers import SentenceTransformer
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _model = SentenceTransformer(DEFAULT_EMBEDDING_MODEL, revision=config.EMBEDDING_MODEL_REVISION)
    return _model


def _cache_key(texts: list[str]) -> str:
    combined = "\x00".join(texts)
    return hashlib.md5(combined.encode("utf-8", errors="replace")).hexdigest()


# genera embeddings para una lista de textos — shape: (n, 384)
def get_embeddings(texts: list[str]) -> np.ndarray:
    key = _cache_key(texts)
    if key not in _fifo_embedding_cache:
        if len(_fifo_embedding_cache) >= _FIFO_CACHE_MAX_SIZE:
            # Evict oldest entry (FIFO via insertion order)
            _fifo_embedding_cache.pop(next(iter(_fifo_embedding_cache)))
        model = _get_model()
        _fifo_embedding_cache[key] = model.encode(texts, convert_to_numpy=True)
    return _fifo_embedding_cache[key]


def clear_embedding_cache() -> None:
    """Libera memoria del cache de embeddings."""
    _fifo_embedding_cache.clear()


# similitud coseno en [-1, 1] — invariante a la magnitud
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def compute_coherence_scores(sentences: list[str]) -> list[float]:
    if len(sentences) < 2:
        return []

    embeddings = get_embeddings(sentences)
    scores = []
    for i in range(len(embeddings) - 1):
        score = cosine_similarity(embeddings[i], embeddings[i + 1])
        scores.append(score)
    return scores


# coherencia promedio del segmento: media de similitudes consecutivas
def segment_coherence(sentences: list[str]) -> float | None:
    scores = compute_coherence_scores(sentences)
    if not scores:
        return None
    return float(np.mean(scores))
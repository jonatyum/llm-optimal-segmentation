import math
from dataclasses import dataclass, field

import numpy as np

from src.segmentation import config
from src.segmentation.embeddings import cosine_similarity, get_embeddings
from src.segmentation.splitter import split_sentences
from src.segmentation.tokenizer import count_tokens_batch


@dataclass(frozen=True)
class PreparedText:
    sentences: list[str]
    token_lens: list[int]
    cumtok: list[int]
    sims: list[float] = field(default_factory=list)
    prefix_sims: list[float] = field(default_factory=list)
    block_sims: list[float] = field(default_factory=list)

    @property
    def num_sentences(self) -> int:
        return len(self.sentences)

    @property
    def total_tokens(self) -> int:
        return self.cumtok[-1]

    def span_tokens(self, start: int, end: int) -> int:
        return self.cumtok[end] - self.cumtok[start]


def merge_to_limit(
    sentences: list[str],
    token_lens: list[int],
    max_n: int,
) -> tuple[list[str], list[int]]:
    n = len(sentences)
    if n <= max_n:
        return sentences, token_lens
    group_size = math.ceil(n / max_n)
    merged_sentences = []
    merged_tokens = []
    for i in range(0, n, group_size):
        merged_sentences.append(" ".join(sentences[i:i + group_size]))
        merged_tokens.append(sum(token_lens[i:i + group_size]))
    return merged_sentences, merged_tokens


def build_cumulative_tokens(token_lens: list[int]) -> list[int]:
    cumulative = [0]
    for tokens in token_lens:
        cumulative.append(cumulative[-1] + tokens)
    return cumulative


def build_similarity_arrays(embeddings: np.ndarray) -> tuple[list[float], list[float]]:
    n = len(embeddings)
    sims: list[float] = []
    prefix_sims: list[float] = [0.0] * n
    for k in range(n - 1):
        similarity = cosine_similarity(embeddings[k], embeddings[k + 1])
        sims.append(similarity)
        prefix_sims[k + 1] = prefix_sims[k] + similarity
    return sims, prefix_sims


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def build_block_similarities(embeddings: np.ndarray, block_size: int) -> list[float]:
    if block_size < 1:
        raise ValueError(f"block_size debe ser mayor o igual que uno y vale {block_size}.")
    vectors = np.asarray(embeddings)
    block_sims = []
    for gap in range(1, len(vectors)):
        left = vectors[max(0, gap - block_size):gap].mean(axis=0)
        right = vectors[gap:gap + block_size].mean(axis=0)
        block_sims.append(float(np.dot(_unit(left), _unit(right))))
    return block_sims


def prepare_from_arrays(
    token_lens: list[int],
    sims: list[float] | None = None,
    sentences: list[str] | None = None,
    block_sims: list[float] | None = None,
) -> PreparedText:
    n = len(token_lens)
    if sentences is None:
        sentences = [""] * n
    if sims is None:
        return PreparedText(sentences, list(token_lens), build_cumulative_tokens(token_lens))
    if len(sims) != max(n - 1, 0):
        raise ValueError(f"sims debe tener {max(n - 1, 0)} elementos y tiene {len(sims)}.")
    prefix_sims = [0.0] * n
    for k, similarity in enumerate(sims):
        prefix_sims[k + 1] = prefix_sims[k] + similarity
    if block_sims is None:
        block_sims = sims
    if len(block_sims) != len(sims):
        raise ValueError(f"block_sims debe tener {len(sims)} elementos y tiene {len(block_sims)}.")
    return PreparedText(sentences, list(token_lens), build_cumulative_tokens(token_lens),
                        list(sims), prefix_sims, list(block_sims))


def prepare_sentences(
    sentences: list[str],
    model: str = config.TOKENIZER_MODEL,
    max_sentences: int | None = None,
    with_similarities: bool = True,
    block_size: int = config.COHERENCE_BLOCK_SIZE,
) -> PreparedText:
    if not sentences:
        raise ValueError("No sentences found in input text.")
    token_lens = count_tokens_batch(sentences, model=model)
    if max_sentences is not None:
        sentences, token_lens = merge_to_limit(sentences, token_lens, max_sentences)
    cumtok = build_cumulative_tokens(token_lens)
    if not with_similarities:
        return PreparedText(sentences, token_lens, cumtok)
    embeddings = get_embeddings(sentences)
    sims, prefix_sims = build_similarity_arrays(embeddings)
    block_sims = build_block_similarities(embeddings, block_size)
    return PreparedText(sentences, token_lens, cumtok, sims, prefix_sims, block_sims)


def prepare(
    text: str,
    model: str = config.TOKENIZER_MODEL,
    max_sentences: int | None = None,
    with_similarities: bool = True,
    block_size: int = config.COHERENCE_BLOCK_SIZE,
) -> PreparedText:
    return prepare_sentences(split_sentences(text), model, max_sentences, with_similarities, block_size)

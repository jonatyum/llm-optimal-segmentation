import numpy as np
import pytest

from src.segmentation.preprocess import (
    build_block_similarities,
    build_cumulative_tokens,
    build_similarity_arrays,
    merge_to_limit,
    prepare,
    prepare_from_arrays,
)

TEXT = (
    "Large language models have billions of parameters. "
    "They require significant computational resources for inference. "
    "Techniques like quantization help reduce inference costs. "
    "Prompt engineering has emerged as a key skill."
)


def test_prepare_returns_consistent_lengths():
    prepared = prepare(TEXT)
    n = prepared.num_sentences
    assert n == 4
    assert len(prepared.token_lens) == n
    assert len(prepared.cumtok) == n + 1
    assert len(prepared.sims) == n - 1
    assert len(prepared.prefix_sims) == n
    assert prepared.total_tokens == sum(prepared.token_lens)
    assert prepared.prefix_sims[-1] == pytest.approx(sum(prepared.sims))


def test_prepare_without_similarities_skips_embeddings():
    prepared = prepare(TEXT, with_similarities=False)
    assert prepared.sims == []
    assert prepared.num_sentences == 4


def test_prepare_rejects_empty_text():
    with pytest.raises(ValueError):
        prepare("")


def test_span_tokens_matches_sum_of_sentences():
    prepared = prepare_from_arrays([10, 20, 30, 40])
    assert prepared.span_tokens(1, 3) == 50
    assert prepared.span_tokens(0, 4) == 100


def test_build_cumulative_tokens():
    assert build_cumulative_tokens([3, 4, 5]) == [0, 3, 7, 12]


def test_merge_to_limit_groups_sentences_and_keeps_tokens():
    sentences = [f"s{i}." for i in range(7)]
    merged, tokens = merge_to_limit(sentences, [1] * 7, 3)
    assert len(merged) <= 3
    assert sum(tokens) == 7
    assert " ".join(merged) == " ".join(sentences)


def test_prepare_from_arrays_rejects_wrong_similarity_length():
    with pytest.raises(ValueError, match="sims"):
        prepare_from_arrays([10, 20, 30], [0.5])


def test_block_similarities_with_block_of_one_match_pair_similarities():
    embeddings = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [-1.0, 0.0]])
    sims, _ = build_similarity_arrays(embeddings)
    assert build_block_similarities(embeddings, 1) == pytest.approx(sims)


def test_block_similarities_average_neighbouring_sentences():
    embeddings = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    assert build_block_similarities(embeddings, 2) == pytest.approx([2 ** -0.5, 0.0, 2 ** -0.5])


def test_block_similarities_reject_invalid_block_size():
    with pytest.raises(ValueError):
        build_block_similarities(np.array([[1.0, 0.0], [0.0, 1.0]]), 0)


def test_prepare_from_arrays_uses_pair_similarities_when_blocks_are_missing():
    prepared = prepare_from_arrays([10, 20, 30], sims=[0.2, 0.8])
    assert prepared.block_sims == [0.2, 0.8]


def test_prepare_from_arrays_rejects_wrong_block_similarity_length():
    with pytest.raises(ValueError):
        prepare_from_arrays([10, 20, 30], sims=[0.2, 0.8], block_sims=[0.5])

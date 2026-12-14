import json

import pytest

from src.segmentation import config
from src.segmentation.corpus import require_frozen_corpus

RANGES = {"5k": (4300, 6500), "8k": (6500, 10000), "12k": (10000, 15000)}


def _load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


@pytest.mark.parametrize("path,splits,count", [
    (config.CORPUS_LONG_PATH, {"dev", "eval"}, 15),
    (config.CORPUS_REAL_PATH, {"real"}, 3),
])
def test_long_corpora_follow_the_format_and_length_ranges(path, splits, count):
    documents = _load(path)
    assert len(documents) == count
    assert len({document["id"] for document in documents}) == count
    for document in documents:
        assert document["split"] in splits
        low, high = RANGES[document["length_group"]]
        assert low <= document["gemma_tokens"] <= high
        assert document["gemma_tokens"] > config.LLM_NUM_CTX
        assert document["num_sections"] == len(document["sections"]) >= 2
        assert document["gemma_tokens"] == sum(section["gemma_tokens"] for section in document["sections"])
        paragraphs = [p["text"] for section in document["sections"] for p in section["paragraphs"]]
        assert document["num_paragraphs"] == len(paragraphs)
        assert all(text.strip() for text in paragraphs)


def test_long_corpus_has_one_development_document_per_length_group():
    development = [d for d in _load(config.CORPUS_LONG_PATH) if d["split"] == "dev"]
    assert sorted(d["length_group"] for d in development) == ["12k", "5k", "8k"]


def test_real_documents_record_their_source_and_license():
    for document in _load(config.CORPUS_REAL_PATH):
        source = document["source"]
        assert source["license"] == "CC BY-SA 4.0"
        assert source["url"].endswith(str(source["revision_id"]))
        assert source["revision_timestamp"]


@pytest.mark.parametrize("path", [config.CORPUS_LONG_PATH, config.CORPUS_REAL_PATH])
def test_frozen_corpora_match_their_registered_hash(path):
    assert require_frozen_corpus(path) == config.FROZEN_CORPUS_SHA256[path]

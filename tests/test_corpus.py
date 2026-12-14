import json

import pytest

from src.segmentation import corpus as corpus_module
from src.segmentation.corpus import corpus_sha256, document_sentences, load_corpus, prepare_document, require_frozen_corpus


def _fake_split(text):
    return [part.strip() + "." for part in text.split(".") if part.strip()]


@pytest.fixture(autouse=True)
def simple_splitter(monkeypatch):
    monkeypatch.setattr(corpus_module, "split_sentences", _fake_split)


DOCUMENT = {
    "id": "doc",
    "split": "dev",
    "sections": [
        {"paragraphs": [{"text": "A uno. A dos."}, {"text": "A tres."}]},
        {"paragraphs": [{"text": "B uno."}, {"text": "B dos. B tres."}]},
    ],
}


def test_document_sentences_mark_section_and_paragraph_cuts():
    sentences, section_cuts, paragraph_cuts = document_sentences(DOCUMENT)
    assert sentences == ["A uno.", "A dos.", "A tres.", "B uno.", "B dos.", "B tres."]
    assert section_cuts == [3]
    assert paragraph_cuts == [2, 4]


def test_document_without_sections_uses_plain_text():
    sentences, section_cuts, paragraph_cuts = document_sentences({"id": "x", "text": "Uno. Dos."})
    assert sentences == ["Uno.", "Dos."]
    assert section_cuts == [] and paragraph_cuts == []


def test_prepare_document_keeps_reference_cuts(monkeypatch):
    monkeypatch.setattr("src.segmentation.preprocess.count_tokens_batch",
                        lambda texts, model: [len(t) for t in texts])
    document = prepare_document(DOCUMENT, model="gpt-4o", with_similarities=False)
    assert document.id == "doc"
    assert document.prepared.num_sentences == 6
    assert document.section_cuts == [3]


def test_load_corpus_filters_by_split_and_hash_is_stable(tmp_path):
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps([DOCUMENT, {**DOCUMENT, "id": "otro", "split": "eval"}]), encoding="utf-8")
    assert [d["id"] for d in load_corpus(str(path), "eval")] == ["otro"]
    assert len(load_corpus(str(path))) == 2
    assert corpus_sha256(str(path)) == corpus_sha256(str(path))
    assert len(corpus_sha256(str(path))) == 64


def test_require_frozen_corpus_rejects_a_modified_file(tmp_path):
    path = tmp_path / "corpus.json"
    path.write_text("[]", encoding="utf-8")
    digest = corpus_sha256(str(path))
    assert require_frozen_corpus(str(path), {str(path): digest}) == digest
    path.write_text("[ ]", encoding="utf-8")
    with pytest.raises(ValueError, match="cambió después de congelarlo"):
        require_frozen_corpus(str(path), {str(path): digest})


def test_unregistered_corpus_is_not_checked(tmp_path):
    path = tmp_path / "corpus.json"
    path.write_text("[]", encoding="utf-8")
    assert require_frozen_corpus(str(path), {}) == corpus_sha256(str(path))

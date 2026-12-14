import hashlib
import json
import os
from dataclasses import dataclass, field

from src.segmentation import config
from src.segmentation.preprocess import PreparedText, prepare_sentences
from src.segmentation.splitter import split_sentences


@dataclass(frozen=True)
class PreparedDocument:
    id: str
    prepared: PreparedText
    section_cuts: list[int] = field(default_factory=list)
    paragraph_cuts: list[int] = field(default_factory=list)


def load_corpus(path: str, split: str | None = None) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        documents = json.load(handle)
    if split is None:
        return documents
    return [document for document in documents if document.get("split") == split]


def corpus_sha256(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def require_frozen_corpus(path: str, frozen: dict[str, str] = config.FROZEN_CORPUS_SHA256) -> str:
    digest = corpus_sha256(path)
    expected = frozen.get(os.path.abspath(path))
    if expected is not None and digest != expected:
        raise ValueError(f"El corpus {path} cambió después de congelarlo: SHA-256 {digest}, esperado {expected}.")
    return digest


def document_sentences(document: dict) -> tuple[list[str], list[int], list[int]]:
    if "sections" not in document:
        return split_sentences(document["text"]), [], []
    sentences: list[str] = []
    section_cuts: list[int] = []
    paragraph_cuts: list[int] = []
    for section_index, section in enumerate(document["sections"]):
        for paragraph_index, paragraph in enumerate(section["paragraphs"]):
            if sentences and paragraph_index == 0 and section_index > 0:
                section_cuts.append(len(sentences))
            elif sentences:
                paragraph_cuts.append(len(sentences))
            sentences.extend(split_sentences(paragraph["text"]))
    return sentences, section_cuts, paragraph_cuts


def prepare_document(
    document: dict,
    model: str = config.TOKENIZER_MODEL,
    with_similarities: bool = True,
    block_size: int = config.COHERENCE_BLOCK_SIZE,
) -> PreparedDocument:
    sentences, section_cuts, paragraph_cuts = document_sentences(document)
    prepared = prepare_sentences(sentences, model=model, with_similarities=with_similarities,
                                 block_size=block_size)
    return PreparedDocument(document["id"], prepared, section_cuts, paragraph_cuts)

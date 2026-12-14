# splitter.py — detección de oraciones con spaCy
import re

import spacy

from src.segmentation import config

_nlp = None  # singleton — se carga una sola vez
_CHUNK_SIZE = 800_000  # máx chars por chunk (spaCy limita a 1M por defecto)
_ZERO_WIDTH_CHARACTERS = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load(config.SPACY_MODEL)
    return _nlp


def _split_into_chunks(text: str) -> list[str]:
    """Divide texto largo en chunks respetando límite de spaCy, cortando en párrafos."""
    if len(text) <= _CHUNK_SIZE:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + _CHUNK_SIZE
        if end >= len(text):
            chunks.append(text[start:])
            break
        # Preferir corte en párrafo → salto de línea → punto
        for sep in ('\n\n', '\n', '. ', ' '):
            pos = text.rfind(sep, start, end)
            if pos > start:
                end = pos + len(sep)
                break
        chunks.append(text[start:end])
        start = end
    return chunks


def _visible_positions(text: str) -> list[int]:
    return [index for index, character in enumerate(text) if not _ZERO_WIDTH_CHARACTERS.match(character)]


def _extend_over_zero_width(text: str, end: int) -> int:
    while end < len(text) and _ZERO_WIDTH_CHARACTERS.match(text[end]):
        end += 1
    return end


def _split_chunk(nlp, chunk: str) -> list[str]:
    positions = _visible_positions(chunk)
    visible_text = "".join(chunk[index] for index in positions)
    sentences = []
    for sentence in nlp(visible_text).sents:
        if not sentence.text.strip():
            continue
        start = positions[sentence.start_char]
        end = _extend_over_zero_width(chunk, positions[sentence.end_char - 1] + 1)
        sentences.append(chunk[start:end].strip())
    return sentences


def split_sentences(text: str) -> list[str]:
    nlp = _get_nlp()
    text = text.strip()
    sentences = []
    for chunk in _split_into_chunks(text):
        sentences.extend(_split_chunk(nlp, chunk))
    return sentences

import json

import pytest

from src.segmentation import config, tokenizer


@pytest.fixture
def ollama_counts(tmp_path, monkeypatch):
    path = tmp_path / "token_counts.json"
    requested = []

    def fake_request(text, model):
        requested.append(text)
        return len(text.split())

    monkeypatch.setattr(config, "TOKEN_COUNTS_PATH", str(path))
    monkeypatch.setattr(tokenizer, "_ollama_counts", None)
    monkeypatch.setattr(tokenizer, "_request_ollama_count", fake_request)
    return path, requested


def test_tiktoken_models_count_without_cache():
    assert tokenizer.count_tokens_batch(["hola mundo", ""], model="gpt-4o")[1] == 0
    assert tokenizer.count_tokens("hola mundo", model="gpt-4o") > 0


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        tokenizer.count_tokens("hola", model="modelo-inexistente")


def test_ollama_counts_are_requested_once_and_saved(ollama_counts):
    path, requested = ollama_counts
    texts = ["uno dos tres", "cuatro cinco", "uno dos tres"]
    assert tokenizer.count_tokens_batch(texts, model="gemma2:2b") == [3, 2, 3]
    assert requested == ["uno dos tres", "cuatro cinco"]
    assert tokenizer.count_tokens_batch(texts, model="gemma2:2b") == [3, 2, 3]
    assert len(requested) == 2
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert sorted(saved["gemma2:2b"].values()) == [2, 3]


def test_ollama_counts_are_read_from_saved_file(ollama_counts, monkeypatch):
    path, requested = ollama_counts
    tokenizer.count_tokens_batch(["uno dos tres"], model="gemma2:2b")
    monkeypatch.setattr(tokenizer, "_ollama_counts", None)
    assert tokenizer.count_tokens("uno dos tres", model="gemma2:2b") == 3
    assert requested == ["uno dos tres"]

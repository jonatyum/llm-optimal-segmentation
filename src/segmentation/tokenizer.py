import hashlib
import json
import os

import ollama
import tiktoken

from src.segmentation import config
from src.segmentation.llm_client import require_local_server

SUPPORTED_MODELS = {
    "gpt-4o": "o200k_base",
    "gpt-4": "cl100k_base",
    "gpt-3.5-turbo": "cl100k_base",
}
OLLAMA_MODELS = {"gemma2:2b"}

DEFAULT_MODEL = config.TOKENIZER_MODEL

_ollama_counts: dict[str, dict[str, int]] | None = None


def get_encoder(model: str = DEFAULT_MODEL) -> tiktoken.Encoding:
    encoding_name = SUPPORTED_MODELS.get(model)
    if not encoding_name:
        raise ValueError(f"Model '{model}' not supported. Choose from: {list(SUPPORTED_MODELS)}")
    return tiktoken.get_encoding(encoding_name)


def _text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _load_ollama_counts() -> dict[str, dict[str, int]]:
    global _ollama_counts
    if _ollama_counts is None:
        if os.path.exists(config.TOKEN_COUNTS_PATH):
            with open(config.TOKEN_COUNTS_PATH, encoding="utf-8") as handle:
                _ollama_counts = json.load(handle)
        else:
            _ollama_counts = {}
    return _ollama_counts


def _save_ollama_counts() -> None:
    os.makedirs(os.path.dirname(config.TOKEN_COUNTS_PATH), exist_ok=True)
    temporary_path = f"{config.TOKEN_COUNTS_PATH}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as handle:
        json.dump(_ollama_counts, handle, sort_keys=True)
    os.replace(temporary_path, config.TOKEN_COUNTS_PATH)


def _request_ollama_count(text: str, model: str) -> int:
    if not text:
        return 0
    require_local_server()
    response = ollama.generate(
        model=model,
        prompt=text,
        raw=True,
        options={"num_predict": 1, "temperature": 0, "num_ctx": config.LLM_NUM_CTX},
    )
    if response.prompt_eval_count is None:
        raise RuntimeError(f"Ollama no devolvió el número de tokens leídos para el modelo {model}.")
    return response.prompt_eval_count - 1


def _count_with_ollama(texts: list[str], model: str) -> list[int]:
    counts = _load_ollama_counts().setdefault(model, {})
    pending = {_text_key(text): text for text in texts if _text_key(text) not in counts}
    for key, text in pending.items():
        counts[key] = _request_ollama_count(text, model)
    if pending:
        _save_ollama_counts()
    return [counts[_text_key(text)] for text in texts]


def count_tokens(text: str, model: str = DEFAULT_MODEL) -> int:
    return count_tokens_batch([text], model=model)[0]


def count_tokens_batch(texts: list[str], model: str = DEFAULT_MODEL) -> list[int]:
    if model in OLLAMA_MODELS:
        return _count_with_ollama(texts, model)
    encoder = get_encoder(model)
    return [len(encoder.encode(t)) for t in texts]

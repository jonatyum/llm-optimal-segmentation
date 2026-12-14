import os
import time
from dataclasses import dataclass
from urllib.parse import urlparse

import ollama

from src.segmentation import config

DEFAULT_MODEL = config.LLM_MODEL
LOCAL_HOSTS = {"", "localhost", "127.0.0.1", "0.0.0.0", "::1"}


@dataclass
class InferenceResult:
    prompt: str
    response: str
    model: str
    latency_ms: float
    prompt_tokens: int
    response_tokens: int
    total_tokens: int
    prompt_eval_ms: float = 0.0
    response_eval_ms: float = 0.0
    load_ms: float = 0.0
    total_ms: float = 0.0


def default_options(num_predict: int = config.LLM_NUM_PREDICT) -> dict:
    return {
        "temperature": config.LLM_TEMPERATURE,
        "seed": config.LLM_SEED,
        "num_ctx": config.LLM_NUM_CTX,
        "num_predict": num_predict,
    }


def is_local_server() -> bool:
    host = os.environ.get("OLLAMA_HOST", "")
    if not host:
        return True
    parsed = urlparse(host if "//" in host else f"//{host}")
    return (parsed.hostname or "") in LOCAL_HOSTS


def require_local_server() -> None:
    if not is_local_server():
        raise RuntimeError("OLLAMA_HOST apunta a un servidor remoto; las mediciones solo se hacen en local.")


def _milliseconds(nanoseconds: int | None) -> float:
    return (nanoseconds or 0) / 1e6


def run_inference(
    prompt: str,
    model: str = DEFAULT_MODEL,
    system_prompt: str = config.LLM_SYSTEM_PROMPT,
    options: dict | None = None,
) -> InferenceResult:
    start = time.perf_counter()

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        options=default_options() if options is None else options,
    )

    latency_ms = (time.perf_counter() - start) * 1000

    message = response.message.content
    prompt_tokens = response.prompt_eval_count or 0
    response_tokens = response.eval_count or 0

    return InferenceResult(
        prompt=prompt,
        response=message,
        model=model,
        latency_ms=round(latency_ms, 2),
        prompt_tokens=prompt_tokens,
        response_tokens=response_tokens,
        total_tokens=prompt_tokens + response_tokens,
        prompt_eval_ms=_milliseconds(response.prompt_eval_duration),
        response_eval_ms=_milliseconds(response.eval_duration),
        load_ms=_milliseconds(response.load_duration),
        total_ms=_milliseconds(response.total_duration),
    )


def run_segmented_inference(
    segments: list[str],
    model: str = DEFAULT_MODEL,
    system_prompt: str = config.LLM_SYSTEM_PROMPT,
    options: dict | None = None,
) -> list[InferenceResult]:
    return [
        run_inference(prompt=segment, model=model, system_prompt=system_prompt, options=options)
        for segment in segments
    ]

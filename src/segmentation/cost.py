import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from src.segmentation import config
from src.segmentation.preprocess import PreparedText


class CostModel(Protocol):
    unit: str

    def segment_cost(self, prepared: PreparedText, start: int, end: int) -> float: ...

    def segment_breakdown(self, prepared: PreparedText, start: int, end: int) -> dict[str, float]: ...


def _require_non_negative(**values: float) -> None:
    for name, value in values.items():
        if value < 0:
            raise ValueError(f"{name} debe ser mayor o igual que cero y vale {value}.")


def average_coherence(prefix_sims: list[float], start: int, end: int, default: float) -> float:
    n_pairs = end - start - 1
    if n_pairs <= 0:
        return default
    return (prefix_sims[end - 1] - prefix_sims[start]) / n_pairs


@dataclass(frozen=True)
class QuadraticCost:
    coherence_lambda: float = config.QUADRATIC_COHERENCE_LAMBDA
    fixed_cost: float = config.QUADRATIC_FIXED_COST
    single_sentence_coherence: float = config.QUADRATIC_SINGLE_SENTENCE_COHERENCE
    unit: str = "tokens2"

    def __post_init__(self) -> None:
        _require_non_negative(coherence_lambda=self.coherence_lambda, fixed_cost=self.fixed_cost)

    def tokens_cost(self, token_count: int, prefix_sims: list[float], start: int, end: int) -> float:
        coherence = average_coherence(prefix_sims, start, end, self.single_sentence_coherence)
        coherence_factor = 1.0 + self.coherence_lambda * (1.0 - coherence)
        return float(token_count ** 2) * coherence_factor + self.fixed_cost

    def segment_cost(self, prepared: PreparedText, start: int, end: int) -> float:
        return self.tokens_cost(prepared.span_tokens(start, end), prepared.prefix_sims, start, end)

    def segment_breakdown(self, prepared: PreparedText, start: int, end: int) -> dict[str, float]:
        quadratic = float(prepared.span_tokens(start, end) ** 2)
        total = self.segment_cost(prepared, start, end)
        return {
            "fixed": self.fixed_cost,
            "quadratic": quadratic,
            "coherence": total - quadratic - self.fixed_cost,
        }


@dataclass(frozen=True)
class CalibratedCost:
    fixed_ms: float
    per_token_ms: float
    per_token_squared_ms: float = 0.0
    coherence_weight_ms: float = config.COHERENCE_WEIGHT_MS
    unit: str = "ms"

    def __post_init__(self) -> None:
        _require_non_negative(
            fixed_ms=self.fixed_ms,
            per_token_ms=self.per_token_ms,
            per_token_squared_ms=self.per_token_squared_ms,
            coherence_weight_ms=self.coherence_weight_ms,
        )

    @classmethod
    def from_calibration(
        cls,
        path: str = config.LATENCY_CALIBRATION_PATH,
        coherence_weight_ms: float = config.COHERENCE_WEIGHT_MS,
    ) -> "CalibratedCost":
        with open(path, encoding="utf-8") as handle:
            coefficients = json.load(handle)["cost_model"]
        return cls(
            fixed_ms=coefficients["fixed_ms"],
            per_token_ms=coefficients["per_token_ms"],
            per_token_squared_ms=coefficients["per_token_squared_ms"],
            coherence_weight_ms=coherence_weight_ms,
        )

    def boundary_similarity(self, prepared: PreparedText, start: int) -> float:
        similarities = prepared.block_sims or prepared.sims
        if start <= 0 or not similarities:
            return 0.0
        return max(0.0, similarities[start - 1])

    def segment_breakdown(self, prepared: PreparedText, start: int, end: int) -> dict[str, float]:
        tokens = prepared.span_tokens(start, end)
        return {
            "fixed": self.fixed_ms,
            "linear": self.per_token_ms * tokens,
            "quadratic": self.per_token_squared_ms * tokens * tokens,
            "coherence": self.coherence_weight_ms * self.boundary_similarity(prepared, start),
        }

    def segment_cost(self, prepared: PreparedText, start: int, end: int) -> float:
        return sum(self.segment_breakdown(prepared, start, end).values())

    def predicted_latency_ms(self, token_counts: list[int]) -> float:
        return sum(
            self.fixed_ms + self.per_token_ms * tokens + self.per_token_squared_ms * tokens * tokens
            for tokens in token_counts
        )


@lru_cache(maxsize=4)
def default_cost_model(path: str = config.LATENCY_CALIBRATION_PATH) -> CalibratedCost:
    return CalibratedCost.from_calibration(path)


def partition_cost(prepared: PreparedText, spans: list[tuple[int, int]], model: CostModel) -> float:
    return sum(model.segment_cost(prepared, start, end) for start, end in spans)


def partition_breakdown(
    prepared: PreparedText,
    spans: list[tuple[int, int]],
    model: CostModel,
) -> dict[str, float]:
    totals: dict[str, float] = {}
    for start, end in spans:
        for name, value in model.segment_breakdown(prepared, start, end).items():
            totals[name] = totals.get(name, 0.0) + value
    return totals

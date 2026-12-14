import json
import math
import os
from dataclasses import dataclass

import numpy as np

from src.segmentation import config
from src.segmentation.embeddings import get_embeddings, cosine_similarity
from src.segmentation.preprocess import PreparedText, prepare
from src.segmentation.splitter import split_sentences
from src.segmentation.tokenizer import count_tokens


def suggest_lambda(text: str) -> float:
    """Sugiere un valor de lambda basado en la variabilidad de coherencia del texto.

    Calcula el coeficiente de variación (CV = std/mean) de las similitudes coseno
    entre pares de oraciones consecutivas:
    - CV < 0.2  → coherencia muy uniforme  → lambda = 0.3
    - CV < 0.4  → coherencia moderada      → lambda = 0.5
    - CV >= 0.4 → coherencia muy variable  → lambda = 0.8
    """
    sentences = split_sentences(text)
    if len(sentences) < 2:
        return 0.5

    embeddings = get_embeddings(sentences)
    scores = [
        cosine_similarity(embeddings[i], embeddings[i + 1])
        for i in range(len(embeddings) - 1)
    ]

    mean_score = float(np.mean(scores))
    std_score = float(np.std(scores))

    if mean_score == 0:
        return 0.5

    cv = std_score / mean_score

    if cv < 0.2:
        return 0.3
    elif cv < 0.4:
        return 0.5
    else:
        return 0.8


def estimate_optimal_k(
    text: str,
    model: str = config.TOKENIZER_MODEL,
    fixed_cost: float = config.QUADRATIC_FIXED_COST,
    coherence_lambda: float = 0.0,
) -> int:
    """Estima el número óptimo de segmentos k*.

    Fórmula derivada minimizando:
        total_cost(k) = N²/k * (1 + λ*(1-coh_avg)) + k*Cf
    → k* = N * sqrt((1 + λ*(1-coh_avg)) / Cf)

    Para λ=0 equivale a la fórmula anterior k* = N/sqrt(Cf).
    """
    n_tokens = count_tokens(text, model=model)
    if fixed_cost <= 0:
        return 1

    scaling = 1.0
    if coherence_lambda > 0:
        sentences = split_sentences(text)
        if len(sentences) >= 2:
            embeddings = get_embeddings(sentences)
            sims = [
                cosine_similarity(embeddings[k], embeddings[k + 1])
                for k in range(len(embeddings) - 1)
            ]
            coh_avg = float(np.mean(sims))
            scaling = 1.0 + coherence_lambda * (1.0 - coh_avg)

    k_star = n_tokens * np.sqrt(scaling / fixed_cost)
    return max(1, round(k_star))


@dataclass(frozen=True)
class _FeasibilityCost:
    unit: str = "segments"

    def segment_cost(self, prepared: PreparedText, start: int, end: int) -> float:
        return 0.0

    def segment_breakdown(self, prepared: PreparedText, start: int, end: int) -> dict[str, float]:
        return {}


def minimum_segments_bound(total_tokens: int, lmax: int) -> int:
    return max(1, math.ceil(total_tokens / lmax))


def feasible_segment_counts(prepared: PreparedText, lmin: int, lmax: int) -> list[int]:
    from src.segmentation.dp import solve_partition_by_k
    cost_by_k, _ = solve_partition_by_k(prepared, lmin, lmax, _FeasibilityCost())
    return sorted(cost_by_k)


def nearest_feasible(k: int, feasible: list[int]) -> int:
    return min(feasible, key=lambda candidate: (abs(candidate - k), candidate))


def load_latency_calibration(path: str = config.LATENCY_CALIBRATION_PATH) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No existe {path}. Ejecuta experiments/latency_calibration.py con Ollama local."
        )
    with open(path, encoding="utf-8") as handle:
        calibration = json.load(handle)
    environment = calibration["task"]["environment"]
    return {
        "cost_model": calibration["cost_model"],
        "measured_at": environment["measured_at"],
        "model": environment["model"],
        "model_digest": environment["model_digest"],
        "processor": environment["processor"],
        "r2_linear": calibration["task"]["fits"]["linear"]["r2"],
        "r2_quadratic": calibration["task"]["fits"]["quadratic"]["r2"],
        "r2_pure_quadratic": calibration["task"]["fits"]["pure_quadratic"]["r2"],
    }


def validate_calibration(
    text: str,
    lmin: int = config.LMIN,
    lmax: int = config.LMAX,
    coherence_lambda: float = config.QUADRATIC_COHERENCE_LAMBDA,
    fixed_cost: float = config.QUADRATIC_FIXED_COST,
    model: str = config.TOKENIZER_MODEL,
    max_sentences: int | None = None,
) -> dict:
    """Valida la calibración comparando el k* del DP 2D vs el k* analítico.

    Corre segment_dp_2d y compara con estimate_optimal_k.
    Un k* analítico es válido si el costo en dp2d.cost_by_k[k*] está dentro
    del 5% del costo óptimo — evita la comparación tautológica de solo verificar
    si k_analytical ≈ k_dp en número de segmentos.

    Retorna:
        k_dp                  : k óptimo encontrado por DP 2D
        k_analytical          : k* analítico llevado al k factible más cercano
        k_analytical_raw      : k* de la fórmula, sin acotar
        deviation_pct         : |k_dp - k_analytical| / max(k_analytical, 1)
        relative_suboptimality: (cost[k*] - cost[k_dp]) / cost[k_dp]
        valid                 : relative_suboptimality <= 0.05
    """
    from src.segmentation.dp import segment_dp_2d

    prepared = prepare(text, model=model, max_sentences=max_sentences)
    dp2d_result = segment_dp_2d(
        text,
        lmin=lmin,
        lmax=lmax,
        model=model,
        coherence_lambda=coherence_lambda,
        fixed_cost=fixed_cost,
        prepared=prepared,
    )
    k_dp = dp2d_result.num_segments
    k_raw = estimate_optimal_k(text, model=model, fixed_cost=fixed_cost, coherence_lambda=coherence_lambda)
    feasible = sorted(dp2d_result.cost_by_k)
    k_analytical = nearest_feasible(k_raw, feasible)
    raw_is_feasible = k_raw in dp2d_result.cost_by_k
    cost_optimal = dp2d_result.cost_by_k[k_dp]
    relative_suboptimality = (dp2d_result.cost_by_k[k_analytical] - cost_optimal) / max(cost_optimal, 1e-9)

    return {
        "k_dp": k_dp,
        "k_analytical": k_analytical,
        "k_analytical_raw": k_raw,
        "k_analytical_feasible": raw_is_feasible,
        "infeasibility_cause": None if raw_is_feasible else (
            f"k*={k_raw} no es factible con lmin={lmin} y lmax={lmax} "
            f"(rango {feasible[0]}–{feasible[-1]}); se usa k={k_analytical}"
        ),
        "k_min_feasible": feasible[0],
        "k_max_feasible": feasible[-1],
        "lower_bound_k": minimum_segments_bound(prepared.total_tokens, lmax),
        "deviation_pct": round(abs(k_dp - k_analytical) / max(k_analytical, 1), 4),
        "relative_suboptimality": round(relative_suboptimality, 4),
        "valid": relative_suboptimality <= 0.05,
    }

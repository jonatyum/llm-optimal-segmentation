from dataclasses import dataclass
import numpy as np
from src.segmentation import config
from src.segmentation.llm_client import run_inference, run_segmented_inference, InferenceResult
from src.segmentation.embeddings import get_embeddings, cosine_similarity


@dataclass
class SegmentEvaluation:
    segment_index: int
    prompt_tokens: int
    response_tokens: int
    total_tokens: int
    latency_ms: float
    prompt_response_similarity: float


@dataclass
class EvaluationReport:
    method: str
    num_segments: int
    total_latency_ms: float
    avg_latency_ms: float
    total_prompt_tokens: int
    total_response_tokens: int
    avg_prompt_response_similarity: float
    segment_evaluations: list[SegmentEvaluation]


def _compute_prompt_response_similarity(
    prompt: str,
    response: str,
) -> float:
    embeddings = get_embeddings([prompt, response])
    return cosine_similarity(embeddings[0], embeddings[1])


def evaluate_segmentation(
    segments: list[str],
    method: str = "dp",
    model: str = config.LLM_MODEL,
    system_prompt: str = config.LLM_SYSTEM_PROMPT,
) -> EvaluationReport:
    results = run_segmented_inference(
        segments=segments,
        model=model,
        system_prompt=system_prompt,
    )

    evaluations = []
    for i, result in enumerate(results):
        similarity = _compute_prompt_response_similarity(
            prompt=result.prompt,
            response=result.response,
        )
        evaluations.append(SegmentEvaluation(
            segment_index=i,
            prompt_tokens=result.prompt_tokens,
            response_tokens=result.response_tokens,
            total_tokens=result.total_tokens,
            latency_ms=result.latency_ms,
            prompt_response_similarity=round(similarity, 4),
        ))

    total_latency = sum(e.latency_ms for e in evaluations)
    avg_latency = total_latency / len(evaluations)
    total_prompt_tokens = sum(e.prompt_tokens for e in evaluations)
    total_response_tokens = sum(e.response_tokens for e in evaluations)
    avg_similarity = float(np.mean([e.prompt_response_similarity for e in evaluations]))

    return EvaluationReport(
        method=method,
        num_segments=len(segments),
        total_latency_ms=round(total_latency, 2),
        avg_latency_ms=round(avg_latency, 2),
        total_prompt_tokens=total_prompt_tokens,
        total_response_tokens=total_response_tokens,
        avg_prompt_response_similarity=round(avg_similarity, 4),
        segment_evaluations=evaluations,
    )


def compare_evaluations(
    dp_report: EvaluationReport,
    baseline_report: EvaluationReport,
) -> dict:
    latency_reduction = (
        (baseline_report.total_latency_ms - dp_report.total_latency_ms)
        / baseline_report.total_latency_ms
        * 100
    )
    token_reduction = (
        (baseline_report.total_prompt_tokens - dp_report.total_prompt_tokens)
        / baseline_report.total_prompt_tokens
        * 100
    )
    similarity_difference = (
        dp_report.avg_prompt_response_similarity - baseline_report.avg_prompt_response_similarity
    )

    return {
        "latency_reduction_pct": round(latency_reduction, 2),
        "token_reduction_pct": round(token_reduction, 2),
        "prompt_response_similarity_difference": round(similarity_difference, 4),
        "dp_total_latency_ms": dp_report.total_latency_ms,
        "baseline_total_latency_ms": baseline_report.total_latency_ms,
        "dp_avg_prompt_response_similarity": dp_report.avg_prompt_response_similarity,
        "baseline_avg_prompt_response_similarity": baseline_report.avg_prompt_response_similarity,
    }
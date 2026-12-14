"""Tests para src/segmentation/calibration.py."""
import pytest
from src.segmentation.calibration import (
    suggest_lambda,
    estimate_optimal_k,
    validate_calibration,
    feasible_segment_counts,
    load_latency_calibration,
    minimum_segments_bound,
    nearest_feasible,
)
from src.segmentation.preprocess import prepare_from_arrays

# ── Fixtures ──────────────────────────────────────────────────────────────────

SHORT_TEXT = (
    "The cat sat on the mat. The dog ran fast. Birds fly high."
)

MEDIUM_TEXT = (
    "Large language models have billions of parameters and require significant "
    "computational resources for inference. Techniques like quantization and "
    "distillation help reduce inference costs substantially. Prompt engineering "
    "has emerged as a key skill for working with these models effectively. "
    "Retrieval-augmented generation combines LLMs with external knowledge sources "
    "to improve factual accuracy. Fine-tuning on domain-specific data can "
    "substantially improve performance on specialized tasks."
)

LONG_TEXT = (
    "The transformer architecture introduced self-attention mechanisms that allow "
    "models to weigh the importance of different tokens dynamically. "
    "Unlike recurrent networks, transformers process all tokens in parallel, which "
    "dramatically reduces training time on modern hardware accelerators. "
    "BERT leveraged bidirectional pre-training to achieve state-of-the-art results "
    "on a wide range of natural language understanding benchmarks. "
    "GPT models use a unidirectional autoregressive approach instead, making them "
    "particularly well-suited for open-ended text generation tasks. "
    "Scaling laws suggest that model performance improves predictably with more "
    "parameters, data, and compute, enabling researchers to forecast capabilities. "
    "Instruction tuning and reinforcement learning from human feedback have become "
    "essential techniques for aligning language models with user intent."
)


# ── suggest_lambda ────────────────────────────────────────────────────────────

class TestSuggestLambda:
    def test_returns_float(self):
        result = suggest_lambda(MEDIUM_TEXT)
        assert isinstance(result, float)

    def test_value_in_valid_range(self):
        result = suggest_lambda(MEDIUM_TEXT)
        assert 0.1 <= result <= 2.0

    def test_possible_values_only(self):
        """suggest_lambda solo debe retornar 0.3, 0.5 o 0.8."""
        result = suggest_lambda(MEDIUM_TEXT)
        assert result in {0.3, 0.5, 0.8}

    def test_short_text_returns_default(self):
        """Texto con menos de 2 oraciones retorna 0.5."""
        result = suggest_lambda("Only one sentence here.")
        assert result == 0.5

    def test_medium_text_typical_value(self):
        """Texto técnico moderadamente coherente → lambda razonable (0.3, 0.5 o 0.8)."""
        result = suggest_lambda(MEDIUM_TEXT)
        assert result in {0.3, 0.5, 0.8}

    def test_long_text_returns_valid(self):
        result = suggest_lambda(LONG_TEXT)
        assert result in {0.3, 0.5, 0.8}


# ── estimate_optimal_k ────────────────────────────────────────────────────────

class TestEstimateOptimalK:
    def test_returns_int(self):
        result = estimate_optimal_k(MEDIUM_TEXT, fixed_cost=100.0)
        assert isinstance(result, int)

    def test_returns_positive(self):
        result = estimate_optimal_k(MEDIUM_TEXT, fixed_cost=100.0)
        assert result >= 1

    def test_high_fixed_cost_gives_smaller_k(self):
        """fixed_cost alto → k* pequeño."""
        k_low = estimate_optimal_k(MEDIUM_TEXT, fixed_cost=10.0)
        k_high = estimate_optimal_k(MEDIUM_TEXT, fixed_cost=10000.0)
        assert k_high <= k_low

    def test_zero_fixed_cost_returns_one(self):
        """fixed_cost <= 0 retorna 1 (evita división por cero)."""
        result = estimate_optimal_k(MEDIUM_TEXT, fixed_cost=0.0)
        assert result == 1

    def test_longer_text_gives_larger_k(self):
        """Texto más largo → más tokens → k* más grande con mismo fixed_cost."""
        k_short = estimate_optimal_k(SHORT_TEXT, fixed_cost=100.0)
        k_long = estimate_optimal_k(LONG_TEXT, fixed_cost=100.0)
        assert k_long >= k_short

    def test_model_parameter_accepted(self):
        result = estimate_optimal_k(MEDIUM_TEXT, model="gpt-4o", fixed_cost=100.0)
        assert result >= 1

    def test_coherence_lambda_zero_matches_simple_formula(self):
        """Con coherence_lambda=0 debe coincidir con la fórmula simple N/sqrt(Cf)."""
        import numpy as np
        from src.segmentation.tokenizer import count_tokens
        n_tokens = count_tokens(MEDIUM_TEXT, model="gpt-4o")
        expected = max(1, round(n_tokens / np.sqrt(100.0)))
        result = estimate_optimal_k(MEDIUM_TEXT, fixed_cost=100.0, coherence_lambda=0.0)
        assert result == expected

    def test_coherence_lambda_positive_accepted(self):
        """coherence_lambda > 0 debe funcionar sin errores y retornar int positivo."""
        result = estimate_optimal_k(MEDIUM_TEXT, fixed_cost=100.0, coherence_lambda=0.5)
        assert isinstance(result, int)
        assert result >= 1


# ── validate_calibration ─────────────────────────────────────────────────────

class TestValidateCalibration:
    def test_returns_dict(self):
        result = validate_calibration(
            MEDIUM_TEXT, lmin=10, lmax=200, coherence_lambda=0.5, fixed_cost=100.0
        )
        assert isinstance(result, dict)

    def test_required_keys_present(self):
        result = validate_calibration(
            MEDIUM_TEXT, lmin=10, lmax=200, coherence_lambda=0.5, fixed_cost=100.0
        )
        assert "k_dp" in result
        assert "k_analytical" in result
        assert "deviation_pct" in result
        assert "valid" in result
        assert "relative_suboptimality" in result

    def test_k_dp_is_positive_int(self):
        result = validate_calibration(
            MEDIUM_TEXT, lmin=10, lmax=200, coherence_lambda=0.5, fixed_cost=100.0
        )
        assert isinstance(result["k_dp"], int)
        assert result["k_dp"] >= 1

    def test_k_analytical_is_positive_int(self):
        result = validate_calibration(
            MEDIUM_TEXT, lmin=10, lmax=200, coherence_lambda=0.5, fixed_cost=100.0
        )
        assert isinstance(result["k_analytical"], int)
        assert result["k_analytical"] >= 1

    def test_deviation_pct_is_non_negative_float(self):
        result = validate_calibration(
            MEDIUM_TEXT, lmin=10, lmax=200, coherence_lambda=0.5, fixed_cost=100.0
        )
        assert isinstance(result["deviation_pct"], float)
        assert result["deviation_pct"] >= 0.0

    def test_valid_is_bool(self):
        result = validate_calibration(
            MEDIUM_TEXT, lmin=10, lmax=200, coherence_lambda=0.5, fixed_cost=100.0
        )
        assert isinstance(result["valid"], bool)

    def test_relative_suboptimality_is_float_or_none(self):
        """relative_suboptimality es float (si k* ∈ cost_by_k) o None."""
        result = validate_calibration(
            MEDIUM_TEXT, lmin=10, lmax=200, coherence_lambda=0.5, fixed_cost=100.0
        )
        sub = result["relative_suboptimality"]
        assert sub is None or isinstance(sub, float)

    def test_valid_consistent_with_suboptimality(self):
        """valid debe ser True iff relative_suboptimality <= 0.05."""
        result = validate_calibration(
            MEDIUM_TEXT, lmin=10, lmax=200, coherence_lambda=0.5, fixed_cost=100.0
        )
        sub = result["relative_suboptimality"]
        if sub is None:
            assert result["valid"] is False
        else:
            assert result["valid"] == (sub <= 0.05)


# ── cotas de k y calibración de latencia ──────────────────────────────────────

class TestFeasibleSegmentCounts:
    def test_counts_respect_lmin_and_lmax(self):
        prepared = prepare_from_arrays([10] * 10)
        assert feasible_segment_counts(prepared, lmin=20, lmax=40) == [3, 4, 5]

    def test_lower_bound_never_exceeds_the_minimum_feasible_count(self):
        prepared = prepare_from_arrays([30, 5, 30, 5, 30, 5])
        feasible = feasible_segment_counts(prepared, lmin=0, lmax=40)
        assert minimum_segments_bound(prepared.total_tokens, 40) <= feasible[0]

    def test_nearest_feasible_prefers_the_smaller_on_ties(self):
        assert nearest_feasible(10, [3, 4, 5]) == 5
        assert nearest_feasible(1, [3, 4, 5]) == 3
        assert nearest_feasible(4, [3, 5]) == 3


class TestValidateCalibrationFeasibility:
    def test_infeasible_formula_is_reported_and_clamped(self):
        result = validate_calibration(MEDIUM_TEXT, lmin=10, lmax=200, coherence_lambda=0.5, fixed_cost=1.0)
        assert result["k_min_feasible"] <= result["k_analytical"] <= result["k_max_feasible"]
        assert result["k_analytical_feasible"] is False
        assert "no es factible" in result["infeasibility_cause"]
        assert isinstance(result["relative_suboptimality"], float)

    def test_feasible_formula_has_no_cause(self):
        result = validate_calibration(MEDIUM_TEXT, lmin=0, lmax=400, coherence_lambda=0.0, fixed_cost=1e6)
        assert result["k_analytical_raw"] == 1
        assert result["infeasibility_cause"] is None


class TestLoadLatencyCalibration:
    def test_reads_cost_model_and_environment(self, tmp_path):
        import json
        path = tmp_path / "latency.json"
        fits = {name: {"r2": value} for name, value in (("linear", 0.98), ("quadratic", 0.99), ("pure_quadratic", 0.9))}
        path.write_text(json.dumps({
            "cost_model": {"fixed_ms": 700.0, "per_token_ms": 0.9, "per_token_squared_ms": 0.0},
            "task": {"environment": {"measured_at": "hoy", "model": "gemma2:2b", "model_digest": "abc",
                                     "processor": "M3"}, "fits": fits},
        }), encoding="utf-8")
        calibration = load_latency_calibration(str(path))
        assert calibration["cost_model"]["fixed_ms"] == 700.0
        assert calibration["r2_pure_quadratic"] == 0.9
        assert calibration["model_digest"] == "abc"

    def test_missing_file_explains_how_to_measure(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="latency_calibration.py"):
            load_latency_calibration(str(tmp_path / "no_existe.json"))


# ── Pipeline end-to-end ───────────────────────────────────────────────────────

class TestCalibrationEndToEnd:
    """Valida el flujo completo: suggest_lambda → estimate_k → validate."""

    def test_pipeline_suggest_then_estimate(self):
        lam = suggest_lambda(MEDIUM_TEXT)
        k = estimate_optimal_k(MEDIUM_TEXT, fixed_cost=1000.0)
        assert lam in {0.3, 0.5, 0.8}
        assert k >= 1

    def test_pipeline_estimate_then_validate_consistent(self):
        """k_analytical de validate_calibration debe coincidir con estimate_optimal_k."""
        k_direct = estimate_optimal_k(
            MEDIUM_TEXT, fixed_cost=1000.0, coherence_lambda=0.5
        )
        cal = validate_calibration(
            MEDIUM_TEXT, lmin=10, lmax=200,
            coherence_lambda=0.5, fixed_cost=1000.0,
        )
        assert cal["k_analytical_raw"] == k_direct

    def test_full_pipeline_on_corpus_texts(self):
        """Corre el pipeline completo sobre los 3 textos de prueba."""
        import json, os
        corpus_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "corpus.json",
        )
        with open(corpus_path, encoding="utf-8") as f:
            corpus = json.load(f)

        for doc in corpus[:3]:
            lam = suggest_lambda(doc["text"])
            k = estimate_optimal_k(doc["text"], fixed_cost=1000.0)
            cal = validate_calibration(
                doc["text"], lmin=10, lmax=200,
                coherence_lambda=lam, fixed_cost=1000.0,
            )
            assert k >= 1
            assert cal["k_dp"] >= 1
            assert 0.0 <= cal["deviation_pct"]

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))

import latency_calibration as calibration
from src.segmentation.llm_client import InferenceResult


def _measurements(per_token, per_token_squared, fixed=50.0, per_generated=10.0, noise=1.0):
    rng = np.random.default_rng(7)
    rows = []
    for tokens in (20, 100, 300, 600, 1000, 1500, 2000, 2500, 3000, 3500):
        for generated in (20, 30, 40, 50):
            latency = (fixed + per_token * tokens + per_token_squared * tokens ** 2
                       + per_generated * generated + rng.normal(0.0, noise))
            rows.append({"text_tokens": tokens, "response_tokens": generated,
                         "latency_ms": latency, "excluded": False})
    return rows


def test_build_sample_stops_close_to_the_target():
    sentences = [f"oración {i}" for i in range(10)]
    tokens = [10] * 10
    text, total = calibration.build_sample(sentences, tokens, 8, 35)
    assert total in (30, 40)
    assert text.startswith("oración 8 oración 9 oración 0")


def test_build_samples_use_distinct_starting_sentences():
    sentences = [f"oración {i}" for i in range(500)]
    tokens = [20] * 500
    samples = calibration.build_samples(sentences, tokens)
    starts = [sample["start_sentence"] for sample in samples]
    assert len(samples) == len(calibration.TARGET_TOKENS) * calibration.VARIANTS_PER_TARGET
    assert len(set(starts)) == len(starts)


def test_linear_data_selects_linear_cost_model():
    fits = calibration.fit_models(_measurements(per_token=1.0, per_token_squared=0.0), True)
    model = calibration.select_cost_model(fits)
    assert model["form"] == "linear"
    assert model["per_token_squared_ms"] == 0.0
    assert model["per_token_ms"] == pytest.approx(1.0, abs=0.01)
    assert model["per_generated_token_ms"] == pytest.approx(10.0, abs=0.1)
    assert model["fixed_ms"] == pytest.approx(50.0 + 10.0 * 35.0, abs=5.0)


def test_strong_quadratic_data_selects_quadratic_cost_model():
    fits = calibration.fit_models(_measurements(per_token=1.0, per_token_squared=0.001), True)
    model = calibration.select_cost_model(fits)
    assert model["form"] == "quadratic"
    assert model["per_token_squared_ms"] == pytest.approx(0.001, rel=0.01)
    assert model["quadratic_term_checks"]["share_at_reference"] > 0.5


def test_negligible_quadratic_term_is_not_selected():
    fits = calibration.fit_models(
        _measurements(per_token=1.0, per_token_squared=0.000005, noise=0.01), True)
    model = calibration.select_cost_model(fits)
    assert model["quadratic_term_checks"]["significant"]
    assert not model["quadratic_term_checks"]["relevant"]
    assert model["form"] == "linear"


def test_excluded_measurements_do_not_enter_the_fit():
    rows = _measurements(per_token=1.0, per_token_squared=0.0)
    rows.append({"text_tokens": 100, "response_tokens": 30, "latency_ms": 90000.0, "excluded": True})
    fits = calibration.fit_models(rows, True)
    assert fits["excluded_measurements"] == 1
    assert fits["linear"]["n"] == len(rows) - 1
    assert fits["linear"]["r2"] > 0.999


def test_measure_records_every_call_and_flags_reloads(monkeypatch):
    calls = []
    prompts = []

    def fake_inference(prompt, model, options):
        calls.append(options["num_predict"])
        prompts.append(prompt)
        load_ms = 500.0 if len(calls) == 4 else 0.0
        return InferenceResult(prompt=prompt, response="r", model=model, latency_ms=10.0,
                               prompt_tokens=5, response_tokens=1, total_tokens=6, load_ms=load_ms)

    monkeypatch.setattr(calibration, "run_inference", fake_inference)
    samples = [{"target_tokens": 20, "variant": v, "start_sentence": v, "text_tokens": 20, "text": f"t{v}"}
               for v in range(3)]
    measurements = calibration.measure(samples, "modelo", 1, repetitions=2)
    assert len(measurements) == 6
    assert len(calls) == 6 + calibration.WARMUP_CALLS
    assert set(calls) == {1}
    assert [m["excluded"] for m in measurements].count(True) == 1
    assert len(set(prompts)) == len(prompts)
    assert all(prompt.startswith("Muestra ") for prompt in prompts)

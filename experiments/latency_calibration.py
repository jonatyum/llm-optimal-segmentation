import argparse
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import ollama
import scipy.stats

from src.segmentation import config
from src.segmentation.llm_client import default_options, require_local_server, run_inference
from src.segmentation.preprocess import prepare

TARGET_TOKENS = (20, 40, 60, 80, 100, 150, 200, 250, 300, 400, 600, 800,
                 1000, 1500, 2000, 2500, 3000, 3500)
VARIANTS_PER_TARGET = 3
REPETITIONS = 5
WARMUP_CALLS = 2
ORDER_SEED = 20261114
BOOTSTRAP_SEED = 20261115
BOOTSTRAP_RESAMPLES = 2000
START_STRIDE = 37
READING_NUM_PREDICT = 1
MAX_LOAD_MS = 100.0
ALPHA = 0.05
MIN_QUADRATIC_SHARE = 0.05
CACHE_BUSTER_TEMPLATE = "Muestra {:06d}.\n"
SHARE_LENGTHS = (150, 500, 1000, 2000, 3000)


def load_sentence_pool(corpus_path):
    with open(corpus_path, encoding="utf-8") as handle:
        corpus = json.load(handle)
    sentences, tokens = [], []
    for document in corpus:
        prepared = prepare(document["text"], with_similarities=False)
        sentences.extend(prepared.sentences)
        tokens.extend(prepared.token_lens)
    return sentences, tokens


def build_sample(sentences, tokens, start, target):
    chosen, total, index = [], 0, start
    while total < target:
        position = index % len(sentences)
        if chosen and abs(total + tokens[position] - target) > abs(total - target):
            break
        chosen.append(sentences[position])
        total += tokens[position]
        index += 1
    return " ".join(chosen), total


def build_samples(sentences, tokens, targets=TARGET_TOKENS, variants=VARIANTS_PER_TARGET):
    samples = []
    for target_index, target in enumerate(targets):
        for variant in range(variants):
            start = ((target_index * variants + variant) * START_STRIDE) % len(sentences)
            text, text_tokens = build_sample(sentences, tokens, start, target)
            samples.append({"target_tokens": target, "variant": variant,
                            "start_sentence": start, "text_tokens": text_tokens, "text": text})
    return samples


def shuffled_order(rng, size, previous_last):
    order = list(range(size))
    rng.shuffle(order)
    if size > 1 and order[0] == previous_last:
        order[0], order[-1] = order[-1], order[0]
    return order


def unique_prompts(rng):
    used = set()
    while True:
        number = rng.randrange(10 ** 6)
        if number not in used:
            used.add(number)
            yield CACHE_BUSTER_TEMPLATE.format(number)


def measure(samples, model, num_predict, repetitions=REPETITIONS, label=""):
    rng = random.Random(ORDER_SEED)
    prefixes = unique_prompts(random.Random(ORDER_SEED + num_predict))
    options = default_options(num_predict)
    for sample in samples[:WARMUP_CALLS]:
        run_inference(next(prefixes) + sample["text"], model=model, options=options)
    measurements = []
    previous_last = None
    for repetition in range(repetitions):
        order = shuffled_order(rng, len(samples), previous_last)
        previous_last = order[-1]
        for position, sample_index in enumerate(order):
            sample = samples[sample_index]
            prefix = next(prefixes)
            result = run_inference(prefix + sample["text"], model=model, options=options)
            measurements.append({
                "prefix": prefix.strip(),
                "repetition": repetition,
                "position": position,
                "target_tokens": sample["target_tokens"],
                "variant": sample["variant"],
                "text_tokens": sample["text_tokens"],
                "prompt_tokens": result.prompt_tokens,
                "response_tokens": result.response_tokens,
                "latency_ms": result.latency_ms,
                "prompt_eval_ms": result.prompt_eval_ms,
                "response_eval_ms": result.response_eval_ms,
                "load_ms": result.load_ms,
                "total_ms": result.total_ms,
                "excluded": result.load_ms > MAX_LOAD_MS,
            })
            print(f"{label} rep={repetition} {position + 1:>3}/{len(order)} "
                  f"tokens={sample['text_tokens']:>5} generados={result.response_tokens:>3} "
                  f"latencia={result.latency_ms:>9.1f} ms", flush=True)
    return measurements


def design_matrix(tokens, generated, form, with_generated):
    columns = [np.ones_like(tokens)]
    names = ["intercept_ms"]
    if form in ("linear", "quadratic"):
        columns.append(tokens)
        names.append("per_token_ms")
    if form in ("quadratic", "pure_quadratic"):
        columns.append(tokens ** 2)
        names.append("per_token_squared_ms")
    if with_generated:
        columns.append(generated)
        names.append("per_generated_token_ms")
    return np.column_stack(columns), names


def least_squares(design, latency):
    coefficients, _, _, _ = np.linalg.lstsq(design, latency, rcond=None)
    return coefficients


def bootstrap_intervals(design, latency, names):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(latency)
    draws = np.empty((BOOTSTRAP_RESAMPLES, design.shape[1]))
    for index in range(BOOTSTRAP_RESAMPLES):
        rows = rng.integers(0, n, n)
        draws[index] = least_squares(design[rows], latency[rows])
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return {name: [float(low[i]), float(high[i])] for i, name in enumerate(names)}


def fit(tokens, generated, latency, form, with_generated):
    design, names = design_matrix(tokens, generated, form, with_generated)
    coefficients = least_squares(design, latency)
    predicted = design @ coefficients
    rss = float(np.sum((latency - predicted) ** 2))
    tss = float(np.sum((latency - latency.mean()) ** 2))
    n, p = design.shape
    return {
        "coefficients": dict(zip(names, (float(value) for value in coefficients))),
        "confidence_intervals_95": bootstrap_intervals(design, latency, names),
        "r2": 1.0 - rss / tss,
        "adjusted_r2": 1.0 - (rss / (n - p)) / (tss / (n - 1)),
        "rmse_ms": float(np.sqrt(rss / n)),
        "mean_absolute_percentage_error": float(np.mean(np.abs(latency - predicted) / latency)),
        "aic": float(n * np.log(rss / n) + 2 * p),
        "rss": rss,
        "n": n,
        "parameters": p,
    }


def nested_f_test(linear, quadratic):
    degrees = quadratic["n"] - quadratic["parameters"]
    f_statistic = (linear["rss"] - quadratic["rss"]) / (quadratic["rss"] / degrees)
    return {"f": float(f_statistic), "df": [1, degrees],
            "p_value": float(scipy.stats.f.sf(f_statistic, 1, degrees))}


def quadratic_shares(coefficients, mean_generated):
    shares = {}
    for length in SHARE_LENGTHS:
        quadratic_part = coefficients["per_token_squared_ms"] * length ** 2
        total = (coefficients["intercept_ms"] + coefficients["per_token_ms"] * length + quadratic_part
                 + coefficients.get("per_generated_token_ms", 0.0) * mean_generated)
        shares[str(length)] = float(quadratic_part / total)
    return shares


def fit_models(measurements, with_generated, max_tokens=None):
    kept = [m for m in measurements if not m["excluded"]
            and (max_tokens is None or m["text_tokens"] <= max_tokens)]
    tokens = np.array([m["text_tokens"] for m in kept], dtype=float)
    generated = np.array([m["response_tokens"] for m in kept], dtype=float)
    latency = np.array([m["latency_ms"] for m in kept], dtype=float)
    linear = fit(tokens, generated, latency, "linear", with_generated)
    quadratic = fit(tokens, generated, latency, "quadratic", with_generated)
    pure_quadratic = fit(tokens, generated, latency, "pure_quadratic", False)
    mean_generated = float(generated.mean())
    correlation = scipy.stats.pearsonr(tokens, generated) if generated.std() > 0 else None
    return {
        "token_range": [float(tokens.min()), float(tokens.max())],
        "linear": linear,
        "quadratic": quadratic,
        "pure_quadratic": pure_quadratic,
        "quadratic_term_f_test": nested_f_test(linear, quadratic),
        "quadratic_share_by_length": quadratic_shares(quadratic["coefficients"], mean_generated),
        "generated_tokens": {
            "mean": mean_generated,
            "std": float(generated.std()),
            "min": float(generated.min()),
            "max": float(generated.max()),
            "correlation_with_text_tokens": None if correlation is None else float(correlation.statistic),
            "correlation_p_value": None if correlation is None else float(correlation.pvalue),
        },
        "excluded_measurements": len([m for m in measurements if m["excluded"]]),
    }


def select_cost_model(fits):
    mean_generated = fits["generated_tokens"]["mean"]
    quadratic = fits["quadratic"]["coefficients"]
    reference = max(config.LMAX_LONG)
    share = fits["quadratic_share_by_length"][str(reference)]
    checks = {
        "coefficient_positive": quadratic["per_token_squared_ms"] > 0,
        "significant": fits["quadratic_term_f_test"]["p_value"] < ALPHA,
        "share_at_reference": share,
        "reference_tokens": reference,
        "relevant": share >= MIN_QUADRATIC_SHARE,
        "other_coefficients_non_negative": min(quadratic["intercept_ms"], quadratic["per_token_ms"],
                                               quadratic["per_generated_token_ms"]) >= 0,
    }
    use_quadratic = (checks["coefficient_positive"] and checks["significant"]
                     and checks["relevant"] and checks["other_coefficients_non_negative"])
    chosen = quadratic if use_quadratic else fits["linear"]["coefficients"]
    overhead = chosen["intercept_ms"]
    generation = chosen["per_generated_token_ms"] * mean_generated
    return {
        "form": "quadratic" if use_quadratic else "linear",
        "fixed_overhead_ms": overhead,
        "generation_ms": generation,
        "fixed_ms": overhead + generation,
        "per_token_ms": chosen["per_token_ms"],
        "per_token_squared_ms": chosen.get("per_token_squared_ms", 0.0),
        "per_generated_token_ms": chosen["per_generated_token_ms"],
        "mean_generated_tokens": mean_generated,
        "quadratic_term_checks": checks,
    }


def command_output(arguments):
    try:
        return subprocess.run(arguments, capture_output=True, text=True, timeout=10,
                              cwd=config.ROOT_DIR).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def describe_environment(model):
    running = [entry for entry in ollama.ps().models if entry.model == model]
    installed = [entry for entry in ollama.list().models if entry.model == model]
    details = ollama.show(model).details
    return {
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": command_output(["git", "rev-parse", "HEAD"]),
        "git_uncommitted_changes": bool(command_output(["git", "status", "--porcelain"])),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": command_output(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "memory_bytes": command_output(["sysctl", "-n", "hw.memsize"]),
        "swap_usage": command_output(["sysctl", "-n", "vm.swapusage"]),
        "power_source": command_output(["pmset", "-g", "batt"]).splitlines()[:1],
        "load_average": list(os.getloadavg()),
        "ollama_version": command_output(["ollama", "--version"]),
        "model": model,
        "model_digest": installed[0].digest if installed else "",
        "model_size_bytes": installed[0].size if installed else None,
        "model_size_vram_bytes": running[0].size_vram if running else None,
        "parameter_size": details.parameter_size,
        "quantization_level": details.quantization_level,
        "system_prompt": config.LLM_SYSTEM_PROMPT,
        "tokenizer": config.TOKENIZER_MODEL,
        "spacy_model": config.SPACY_MODEL,
    }


def run_part(samples, model, num_predict, repetitions, with_generated, label):
    before = describe_environment(model)
    measurements = measure(samples, model, num_predict, repetitions, label)
    after = describe_environment(model)
    return {
        "options": default_options(num_predict),
        "environment": before,
        "environment_after": {key: after[key] for key in ("measured_at", "swap_usage", "load_average")},
        "fits": fit_models(measurements, with_generated),
        "fits_up_to_reference": fit_models(measurements, with_generated, max(config.LMAX_LONG)),
        "measurements": measurements,
    }


def summary(result):
    lines = {}
    for part in ("reading", "task"):
        fits = result[part]["fits"]
        lines[part] = {
            "r2_linear": fits["linear"]["r2"],
            "r2_quadratic": fits["quadratic"]["r2"],
            "r2_pure_quadratic": fits["pure_quadratic"]["r2"],
            "linear": fits["linear"]["coefficients"],
            "quadratic": fits["quadratic"]["coefficients"],
            "quadratic_term_f_test": fits["quadratic_term_f_test"],
            "quadratic_share_by_length": fits["quadratic_share_by_length"],
            "excluded_measurements": fits["excluded_measurements"],
        }
    lines["cost_model"] = result["cost_model"]
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=config.CORPUS_CONTROL_PATH)
    parser.add_argument("--model", default=config.LLM_MODEL)
    parser.add_argument("--output", default=config.LATENCY_CALIBRATION_PATH)
    parser.add_argument("--repetitions", type=int, default=REPETITIONS)
    arguments = parser.parse_args()

    require_local_server()
    sentences, tokens = load_sentence_pool(arguments.corpus)
    samples = build_samples(sentences, tokens)
    reading = run_part(samples, arguments.model, READING_NUM_PREDICT, arguments.repetitions,
                       False, "lectura")
    task = run_part(samples, arguments.model, config.LLM_NUM_PREDICT, arguments.repetitions,
                    True, "tarea")

    result = {
        "design": {
            "target_tokens": list(TARGET_TOKENS),
            "variants_per_target": VARIANTS_PER_TARGET,
            "repetitions": arguments.repetitions,
            "warmup_calls": WARMUP_CALLS,
            "order_seed": ORDER_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "corpus": os.path.relpath(arguments.corpus, config.ROOT_DIR),
            "alpha": ALPHA,
            "min_quadratic_share": MIN_QUADRATIC_SHARE,
            "max_load_ms": MAX_LOAD_MS,
            "cache_buster_template": CACHE_BUSTER_TEMPLATE,
            "dependent_variable": "latency_ms",
            "cost_model_source": "task",
        },
        "cost_model": select_cost_model(task["fits"]),
        "reading": reading,
        "task": task,
        "samples": [{key: value for key, value in sample.items() if key != "text"} for sample in samples],
    }
    os.makedirs(os.path.dirname(arguments.output), exist_ok=True)
    with open(arguments.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)

    print(json.dumps(summary(result), indent=2))
    print(f"Guardado en {arguments.output}")


if __name__ == "__main__":
    main()

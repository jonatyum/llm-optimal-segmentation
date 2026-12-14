import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats

from src.segmentation import config

from latency_calibration import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, SHARE_LENGTHS, design_matrix, least_squares

FORMS = (("linear", "Fijo + lineal", "#378ADD"),
         ("quadratic", "Fijo + lineal + cuadrático", "#D85A30"),
         ("pure_quadratic", "Solo t² (formulación original)", "#7F7F7F"))
PROFILE_LENGTHS = (150, 500, 1000, 2000, 3000)


def arrays(measurements):
    kept = [m for m in measurements if not m["excluded"]]
    tokens = np.array([m["text_tokens"] for m in kept], dtype=float)
    generated = np.array([m["response_tokens"] for m in kept], dtype=float)
    latency = np.array([m["latency_ms"] for m in kept], dtype=float)
    return tokens, generated, latency


def component_profile(cost_model):
    rows = []
    for length in PROFILE_LENGTHS:
        fixed = cost_model["fixed_ms"]
        linear = cost_model["per_token_ms"] * length
        quadratic = cost_model["per_token_squared_ms"] * length ** 2
        total = fixed + linear + quadratic
        rows.append({"tokens": length, "fixed_ms": fixed, "linear_ms": linear, "quadratic_ms": quadratic,
                     "total_ms": total, "fixed_share": fixed / total, "linear_share": linear / total,
                     "quadratic_share": quadratic / total})
    return rows


def bootstrap_quadratic_share(tokens, generated, latency):
    design, _ = design_matrix(tokens, generated, "quadratic", True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    mean_generated = generated.mean()
    shares = {length: [] for length in SHARE_LENGTHS}
    for _ in range(BOOTSTRAP_RESAMPLES):
        rows = rng.integers(0, len(latency), len(latency))
        intercept, per_token, per_token_squared, per_generated = least_squares(design[rows], latency[rows])
        for length in SHARE_LENGTHS:
            quadratic = per_token_squared * length ** 2
            total = intercept + per_generated * mean_generated + per_token * length + quadratic
            shares[length].append(quadratic / total)
    return {str(length): [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
            for length, values in shares.items()}


def residual_diagnostics(tokens, generated, latency, form):
    design, _ = design_matrix(tokens, generated, form, form != "pure_quadratic")
    residuals = latency - design @ least_squares(design, latency)
    breusch_pagan = scipy.stats.spearmanr(tokens, np.abs(residuals))
    terciles = np.quantile(tokens, [1 / 3, 2 / 3])
    groups = [residuals[tokens <= terciles[0]], residuals[(tokens > terciles[0]) & (tokens <= terciles[1])],
              residuals[tokens > terciles[1]]]
    return {
        "residual_sd_by_tercile_ms": [float(group.std()) for group in groups],
        "residual_mean_by_tercile_ms": [float(group.mean()) for group in groups],
        "abs_residual_vs_tokens_spearman": float(breusch_pagan.statistic),
        "abs_residual_vs_tokens_p_value": float(breusch_pagan.pvalue),
    }, residuals


def plot(tokens, generated, latency, fits, output_path):
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8), sharex=True,
                                         gridspec_kw={"height_ratios": [3, 2]})
    top.scatter(tokens, latency, s=8, alpha=0.35, color="#444444", label="Llamadas medidas")
    grid = np.linspace(tokens.min(), tokens.max(), 200)
    mean_generated = np.full_like(grid, generated.mean())
    for form, label, color in FORMS:
        design, _ = design_matrix(grid, mean_generated, form, form != "pure_quadratic")
        coefficients = np.array(list(fits[form]["coefficients"].values()))
        top.plot(grid, design @ coefficients, color=color, linewidth=2,
                 label=f"{label} (R² = {fits[form]['r2']:.3f})")
        _, residuals = residual_diagnostics(tokens, generated, latency, form)
        bottom.scatter(tokens, residuals, s=6, alpha=0.35, color=color, label=label)
    top.set_ylabel("Latencia por llamada (ms)")
    top.legend(frameon=False, fontsize=9)
    top.grid(alpha=0.2)
    bottom.axhline(0, color="#000000", linewidth=0.8)
    bottom.set_xlabel("Tokens leídos del segmento")
    bottom.set_ylabel("Residuo (ms)")
    bottom.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", default=config.LATENCY_CALIBRATION_PATH)
    parser.add_argument("--figure", default=os.path.join(config.OUTPUTS_DIR, "figures", "latency_calibration.png"))
    parser.add_argument("--output", default=os.path.join(config.OUTPUTS_DIR, "latency_calibration_report.json"))
    args = parser.parse_args()

    with open(args.calibration, encoding="utf-8") as handle:
        calibration = json.load(handle)
    task = calibration["task"]
    tokens, generated, latency = arrays(task["measurements"])
    fits = task["fits"]
    report = {
        "calibration_path": os.path.relpath(os.path.abspath(args.calibration), config.ROOT_DIR),
        "models": {form: {"r2": fits[form]["r2"], "adjusted_r2": fits[form]["adjusted_r2"],
                          "rmse_ms": fits[form]["rmse_ms"], "aic": fits[form]["aic"],
                          "mape": fits[form]["mean_absolute_percentage_error"]} for form, _, _ in FORMS},
        "delta_aic_quadratic_vs_linear": fits["quadratic"]["aic"] - fits["linear"]["aic"],
        "quadratic_term_f_test": fits["quadratic_term_f_test"],
        "quadratic_share_interval_95": bootstrap_quadratic_share(tokens, generated, latency),
        "component_profile": component_profile(calibration["cost_model"]),
        "residuals": {form: residual_diagnostics(tokens, generated, latency, form)[0] for form, _, _ in FORMS},
    }
    os.makedirs(os.path.dirname(args.figure), exist_ok=True)
    plot(tokens, generated, latency, fits, args.figure)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Figura: {args.figure}\nGuardado en {args.output}")


if __name__ == "__main__":
    main()

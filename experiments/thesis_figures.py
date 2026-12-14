import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.segmentation import config
from src.segmentation.corpus import load_corpus, prepare_document
from src.segmentation.cost import CalibratedCost
from src.segmentation.dp import segment_dp_2d
from src.segmentation.methods import METHOD_LABELS

OUTPUT_DIR = os.path.join(config.OUTPUTS_DIR, "figures", "tesis")
COLORS = {"dp_calibrated": "#0072B2", "dp_no_coherence": "#56B4E9", "dp_quadratic": "#D55E00",
          "baseline": "#E69F00", "sliding_window": "#009E73", "texttiling": "#CC79A7",
          "uniform_same_k": "#999999", "one_sentence": "#000000"}
LMAX_COLORS = {"1000": "#0072B2", "2000": "#E69F00", "3000": "#009E73"}
BAR_METHODS = ("dp_calibrated", "dp_no_coherence", "baseline", "uniform_same_k", "texttiling", "dp_quadratic")
COST_CURVE_DOCUMENT = "faros_maritimos"
COST_CURVE_MAX_K = 30


def load_json(name):
    path = os.path.join(config.OUTPUTS_DIR, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def save(fig, name, saved):
    path = os.path.join(OUTPUT_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(os.path.relpath(path, config.ROOT_DIR))
    print(f"  {saved[-1]}")


def cost_by_k(saved):
    document = next(d for d in load_corpus(config.CORPUS_LONG_PATH, "eval") if d["id"] == COST_CURVE_DOCUMENT)
    prepared = prepare_document(document).prepared
    result = segment_dp_2d("", lmin=config.LMIN, lmax=2000, prepared=prepared,
                           cost_model=CalibratedCost.from_calibration(config.LATENCY_CALIBRATION_PATH))
    ks = [k for k in sorted(result.breakdown_by_k) if k <= COST_CURVE_MAX_K]
    fig, ax = plt.subplots(figsize=(8, 5))
    bottom = np.zeros(len(ks))
    for component, label in (("fixed", "Fijo por llamada"), ("linear", "Lineal en tokens"),
                             ("quadratic", "Cuadrático en tokens"), ("coherence", "Coherencia en los cortes")):
        values = np.array([result.breakdown_by_k[k][component] / 1000 for k in ks])
        ax.bar(ks, values, bottom=bottom, label=label)
        bottom += values
    ax.axvline(result.num_segments, color="black", linestyle="--", linewidth=1,
               label=f"Óptimo: k = {result.num_segments}")
    ax.set_xlabel("Número de segmentos k")
    ax.set_ylabel("Costo calibrado (s)")
    ax.set_title(f"Costo calibrado por número de segmentos ({COST_CURVE_DOCUMENT}, lmax = 2000, k ≤ {COST_CURVE_MAX_K})")
    ax.set_ylim(bottom=0)
    ax.legend()
    save(fig, "costo_por_k.png", saved)


def latency_versus_length(calibration, saved):
    task = calibration["task"]
    kept = [m for m in task["measurements"] if not m["excluded"]]
    tokens = np.array([m["text_tokens"] for m in kept])
    latency = np.array([m["latency_ms"] for m in kept])
    model = calibration["cost_model"]
    fits = task["fits"]
    generated = model["mean_generated_tokens"]
    grid = np.linspace(0, tokens.max(), 200)
    linear = fits["linear"]["coefficients"]
    pure = fits["pure_quadratic"]["coefficients"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(tokens, latency / 1000, s=10, alpha=0.4, color="#7A7A9A", label="Llamadas medidas")
    ax.plot(grid, (model["fixed_ms"] + model["per_token_ms"] * grid + model["per_token_squared_ms"] * grid ** 2) / 1000,
            color="#0072B2", label=f"Cuadrático calibrado (R² = {fits['quadratic']['r2']:.3f})")
    ax.plot(grid, (linear["intercept_ms"] + linear["per_token_ms"] * grid
                   + linear["per_generated_token_ms"] * generated) / 1000,
            color="#009E73", linestyle="--", label=f"Lineal (R² = {fits['linear']['r2']:.3f})")
    ax.plot(grid, (pure["intercept_ms"] + pure["per_token_squared_ms"] * grid ** 2) / 1000,
            color="#D55E00", linestyle=":", label=f"Solo t² (R² = {fits['pure_quadratic']['r2']:.3f})")
    ax.set_xlabel("Tokens del texto enviado")
    ax.set_ylabel("Latencia por llamada (s)")
    ax.set_title(f"Latencia de {config.LLM_MODEL} frente a la longitud del segmento")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend()
    save(fig, "latencia_vs_longitud.png", saved)


def grouped_bars(benchmark, field, ylabel, title, name, scale, saved):
    lmax_values = list(benchmark["summary"])
    methods = [m for m in BAR_METHODS if m in benchmark["summary"][lmax_values[0]]]
    width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(9, 5))
    for index, method in enumerate(methods):
        values = [benchmark["summary"][lmax][method][field] * scale for lmax in lmax_values]
        ax.bar(np.arange(len(lmax_values)) + index * width, values, width, color=COLORS[method],
               label=METHOD_LABELS[method])
    ax.set_xticks(np.arange(len(lmax_values)) + width * (len(methods) - 1) / 2)
    ax.set_xticklabels([f"lmax = {lmax}" for lmax in lmax_values])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    save(fig, name, saved)


def predicted_latency_by_lmax(benchmark, saved):
    lmax_values = [int(lmax) for lmax in benchmark["summary"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in ("dp_calibrated", "baseline", "texttiling", "dp_quadratic"):
        values = [benchmark["summary"][str(lmax)][method]["predicted_latency_ms"] / 1000 for lmax in lmax_values]
        ax.plot(lmax_values, values, marker="o", color=COLORS[method], label=METHOD_LABELS[method])
    ax.set_xlabel("lmax (tokens)")
    ax.set_ylabel("Latencia predicha por documento (s)")
    ax.set_title("Latencia predicha frente a lmax (B-evaluación, función de costo única)")
    ax.set_ylim(bottom=0)
    ax.legend()
    save(fig, "latencia_predicha_vs_lmax.png", saved)


def weight_curves(by_lmax, rows_key, title, name, saved, selected=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    for lmax, entry in by_lmax.items():
        rows = entry[rows_key]
        weights = [max(row["coherence_weight_ms"], 0.5) for row in rows]
        ax.plot(weights, [row["pk"] for row in rows], marker="o", color=LMAX_COLORS.get(lmax), label=f"lmax = {lmax}")
    if selected is not None:
        ax.axvline(selected, color="black", linestyle="--", linewidth=1, label=f"Peso vigente: {selected:g} ms")
    ax.set_xscale("log")
    ax.set_xlabel("Peso de coherencia (ms; el 0 se dibuja en 0,5)")
    ax.set_ylabel("Pk medio (menor es mejor)")
    ax.set_title(title)
    ax.legend()
    save(fig, name, saved)


def complexity(results, saved):
    fig, ax = plt.subplots(figsize=(8, 5))
    for lmax, entry in results["by_lmax"].items():
        rows = entry["rows"]
        slope = entry["log_log_slope"]
        ax.loglog([row["n"] for row in rows], [row["median_s"] for row in rows], marker="o",
                  label=f"lmax = {lmax}: pendiente {slope['slope']:.2f} "
                        f"[{slope['ci95'][0]:.2f}; {slope['ci95'][1]:.2f}]")
    ax.set_xlabel("Número de oraciones n")
    ax.set_ylabel("Tiempo del núcleo del DP (s, mediana)")
    ax.set_title("Tiempo del núcleo del DP con el costo calibrado")
    ax.legend(fontsize=8)
    save(fig, "complejidad_nucleo.png", saved)


def pk_difference_by_document(cases, saved):
    rows = cases["failure_analysis"]["diagnostics"]
    fig, ax = plt.subplots(figsize=(9, 5))
    values = [row["mean_pk_delta"] for row in rows]
    ax.barh([row["id"] for row in rows], values, color=["#0072B2" if v < 0 else "#D55E00" for v in values])
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Pk del DP calibrado menos Pk del DP sin coherencia (media de los tres lmax)")
    ax.set_title("Efecto del término de coherencia por documento (B-evaluación; negativo = mejor)")
    save(fig, "diferencia_pk_por_documento.png", saved)


def measured_latency_by_method(efficiency, saved):
    lmax_values = list(efficiency["summary"])
    methods = [m for m in efficiency["methods"] if efficiency["summary"][lmax_values[0]][m]["mean_latency_ms"]]
    width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(9, 5))
    for index, method in enumerate(methods):
        values = [efficiency["summary"][lmax][method]["mean_latency_ms"] / 1000 for lmax in lmax_values]
        ax.bar(np.arange(len(lmax_values)) + index * width, values, width, color=COLORS.get(method),
               label=METHOD_LABELS[method])
    ax.set_xticks(np.arange(len(lmax_values)) + width * (len(methods) - 1) / 2)
    ax.set_xticklabels([f"lmax = {lmax}" for lmax in lmax_values])
    ax.set_ylabel("Latencia medida por documento (s, media de medianas)")
    ax.set_title(f"Latencia medida por método ({efficiency['llm_model']}, {efficiency['repetitions']} repeticiones)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    save(fig, "latencia_medida_por_metodo.png", saved)


def predicted_versus_measured(validation, saved):
    records = validation["records"]
    predicted = np.array([r["predicted_ms"] for r in records]) / 1000
    measured = np.array([r["latency_ms"] for r in records]) / 1000
    fit = validation["pooled"]["per_call"]["calibrated_direct"]
    limit = max(predicted.max(), measured.max()) * 1.05
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(predicted, measured, s=8, alpha=0.4, color="#0072B2")
    ax.plot([0, limit], [0, limit], color="black", linestyle="--", linewidth=1, label="Predicción perfecta")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("Latencia predicha por llamada (s)")
    ax.set_ylabel("Latencia medida por llamada (s)")
    ax.set_title(f"Predicha frente a medida (R² = {fit['r2']:.3f}, EAM = {fit['mae_ms']:.0f} ms)")
    ax.legend()
    save(fig, "latencia_predicha_vs_medida.png", saved)


def latency_versus_pk(benchmark, efficiency, saved):
    lmax_values = list(efficiency["summary"])
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in ("dp_calibrated", "baseline", "sliding_window", "texttiling", "dp_quadratic"):
        latency = [efficiency["summary"][lmax][method]["mean_latency_ms"] / 1000 for lmax in lmax_values]
        quality = [benchmark["summary"][lmax][method]["pk"] for lmax in lmax_values]
        if any(value is None for value in quality):
            continue
        ax.plot(latency, quality, marker="o", color=COLORS[method], label=METHOD_LABELS[method])
        if len(set(quality)) == 1 and max(latency) - min(latency) < 0.01 * max(latency):
            ax.annotate("todos los lmax", (latency[0], quality[0]), textcoords="offset points", xytext=(4, -12),
                        fontsize=7)
            continue
        for x, y, lmax in zip(latency, quality, lmax_values):
            ax.annotate(lmax, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xscale("log")
    ax.set_xticks([10, 20, 50, 100, 150])
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Latencia medida por documento (s, escala logarítmica)")
    ax.set_ylabel("Pk medio (menor es mejor)")
    ax.set_title("Latencia frente a calidad de cortes según lmax (B-evaluación; etiqueta = lmax)")
    ax.legend(fontsize=8)
    save(fig, "latencia_vs_pk_por_lmax.png", saved)


def main():
    argparse.ArgumentParser(description="Figuras de la tesis a partir de los resultados vigentes").parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    saved, missing = [], []
    calibration = load_json("latency_calibration.json")
    benchmark = load_json("benchmark_long_eval.json")
    selection = load_json("coherence_weight_selection.json")
    sensitivity = load_json("sensitivity_results.json")
    complexity_results = load_json("complexity_results.json")
    cases = load_json("case_studies.json")
    efficiency = load_json("inference_efficiency_long_eval.json")
    validation = load_json("cost_model_validation.json")

    cost_by_k(saved)
    if calibration:
        latency_versus_length(calibration, saved)
    if benchmark:
        grouped_bars(benchmark, "pk", "Pk medio (menor es mejor)", "Pk por método y lmax (B-evaluación)",
                     "pk_por_metodo.png", 1, saved)
        grouped_bars(benchmark, "num_calls", "Llamadas por documento", "Llamadas al LLM por método y lmax (B-evaluación)",
                     "llamadas_por_metodo.png", 1, saved)
        predicted_latency_by_lmax(benchmark, saved)
    if selection:
        weight_curves(selection["by_lmax"], "results", "Elección del peso de coherencia (B-desarrollo)",
                      "seleccion_peso_coherencia.png", saved, selection["selected_weight_ms"])
    if sensitivity:
        weight_curves(sensitivity["by_lmax"], "coherence_weight",
                      f"Sensibilidad al peso de coherencia (B-{'evaluación' if sensitivity['split'] == 'eval' else 'desarrollo'}, descriptiva)",
                      "sensibilidad_peso_coherencia.png", saved, config.COHERENCE_WEIGHT_MS)
    if complexity_results:
        complexity(complexity_results, saved)
    if cases:
        pk_difference_by_document(cases, saved)
    if efficiency:
        measured_latency_by_method(efficiency, saved)
        if benchmark:
            latency_versus_pk(benchmark, efficiency, saved)
    else:
        missing.append("latencia_medida_por_metodo.png (falta outputs/inference_efficiency_long_eval.json, TASK-0703)")
    if validation:
        predicted_versus_measured(validation, saved)
    else:
        missing.append("latencia_predicha_vs_medida.png (falta outputs/cost_model_validation.json, TASK-0704)")
    for item in missing:
        print(f"  Sin generar: {item}")
    print(f"{len(saved)} figuras en {os.path.relpath(OUTPUT_DIR, config.ROOT_DIR)}")


if __name__ == "__main__":
    main()

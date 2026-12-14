import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.segmentation import config

EFFICIENCY_EVAL = os.path.join(config.OUTPUTS_DIR, "inference_efficiency_long_eval.json")
REPRODUCED_CALIBRATION = os.path.join(config.OUTPUTS_DIR, "latency_calibration_reproduccion.json")


def ollama_steps():
    return [
        ("Calibración de latencia (sesión de reproducción; no sustituye a la oficial)",
         ["latency_calibration.py", "--output", REPRODUCED_CALIBRATION]),
        ("Latencia por método, B-evaluación", ["inference_efficiency.py", "--corpus", "long", "--split", "eval"]),
        ("Latencia por método, corpus C", ["inference_efficiency.py", "--corpus", "real"]),
        ("Latencia por método, corpus A", ["inference_efficiency.py", "--corpus", "control"]),
    ]


def deterministic_steps(with_efficiency):
    statistics_step = (
        ("Contraste de hipótesis con latencia medida (DEC-21)",
         ["statistical_analysis.py", "--benchmark", os.path.join(config.OUTPUTS_DIR, "benchmark_long_eval.json"),
          "--efficiency", EFFICIENCY_EVAL])
        if with_efficiency else
        ("Contraste de H2 y anticipo de H1 con latencia predicha (no es el contraste de H1)",
         ["statistical_analysis.py", "--benchmark", os.path.join(config.OUTPUTS_DIR, "benchmark_long_eval.json"),
          "--output", os.path.join(config.OUTPUTS_DIR, "statistical_results_long_eval_predicted.json")])
    )
    steps = [
        ("Benchmark, corpus A (control)", ["run_benchmark.py", "--corpus", "control"]),
        ("Benchmark, B-desarrollo", ["run_benchmark.py", "--corpus", "long", "--split", "dev"]),
        ("Elección del peso de coherencia (B-desarrollo)", ["coherence_weight_selection.py"]),
        ("Benchmark, B-evaluación", ["run_benchmark.py", "--corpus", "long", "--split", "eval"]),
        ("Benchmark, corpus C", ["run_benchmark.py", "--corpus", "real"]),
        statistics_step,
        ("Sensibilidad (B-evaluación, descriptiva)", ["sensitivity_analysis.py"]),
        ("Complejidad del núcleo del DP", ["complexity_analysis.py"]),
        ("Estudios de caso y análisis de fallos", ["case_studies.py"]),
        ("Caracterización de los corpus", ["corpus_analysis.py"]),
        ("Ablación del tokenizador (B-evaluación, descriptiva)", ["tokenizer_ablation.py"]),
    ]
    if with_efficiency:
        steps.append(("Validación del modelo de costo contra la latencia medida", ["cost_validation.py"]))
    steps.append(("Figuras de la tesis", ["thesis_figures.py"]))
    return steps


def run_step(index, total, label, arguments):
    print(f"\n[{index}/{total}] {label}", flush=True)
    started = time.time()
    completed = subprocess.run([sys.executable, os.path.join(ROOT, "experiments", arguments[0]), *arguments[1:]],
                               cwd=ROOT)
    if completed.returncode != 0:
        print(f"FALLO en el paso {index} ({label}): código {completed.returncode}", flush=True)
        sys.exit(completed.returncode)
    print(f"[{index}/{total}] terminado en {time.time() - started:.0f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Regenera todos los resultados de la tesis")
    parser.add_argument("--with-ollama", action="store_true",
                        help="Incluye la calibración y la latencia por método (requieren Ollama y unas 8 h con el "
                             "equipo libre)")
    args = parser.parse_args()

    steps = ollama_steps() if args.with_ollama else []
    with_efficiency = args.with_ollama or os.path.exists(EFFICIENCY_EVAL)
    steps += deterministic_steps(with_efficiency)
    if not args.with_ollama:
        print("AVISO: se omiten la calibración de latencia y la medición por método (requieren Ollama); "
              "use --with-ollama para incluirlas.")
    if not with_efficiency:
        print("AVISO: no existe outputs/inference_efficiency_long_eval.json; H1 queda sin contrastar y se omite "
              "la validación del modelo de costo.")
    print(f"{len(steps)} pasos")
    for index, (label, arguments) in enumerate(steps, 1):
        run_step(index, len(steps), label, arguments)
    print("\nTodos los pasos terminaron sin error.")


if __name__ == "__main__":
    main()

import argparse
import json
import os
import statistics
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.segmentation import config
from src.segmentation.corpus import load_corpus, prepare_document, require_frozen_corpus
from src.segmentation.cost import CalibratedCost
from src.segmentation.methods import DP_CALIBRATED, describe_spans, segment_all
from src.segmentation.metrics import boundary_cuts
from src.segmentation.provenance import run_metadata

from coherence_weight_selection import DEFAULT_WEIGHTS
from run_benchmark import boundary_metrics


def calibrated_variant(model, **changes):
    values = {"fixed_ms": model.fixed_ms, "per_token_ms": model.per_token_ms,
              "per_token_squared_ms": model.per_token_squared_ms, "coherence_weight_ms": model.coherence_weight_ms}
    values.update(changes)
    return CalibratedCost(**values)


def coefficient_intervals(calibration):
    fit = calibration["task"]["fits"]["quadratic"]
    intervals = fit["confidence_intervals_95"]
    generated = calibration["cost_model"]["mean_generated_tokens"]
    return {
        "fixed_ms": [intervals["intercept_ms"][index] + intervals["per_generated_token_ms"][index] * generated
                     for index in (0, 1)],
        "per_token_ms": intervals["per_token_ms"],
        "per_token_squared_ms": intervals["per_token_squared_ms"],
    }


def evaluate_model(prepared_documents, lmin, lmax, model):
    rows = []
    for document in prepared_documents:
        spans = segment_all(document.prepared, lmin, lmax, model, methods=(DP_CALIBRATED,))[DP_CALIBRATED]
        description = describe_spans(document.prepared, spans, model)
        boundaries = boundary_metrics(boundary_cuts(spans), document.section_cuts, document.prepared.num_sentences)
        rows.append({"id": document.id, "cuts": boundary_cuts(spans), "num_calls": description["num_calls"],
                     "predicted_latency_ms": description["predicted_latency_ms"],
                     "mean_cut_block_similarity": description["coherence"]["mean_cut_block_similarity"],
                     "pk": boundaries["pk"], "window_diff": boundaries["window_diff"],
                     "f1_tolerance_2": boundaries["f1_tolerance_2"]})
    return rows


def summarize(rows, reference_rows=None):
    similarities = [row["mean_cut_block_similarity"] for row in rows if row["mean_cut_block_similarity"] is not None]
    summary = {field: statistics.mean(row[field] for row in rows)
               for field in ("num_calls", "predicted_latency_ms", "pk", "window_diff", "f1_tolerance_2")}
    summary["mean_cut_block_similarity"] = statistics.mean(similarities) if similarities else None
    if reference_rows is not None:
        summary["documents_with_different_cuts"] = sum(
            row["cuts"] != reference["cuts"] for row, reference in zip(rows, reference_rows))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Sensibilidad del DP calibrado al peso de coherencia, a lmax "
                                                 "y a los coeficientes calibrados")
    parser.add_argument("--split", choices=("dev", "eval"), default="eval")
    parser.add_argument("--calibration", default=config.LATENCY_CALIBRATION_PATH)
    parser.add_argument("--lmin", type=int, default=config.LMIN)
    parser.add_argument("--lmax", type=int, nargs="+", default=list(config.LMAX_LONG))
    parser.add_argument("--weights", type=float, nargs="+", default=list(DEFAULT_WEIGHTS))
    parser.add_argument("--output", default=os.path.join(config.OUTPUTS_DIR, "sensitivity_results.json"))
    args = parser.parse_args()

    digest = require_frozen_corpus(config.CORPUS_LONG_PATH)
    with open(args.calibration, encoding="utf-8") as handle:
        calibration = json.load(handle)
    reference_model = CalibratedCost.from_calibration(args.calibration)
    intervals = coefficient_intervals(calibration)
    documents = load_corpus(config.CORPUS_LONG_PATH, args.split)
    prepared_documents = [prepare_document(document) for document in documents]

    by_lmax = {}
    for lmax in args.lmax:
        reference_rows = evaluate_model(prepared_documents, args.lmin, lmax, reference_model)
        weights = [{"coherence_weight_ms": weight,
                    **summarize(evaluate_model(prepared_documents, args.lmin, lmax,
                                               calibrated_variant(reference_model, coherence_weight_ms=weight)),
                                reference_rows)}
                   for weight in sorted(args.weights)]
        coefficients = []
        for name, bounds in intervals.items():
            for label, value in zip(("lower", "upper"), bounds):
                rows = evaluate_model(prepared_documents, args.lmin, lmax,
                                      calibrated_variant(reference_model, **{name: value}))
                coefficients.append({"coefficient": name, "bound": label, "value": value,
                                     **summarize(rows, reference_rows)})
        by_lmax[str(lmax)] = {"reference": summarize(reference_rows), "coherence_weight": weights,
                              "coefficients": coefficients, "documents": reference_rows}
        print(f"\nlmax = {lmax}")
        print(f"{'peso (ms)':>10} {'llamadas':>9} {'lat. pred.':>11} {'Pk':>6} {'docs con otros cortes':>22}")
        for row in weights:
            print(f"{row['coherence_weight_ms']:>10.0f} {row['num_calls']:>9.2f} {row['predicted_latency_ms']:>11.0f} "
                  f"{row['pk']:>6.3f} {row['documents_with_different_cuts']:>22}")
        for row in coefficients:
            print(f"{row['coefficient']:>22} {row['bound']:<5} {row['value']:>12.6g}  Pk {row['pk']:.3f}  "
                  f"llamadas {row['num_calls']:.2f}  docs con otros cortes {row['documents_with_different_cuts']}")

    result = {
        **run_metadata({"lmin": args.lmin, "lmax": args.lmax, "weights": sorted(args.weights),
                        "reference_coherence_weight_ms": reference_model.coherence_weight_ms}),
        "corpus": "long",
        "corpus_sha256": digest,
        "split": args.split,
        "role": "descriptivo: el peso de coherencia vigente se eligió en desarrollo y no se vuelve a elegir aquí",
        "calibration_path": os.path.relpath(os.path.abspath(args.calibration), config.ROOT_DIR),
        "coefficient_intervals_95": intervals,
        "fixed_ms_interval_rule": "extremos del intervalo del intercepto más los del coste por token generado por "
                                  "la media de tokens generados (cota conservadora)",
        "by_lmax": by_lmax,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(f"\nGuardado en {args.output}")


if __name__ == "__main__":
    main()

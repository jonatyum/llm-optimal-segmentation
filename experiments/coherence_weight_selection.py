import argparse
import json
import os
import statistics
import sys
import warnings
from datetime import datetime, timezone

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.segmentation import config
from src.segmentation.corpus import corpus_sha256, load_corpus, prepare_document
from src.segmentation.cost import CalibratedCost
from src.segmentation.methods import DP_CALIBRATED, describe_spans, segment_all
from src.segmentation.metrics import boundary_cuts
from src.segmentation.provenance import git_state

from run_benchmark import boundary_metrics

DEFAULT_WEIGHTS = (0.0, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0, 400.0, 800.0, 1600.0)
SELECTION_METRIC = "pk"


def evaluate_weight(prepared_documents, lmin, lmax, base_model, weight):
    model = CalibratedCost(fixed_ms=base_model.fixed_ms, per_token_ms=base_model.per_token_ms,
                           per_token_squared_ms=base_model.per_token_squared_ms, coherence_weight_ms=weight)
    rows = []
    for document in prepared_documents:
        spans = segment_all(document.prepared, lmin, lmax, model, methods=(DP_CALIBRATED,))[DP_CALIBRATED]
        description = describe_spans(document.prepared, spans, model)
        metrics = boundary_metrics(boundary_cuts(spans), document.section_cuts, document.prepared.num_sentences)
        rows.append({"id": document.id, "num_calls": description["num_calls"],
                     "predicted_latency_ms": description["predicted_latency_ms"],
                     "mean_cut_block_similarity": description["coherence"]["mean_cut_block_similarity"],
                     **(metrics or {})})
    return {
        "coherence_weight_ms": weight,
        "num_calls": statistics.mean(row["num_calls"] for row in rows),
        "predicted_latency_ms": statistics.mean(row["predicted_latency_ms"] for row in rows),
        "mean_cut_block_similarity": statistics.mean(row["mean_cut_block_similarity"] for row in rows
                                                     if row["mean_cut_block_similarity"] is not None),
        "pk": statistics.mean(row["pk"] for row in rows),
        "window_diff": statistics.mean(row["window_diff"] for row in rows),
        "f1_tolerance_0": statistics.mean(row["f1_tolerance_0"] or 0.0 for row in rows),
        "f1_tolerance_2": statistics.mean(row["f1_tolerance_2"] or 0.0 for row in rows),
        "documents": rows,
    }


def select_weight(results, max_extra_latency_share):
    reference = results[0]["predicted_latency_ms"]
    admissible = [r for r in results if r["predicted_latency_ms"] <= reference * (1 + max_extra_latency_share)]
    best = min(round(r[SELECTION_METRIC], 6) for r in admissible)
    return min(r["coherence_weight_ms"] for r in admissible if round(r[SELECTION_METRIC], 6) == best)


def select_global_weight(by_lmax, max_extra_latency_share):
    weights = [r["coherence_weight_ms"] for r in next(iter(by_lmax.values()))["results"]]
    admissible = []
    for weight in weights:
        rows = [next(r for r in entry["results"] if r["coherence_weight_ms"] == weight) for entry in by_lmax.values()]
        references = [entry["results"][0]["predicted_latency_ms"] for entry in by_lmax.values()]
        if all(r["predicted_latency_ms"] <= ref * (1 + max_extra_latency_share) for r, ref in zip(rows, references)):
            admissible.append((weight, statistics.mean(r[SELECTION_METRIC] for r in rows)))
    best = min(round(score, 6) for _, score in admissible)
    return min(weight for weight, score in admissible if round(score, 6) == best)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", default=config.LATENCY_CALIBRATION_PATH)
    parser.add_argument("--lmin", type=int, default=config.LMIN)
    parser.add_argument("--lmax", type=int, nargs="+", default=list(config.LMAX_LONG))
    parser.add_argument("--weights", type=float, nargs="+", default=list(DEFAULT_WEIGHTS))
    parser.add_argument("--max-extra-latency-share", type=float, default=0.05)
    parser.add_argument("--output", default=os.path.join(config.OUTPUTS_DIR, "coherence_weight_selection.json"))
    args = parser.parse_args()

    base_model = CalibratedCost.from_calibration(args.calibration)
    documents = load_corpus(config.CORPUS_LONG_PATH, "dev")
    prepared_documents = [prepare_document(document) for document in documents]
    by_lmax = {}
    for lmax in args.lmax:
        results = [evaluate_weight(prepared_documents, args.lmin, lmax, base_model, weight)
                   for weight in sorted(args.weights)]
        by_lmax[str(lmax)] = {"results": results,
                              "selected_weight_ms": select_weight(results, args.max_extra_latency_share)}
        print(f"\nlmax = {lmax}")
        print(f"{'peso (ms)':>10} {'llamadas':>9} {'lat. pred.':>11} {'sim. cortes':>11} {'Pk':>6} {'WD':>6} "
              f"{'F1±0':>6} {'F1±2':>6}")
        for r in results:
            print(f"{r['coherence_weight_ms']:>10.0f} {r['num_calls']:>9.2f} {r['predicted_latency_ms']:>11.0f} "
                  f"{r['mean_cut_block_similarity']:>11.3f} {r['pk']:>6.3f} {r['window_diff']:>6.3f} "
                  f"{r['f1_tolerance_0']:>6.3f} {r['f1_tolerance_2']:>6.3f}")
        print(f"peso elegido: {by_lmax[str(lmax)]['selected_weight_ms']} ms")

    global_weight = select_global_weight(by_lmax, args.max_extra_latency_share)
    print(f"peso elegido para todos los lmax: {global_weight} ms")
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        **git_state(),
        "corpus_sha256": corpus_sha256(config.CORPUS_LONG_PATH),
        "split": "dev",
        "documents": [document["id"] for document in documents],
        "calibration_path": os.path.relpath(os.path.abspath(args.calibration), config.ROOT_DIR),
        "selection_rule": (f"mínimo {SELECTION_METRIC} entre los pesos cuya latencia predicha no supera en más de "
                           f"{args.max_extra_latency_share:.0%} a la del peso 0; ante empate, el menor peso"),
        "global_selection_rule": (f"mínimo {SELECTION_METRIC} medio entre los lmax, entre los pesos admisibles "
                                  "en todos los lmax; ante empate, el menor peso. La agregación se añadió tras "
                                  "un empate en lmax=3000 y la métrica pasó de F1±2 a Pk (métrica principal, "
                                  "DEC-11) el 16-nov-2026, antes de usar los documentos de evaluación"),
        "selected_weight_ms": global_weight,
        "lmin": args.lmin,
        "by_lmax": by_lmax,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(f"\nGuardado en {args.output}")


if __name__ == "__main__":
    main()

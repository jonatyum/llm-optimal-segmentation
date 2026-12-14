import argparse
import json
import os
import statistics
import sys
import warnings
from datetime import datetime, timezone

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.segmentation import config
from src.segmentation.corpus import load_corpus, prepare_document, require_frozen_corpus
from src.segmentation.cost import CalibratedCost, QuadraticCost
from src.segmentation.methods import (
    DP_CALIBRATED,
    METHOD_LABELS,
    PARTITION_METHODS,
    describe_spans,
    segment_all,
)
from src.segmentation.metrics import boundary_cuts
from src.segmentation.segmentation_metrics import boundaries_from_cuts, cut_agreement, pk, window_diff
from src.segmentation.provenance import git_state

CORPORA = {
    "control": config.CORPUS_CONTROL_PATH,
    "long": config.CORPUS_LONG_PATH,
    "real": config.CORPUS_REAL_PATH,
}
DEFAULT_LMAX = {"control": (config.LMAX,), "long": config.LMAX_LONG, "real": config.LMAX_LONG}
BOUNDARY_TOLERANCES = (0, 2)
SUMMARY_FIELDS = ("num_calls", "predicted_latency_ms", "calibrated_cost_ms", "processed_tokens",
                  "repeated_tokens")
COHERENCE_FIELDS = ("mean_cut_block_similarity", "mean_cut_similarity", "weighted_coherence",
                    "single_sentence_share")
BOUNDARY_FIELDS = ("pk", "window_diff", "f1_tolerance_0", "f1_tolerance_2")


def boundary_metrics(cuts, reference_cuts, num_sentences):
    if not reference_cuts or num_sentences < 2:
        return None
    reference = boundaries_from_cuts(reference_cuts, num_sentences)
    hypothesis = boundaries_from_cuts(cuts, num_sentences)
    metrics = {"pk": pk(reference, hypothesis), "window_diff": window_diff(reference, hypothesis)}
    for tolerance in BOUNDARY_TOLERANCES:
        agreement = cut_agreement(cuts, reference_cuts, tolerance)
        metrics[f"f1_tolerance_{tolerance}"] = agreement["f1"]
        metrics[f"precision_tolerance_{tolerance}"] = agreement["precision"]
        metrics[f"recall_tolerance_{tolerance}"] = agreement["recall"]
    return metrics


def run_document(document, lmin, lmax_values, cost_model, quadratic_model, methods):
    prepared_document = prepare_document(document)
    prepared = prepared_document.prepared
    record = {
        "id": document["id"],
        "split": document.get("split"),
        "num_sentences": prepared.num_sentences,
        "total_tokens": prepared.total_tokens,
        "section_cuts": prepared_document.section_cuts,
        "paragraph_cuts": prepared_document.paragraph_cuts,
        "mean_block_similarity": (statistics.mean(prepared.block_sims) if prepared.block_sims else None),
        "by_lmax": {},
    }
    for lmax in lmax_values:
        spans_by_method = segment_all(prepared, lmin, lmax, cost_model, quadratic_model, methods=methods)
        results = {}
        for method, spans in spans_by_method.items():
            description = describe_spans(prepared, spans, cost_model, quadratic_model)
            if method in PARTITION_METHODS:
                description["boundaries"] = boundary_metrics(
                    boundary_cuts(spans), prepared_document.section_cuts, prepared.num_sentences)
            results[method] = description
        require_boundary_metrics(results, prepared_document.section_cuts, document["id"], lmax)
        record["by_lmax"][str(lmax)] = results
    return record


def require_boundary_metrics(results, reference_cuts, document_id, lmax):
    if not reference_cuts:
        return
    missing = [method for method, description in results.items()
               if method in PARTITION_METHODS and not description.get("boundaries")]
    if missing:
        raise RuntimeError(f"Sin métricas de frontera en {document_id} (lmax={lmax}): {missing}")


def mean_or_none(values):
    present = [value for value in values if value is not None]
    return statistics.mean(present) if present else None


def summarize(records, lmax_values, methods):
    summary = {}
    for lmax in lmax_values:
        by_method = {}
        for method in methods:
            rows = [record["by_lmax"][str(lmax)][method] for record in records]
            entry = {field: mean_or_none([row[field] for row in rows]) for field in SUMMARY_FIELDS}
            entry.update({field: mean_or_none([row["coherence"][field] for row in rows])
                          for field in COHERENCE_FIELDS})
            boundaries = [row.get("boundaries") for row in rows if row.get("boundaries")]
            entry.update({field: mean_or_none([row[field] for row in boundaries])
                          for field in BOUNDARY_FIELDS})
            entry["documents"] = len(rows)
            entry["documents_with_boundaries"] = len(boundaries)
            by_method[method] = entry
        summary[str(lmax)] = by_method
    return summary


def print_summary(summary):
    for lmax, by_method in summary.items():
        print(f"\nlmax = {lmax}")
        print(f"{'Método':<30} {'Llamadas':>8} {'Lat. pred. (ms)':>15} {'Sim. bloque cortes':>18} "
              f"{'Pk':>6} {'WD':>6} {'F1±2':>6}")
        for method, entry in by_method.items():
            def show(value, width, digits):
                return f"{value:>{width}.{digits}f}" if value is not None else f"{'—':>{width}}"
            print(f"{METHOD_LABELS[method]:<30} {show(entry['num_calls'], 8, 2)} "
                  f"{show(entry['predicted_latency_ms'], 15, 0)} "
                  f"{show(entry['mean_cut_block_similarity'], 18, 3)} {show(entry['pk'], 6, 3)} "
                  f"{show(entry['window_diff'], 6, 3)} {show(entry['f1_tolerance_2'], 6, 3)}")


def parse_lmax(value):
    return tuple(int(item) for item in value.split(","))


def main():
    parser = argparse.ArgumentParser(description="Benchmark de los métodos de segmentación")
    parser.add_argument("--corpus", choices=sorted(CORPORA), default="long")
    parser.add_argument("--split", choices=("dev", "eval"), default=None)
    parser.add_argument("--lmin", type=int, default=config.LMIN)
    parser.add_argument("--lmax", type=parse_lmax, default=None)
    parser.add_argument("--calibration", default=config.LATENCY_CALIBRATION_PATH)
    parser.add_argument("--coherence-weight", type=float, default=config.COHERENCE_WEIGHT_MS)
    parser.add_argument("--methods", default=",".join(METHOD_LABELS))
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    corpus_path = CORPORA[args.corpus]
    digest = require_frozen_corpus(corpus_path)
    lmax_values = args.lmax or DEFAULT_LMAX[args.corpus]
    methods = tuple(args.methods.split(","))
    unknown = [method for method in methods if method not in METHOD_LABELS]
    if unknown:
        parser.error(f"Métodos desconocidos: {unknown}")
    if DP_CALIBRATED not in methods and "uniform_same_k" in methods:
        methods = (DP_CALIBRATED,) + methods
    cost_model = CalibratedCost.from_calibration(args.calibration, coherence_weight_ms=args.coherence_weight)
    quadratic_model = QuadraticCost()
    documents = load_corpus(corpus_path, args.split)
    if not documents:
        parser.error(f"El corpus {args.corpus} no tiene documentos con split={args.split}.")

    print(f"Corpus {args.corpus} ({len(documents)} documentos, split={args.split}), lmax={lmax_values}, "
          f"lmin={args.lmin}, peso de coherencia={args.coherence_weight} ms")
    records = []
    for index, document in enumerate(documents, 1):
        print(f"[{index}/{len(documents)}] {document['id']}", flush=True)
        records.append(run_document(document, args.lmin, lmax_values, cost_model, quadratic_model, methods))

    summary = summarize(records, lmax_values, methods)
    print_summary(summary)

    output = args.output or os.path.join(
        config.OUTPUTS_DIR, f"benchmark_{args.corpus}{'_' + args.split if args.split else ''}.json")
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        **git_state(),
        "corpus": args.corpus,
        "corpus_path": os.path.relpath(corpus_path, config.ROOT_DIR),
        "corpus_sha256": digest,
        "split": args.split,
        "params": {
            "lmin": args.lmin,
            "lmax": list(lmax_values),
            "coherence_weight_ms": args.coherence_weight,
            "coherence_block_size": config.COHERENCE_BLOCK_SIZE,
            "sliding_window_overlap_ratio": config.SLIDING_WINDOW_OVERLAP / config.LMAX,
            "quadratic_model": {"coherence_lambda": quadratic_model.coherence_lambda,
                                "fixed_cost": quadratic_model.fixed_cost},
            "tokenizer": config.TOKENIZER_MODEL,
            "spacy_model": config.SPACY_MODEL,
            "embedding_model": config.EMBEDDING_MODEL,
        },
        "calibration_path": os.path.relpath(os.path.abspath(args.calibration), config.ROOT_DIR),
        "cost_model": {"fixed_ms": cost_model.fixed_ms, "per_token_ms": cost_model.per_token_ms,
                       "per_token_squared_ms": cost_model.per_token_squared_ms},
        "methods": {method: METHOD_LABELS[method] for method in methods},
        "summary": summary,
        "documents": records,
    }
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(f"\nGuardado en {output}")


if __name__ == "__main__":
    main()

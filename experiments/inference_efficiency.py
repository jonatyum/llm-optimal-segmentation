import argparse
import json
import os
import random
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
from src.segmentation.cost import CalibratedCost
from src.segmentation.llm_client import default_options, require_local_server, run_inference
from src.segmentation.methods import MAIN_METHODS, METHOD_LABELS, segment_all
from src.segmentation.provenance import git_state

from latency_calibration import unique_prompts
from run_benchmark import CORPORA, DEFAULT_LMAX

REPETITIONS = 5
ORDER_SEED = 20261116
WARMUP_CALLS = 2
CALL_FIELDS = ("latency_ms", "prompt_eval_ms", "response_eval_ms", "load_ms", "prompt_tokens",
               "response_tokens")


def segment_texts(prepared, spans):
    return [" ".join(prepared.sentences[start:end]) for start, end in spans]


def run_method(texts, prefixes, model, options):
    calls = []
    for text in texts:
        result = run_inference(next(prefixes) + text, model=model, options=options)
        calls.append({field: getattr(result, field) for field in CALL_FIELDS})
    totals = {field: float(sum(call[field] for call in calls)) for field in CALL_FIELDS}
    totals["num_calls"] = len(calls)
    return {"totals": totals, "calls": calls}


def plan_measurements(documents, lmin, lmax_values, cost_model, methods):
    plans = []
    for document in documents:
        prepared = prepare_document(document).prepared
        first_lmax = {}
        plan = {"document": document, "prepared": prepared, "spans": {}, "reused": {}}
        for lmax in lmax_values:
            spans = segment_all(prepared, lmin, lmax, cost_model, methods=methods)
            reused = {}
            for method in methods:
                signature = (method, tuple(tuple(span) for span in spans[method]))
                if signature in first_lmax:
                    reused[method] = first_lmax[signature]
                else:
                    first_lmax[signature] = lmax
            plan["spans"][lmax], plan["reused"][lmax] = spans, reused
        plans.append(plan)
    return plans


def estimated_hours(plans, progress, cost_model, repetitions):
    total_ms = 0.0
    for plan in plans:
        prepared = plan["prepared"]
        for lmax, spans in plan["spans"].items():
            for method, method_spans in spans.items():
                if method in plan["reused"][lmax]:
                    continue
                pending = sum((plan["document"]["id"], lmax, method, repetition) not in progress
                              for repetition in range(repetitions))
                tokens = [prepared.span_tokens(start, end) for start, end in method_spans]
                total_ms += pending * cost_model.predicted_latency_ms(tokens)
    return total_ms / 3_600_000


def load_progress(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        return {(row["document"], row["lmax"], row["method"], row["repetition"]): row
                for row in json.load(handle)}


def save_progress(path, progress):
    temporary_path = f"{path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as handle:
        json.dump(list(progress.values()), handle, ensure_ascii=False)
    os.replace(temporary_path, path)


def summarize(progress, documents, lmax_values, methods):
    summary = {}
    for lmax in lmax_values:
        by_method = {}
        for method in methods:
            per_document = []
            for document in documents:
                rows = [row for key, row in progress.items()
                        if key[0] == document["id"] and key[1] == lmax and key[2] == method]
                if rows:
                    per_document.append({
                        "document": document["id"],
                        "num_calls": rows[0]["totals"]["num_calls"],
                        "latency_ms": statistics.median(row["totals"]["latency_ms"] for row in rows),
                        "prompt_eval_ms": statistics.median(row["totals"]["prompt_eval_ms"] for row in rows),
                        "response_eval_ms": statistics.median(row["totals"]["response_eval_ms"] for row in rows),
                        "repetitions": len(rows),
                    })
            by_method[method] = {
                "documents": per_document,
                "mean_latency_ms": statistics.mean(d["latency_ms"] for d in per_document) if per_document else None,
                "mean_num_calls": statistics.mean(d["num_calls"] for d in per_document) if per_document else None,
            }
        summary[str(lmax)] = by_method
    return summary


def main():
    parser = argparse.ArgumentParser(description="Latencia real de cada segmentación con Ollama local")
    parser.add_argument("--corpus", choices=sorted(CORPORA), default="long")
    parser.add_argument("--split", choices=("dev", "eval"), default=None)
    parser.add_argument("--lmin", type=int, default=config.LMIN)
    parser.add_argument("--lmax", type=lambda v: tuple(int(x) for x in v.split(",")), default=None)
    parser.add_argument("--methods", default=",".join(MAIN_METHODS))
    parser.add_argument("--repetitions", type=int, default=REPETITIONS)
    parser.add_argument("--calibration", default=config.LATENCY_CALIBRATION_PATH)
    parser.add_argument("--coherence-weight", type=float, default=config.COHERENCE_WEIGHT_MS)
    parser.add_argument("--model", default=config.LLM_MODEL)
    parser.add_argument("--output", default=None)
    parser.add_argument("--estimate-only", action="store_true")
    args = parser.parse_args()

    methods = tuple(args.methods.split(","))
    unknown = [method for method in methods if method not in METHOD_LABELS]
    if unknown:
        parser.error(f"Métodos desconocidos: {unknown}")
    corpus_path = CORPORA[args.corpus]
    digest = require_frozen_corpus(corpus_path)
    lmax_values = args.lmax or DEFAULT_LMAX[args.corpus]
    output = args.output or os.path.join(
        config.OUTPUTS_DIR, f"inference_efficiency_{args.corpus}{'_' + args.split if args.split else ''}.json")
    progress_path = output.replace(".json", "_progress.json")
    progress = load_progress(progress_path)

    cost_model = CalibratedCost.from_calibration(args.calibration, coherence_weight_ms=args.coherence_weight)
    documents = load_corpus(corpus_path, args.split)
    plans = plan_measurements(documents, args.lmin, lmax_values, cost_model, methods)
    pending_hours = estimated_hours(plans, progress, cost_model, args.repetitions)
    print(f"{len(documents)} documentos, lmax={lmax_values}, {args.repetitions} repeticiones; "
          f"tiempo estimado de lo pendiente: {pending_hours:.1f} h", flush=True)
    if args.estimate_only:
        return

    require_local_server()
    options = default_options()
    rng = random.Random(ORDER_SEED)
    prefixes = unique_prompts(random.Random(ORDER_SEED + len(progress)))
    for _ in range(WARMUP_CALLS):
        run_inference(next(prefixes) + "La programación dinámica resuelve problemas de optimización.",
                      model=args.model, options=options)

    for index, plan in enumerate(plans, 1):
        document, prepared = plan["document"], plan["prepared"]
        for lmax in lmax_values:
            spans, reused = plan["spans"][lmax], plan["reused"][lmax]
            for repetition in range(args.repetitions):
                order = list(methods)
                rng.shuffle(order)
                for method in order:
                    key = (document["id"], lmax, method, repetition)
                    if key in progress:
                        continue
                    if method in reused:
                        source = progress[(document["id"], reused[method], method, repetition)]
                        progress[key] = {**source, "lmax": lmax, "reused_from_lmax": reused[method]}
                        save_progress(progress_path, progress)
                        continue
                    measured = run_method(segment_texts(prepared, spans[method]), prefixes, args.model, options)
                    progress[key] = {"document": document["id"], "lmax": lmax, "method": method,
                                     "repetition": repetition, "spans": [list(s) for s in spans[method]],
                                     **measured}
                    save_progress(progress_path, progress)
                    print(f"[{index}/{len(plans)}] {document['id']} lmax={lmax} rep={repetition} "
                          f"{method:<16} llamadas={measured['totals']['num_calls']:>3} "
                          f"latencia={measured['totals']['latency_ms']:>9.0f} ms", flush=True)

    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        **git_state(),
        "corpus": args.corpus,
        "corpus_sha256": digest,
        "split": args.split,
        "lmin": args.lmin,
        "lmax": list(lmax_values),
        "methods": {method: METHOD_LABELS[method] for method in methods},
        "repetitions": args.repetitions,
        "reuse_policy": "si un método produce con un lmax mayor los mismos segmentos que con uno menor, "
                        "se reutiliza la medición del menor (campo reused_from_lmax)",
        "order_seed": ORDER_SEED,
        "llm_model": args.model,
        "ollama_options": options,
        "system_prompt": config.LLM_SYSTEM_PROMPT,
        "cache_control": "prefijo único por llamada (latency_calibration.CACHE_BUSTER_TEMPLATE)",
        "calibration_path": os.path.relpath(os.path.abspath(args.calibration), config.ROOT_DIR),
        "coherence_weight_ms": args.coherence_weight,
        "summary": summarize(progress, documents, lmax_values, methods),
        "measurements": list(progress.values()),
    }
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(f"Guardado en {output}")


if __name__ == "__main__":
    main()

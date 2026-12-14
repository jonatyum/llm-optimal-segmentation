import argparse
import bisect
import json
import math
import os
import platform
import random
import statistics
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scipy.stats

from src.segmentation import config
from src.segmentation.corpus import load_corpus, prepare_document, require_frozen_corpus
from src.segmentation.cost import CalibratedCost
from src.segmentation.dp import _solve, solve_partition
from src.segmentation.preprocess import prepare_from_arrays
from src.segmentation.provenance import run_metadata

SIZES = (100, 300, 1000, 3000, 10000)
REPETITIONS = 10
SEED = 20261116
TOKEN_RANGE = (8, 45)
LMAX_VALUES = (config.LMAX, *config.LMAX_LONG)


def synthetic_instance(n, rng):
    tokens = [rng.randint(*TOKEN_RANGE) for _ in range(n)]
    sims = [rng.uniform(-0.1, 1.0) for _ in range(n - 1)]
    return prepare_from_arrays(tokens, sims)


def candidates_per_end(cumtok, lmin, lmax):
    total = 0
    for j in range(1, len(cumtok)):
        first = bisect.bisect_left(cumtok, cumtok[j] - lmax, 0, j)
        last = bisect.bisect_right(cumtok, cumtok[j] - lmin, 0, j)
        total += max(0, last - first)
    return total / (len(cumtok) - 1)


def time_core(prepared, lmin, lmax, model, repetitions):
    segment_cost = lambda start, end: model.segment_cost(prepared, start, end)
    timings = []
    for _ in range(repetitions):
        started = time.perf_counter()
        _solve(prepared.cumtok, lmin, lmax, segment_cost)
        timings.append(time.perf_counter() - started)
    return timings


def log_log_slope(sizes, seconds):
    fit = scipy.stats.linregress([math.log(n) for n in sizes], [math.log(t) for t in seconds])
    margin = scipy.stats.t.ppf(0.975, len(sizes) - 2) * fit.stderr
    return {"slope": fit.slope, "ci95": [fit.slope - margin, fit.slope + margin], "r2": fit.rvalue ** 2}


def time_real_documents(model, lmin, lmax_values):
    rows = []
    for document in load_corpus(config.CORPUS_REAL_PATH):
        started = time.perf_counter()
        prepared = prepare_document(document).prepared
        preprocessing = time.perf_counter() - started
        for lmax in lmax_values:
            started = time.perf_counter()
            solve_partition(prepared, lmin, lmax, model)
            rows.append({"document": document["id"], "num_sentences": prepared.num_sentences,
                         "total_tokens": prepared.total_tokens, "lmax": lmax,
                         "preprocessing_s": preprocessing, "dp_s": time.perf_counter() - started})
    return rows


def main():
    parser = argparse.ArgumentParser(description="Tiempo del núcleo del DP sobre instancias sintéticas")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--repetitions", type=int, default=REPETITIONS)
    parser.add_argument("--lmin", type=int, default=config.LMIN)
    parser.add_argument("--lmax", type=int, nargs="+", default=list(LMAX_VALUES))
    parser.add_argument("--calibration", default=config.LATENCY_CALIBRATION_PATH)
    parser.add_argument("--output", default=os.path.join(config.OUTPUTS_DIR, "complexity_results.json"))
    args = parser.parse_args()

    require_frozen_corpus(config.CORPUS_REAL_PATH)
    model = CalibratedCost.from_calibration(args.calibration)
    rng = random.Random(SEED)
    instances = {n: synthetic_instance(n, rng) for n in args.sizes}
    load_before = os.getloadavg()
    by_lmax = {}
    for lmax in args.lmax:
        rows = []
        for n, prepared in instances.items():
            timings = time_core(prepared, args.lmin, lmax, model, args.repetitions)
            rows.append({"n": n, "median_s": statistics.median(timings), "min_s": min(timings),
                         "max_s": max(timings), "timings_s": timings,
                         "candidates_per_end": candidates_per_end(prepared.cumtok, args.lmin, lmax)})
            print(f"lmax={lmax:>5} n={n:>6} mediana={rows[-1]['median_s']:.4f} s "
                  f"w efectiva={rows[-1]['candidates_per_end']:.1f}", flush=True)
        slope = log_log_slope([row["n"] for row in rows], [row["median_s"] for row in rows])
        by_lmax[str(lmax)] = {"rows": rows, "log_log_slope": slope}
        print(f"lmax={lmax}: pendiente log-log {slope['slope']:.3f} "
              f"[{slope['ci95'][0]:.3f}; {slope['ci95'][1]:.3f}]")
        if slope["slope"] < 1:
            print(f"ATENCIÓN: pendiente menor que 1 con lmax={lmax}; revisar la medición antes de reportarla.")
    real_documents = time_real_documents(model, args.lmin, config.LMAX_LONG)
    result = {
        **run_metadata({"sizes": args.sizes, "repetitions": args.repetitions, "lmin": args.lmin,
                        "lmax": args.lmax, "seed": SEED, "token_range": TOKEN_RANGE,
                        "similarity_range": [-0.1, 1.0]}),
        "measured": "solo dp._solve con el costo calibrado; instancias sintéticas sin texto",
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "python": platform.python_version(), "load_average_before": load_before,
                    "load_average_after": os.getloadavg()},
        "by_lmax": by_lmax,
        "real_documents": real_documents,
        "real_documents_note": "el preprocesamiento incluye división en oraciones, conteo de tokens (desde la "
                               "caché de data/token_counts.json si existe) y embeddings",
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(f"Guardado en {args.output}")


if __name__ == "__main__":
    main()

import argparse
import json
import os
import statistics
import sys
import warnings
from collections import defaultdict

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import scipy.stats

from src.segmentation import config
from src.segmentation.corpus import corpus_sha256, load_corpus, prepare_document, require_frozen_corpus
from src.segmentation.cost import CalibratedCost, QuadraticCost
from src.segmentation.provenance import run_metadata

from run_benchmark import CORPORA

R2_CRITERION = 0.7
PREDICTED_TIE_SHARE = 0.01
DEFAULT_EFFICIENCY = tuple(os.path.join(config.OUTPUTS_DIR, f"inference_efficiency_{name}.json")
                           for name in ("long_eval", "real", "control"))


def direct_fit(predicted, measured):
    predicted, measured = np.asarray(predicted, dtype=float), np.asarray(measured, dtype=float)
    residuals = measured - predicted
    total = np.sum((measured - measured.mean()) ** 2)
    return {"r2": float(1 - np.sum(residuals ** 2) / total) if total > 0 else None,
            "mae_ms": float(np.mean(np.abs(residuals))),
            "mape": float(np.mean(np.abs(residuals) / measured)),
            "mean_bias_ms": float(np.mean(residuals))}


def linear_fit(predictor, measured):
    fit = scipy.stats.linregress(np.asarray(predictor, dtype=float), np.asarray(measured, dtype=float))
    return {"slope": float(fit.slope), "intercept": float(fit.intercept), "r2": float(fit.rvalue ** 2),
            "p_value": float(fit.pvalue)}


def call_records(efficiency, cost_model, quadratic_model):
    documents = {document["id"]: document for document in load_corpus(CORPORA[efficiency["corpus"]],
                                                                        efficiency["split"])}
    prepared = {}
    records = []
    for row in efficiency["measurements"]:
        if "reused_from_lmax" in row:
            continue
        if row["document"] not in prepared:
            prepared[row["document"]] = prepare_document(documents[row["document"]]).prepared
        text = prepared[row["document"]]
        for (start, end), call in zip(row["spans"], row["calls"]):
            tokens = text.span_tokens(start, end)
            records.append({"document": row["document"], "lmax": row["lmax"], "method": row["method"],
                            "repetition": row["repetition"], "tokens": tokens,
                            "predicted_ms": cost_model.predicted_latency_ms([tokens]),
                            "quadratic_cost": quadratic_model.segment_cost(text, start, end),
                            "tokens_squared": tokens * tokens, "latency_ms": call["latency_ms"]})
    return records


def method_totals(records):
    by_repetition = defaultdict(lambda: {"predicted_ms": 0.0, "quadratic_cost": 0.0, "latency_ms": 0.0})
    for record in records:
        key = (record["document"], record["lmax"], record["method"], record["repetition"])
        for field in ("predicted_ms", "quadratic_cost", "latency_ms"):
            by_repetition[key][field] += record[field]
    grouped = defaultdict(list)
    for (document, lmax, method, _), totals in by_repetition.items():
        grouped[(document, lmax, method)].append(totals)
    return [{"document": document, "lmax": lmax, "method": method,
             "predicted_ms": rows[0]["predicted_ms"], "quadratic_cost": rows[0]["quadratic_cost"],
             "latency_ms": statistics.median(row["latency_ms"] for row in rows), "repetitions": len(rows)}
            for (document, lmax, method), rows in grouped.items()]


def rank_agreement(totals, predictor):
    groups = defaultdict(list)
    for row in totals:
        groups[(row["document"], row["lmax"])].append(row)
    taus, same_best = [], 0
    for rows in groups.values():
        if len(rows) < 2:
            continue
        tau = scipy.stats.kendalltau([row[predictor] for row in rows], [row["latency_ms"] for row in rows]).statistic
        if not np.isnan(tau):
            taus.append(float(tau))
        lowest = min(row[predictor] for row in rows)
        predicted_fastest = {row["method"] for row in rows if row[predictor] <= lowest * (1 + PREDICTED_TIE_SHARE)}
        same_best += min(rows, key=lambda row: row["latency_ms"])["method"] in predicted_fastest
    return {"groups": len(groups), "mean_kendall_tau": statistics.mean(taus) if taus else None,
            "same_fastest_method_share": same_best / len(groups) if groups else None}


def validate(records):
    totals = method_totals(records)
    predicted = [r["predicted_ms"] for r in records]
    latency = [r["latency_ms"] for r in records]
    return {
        "calls": len(records),
        "per_call": {
            "calibrated_direct": direct_fit(predicted, latency),
            "calibrated_linear": linear_fit(predicted, latency),
            "quadratic_linear": linear_fit([r["quadratic_cost"] for r in records], latency),
            "tokens_squared_linear": linear_fit([r["tokens_squared"] for r in records], latency),
        },
        "per_document_and_method": {
            "groups": len(totals),
            "calibrated_direct": direct_fit([r["predicted_ms"] for r in totals], [r["latency_ms"] for r in totals]),
            "quadratic_linear": linear_fit([r["quadratic_cost"] for r in totals], [r["latency_ms"] for r in totals]),
        },
        "method_order": {"calibrated": rank_agreement(totals, "predicted_ms"),
                         "quadratic": rank_agreement(totals, "quadratic_cost")},
    }


def main():
    parser = argparse.ArgumentParser(description="Valida el modelo de costo contra la latencia medida por método")
    parser.add_argument("--efficiency", nargs="+", default=list(DEFAULT_EFFICIENCY))
    parser.add_argument("--calibration", default=config.LATENCY_CALIBRATION_PATH)
    parser.add_argument("--output", default=os.path.join(config.OUTPUTS_DIR, "cost_model_validation.json"))
    args = parser.parse_args()

    with open(args.calibration, encoding="utf-8") as handle:
        calibration_corpus = json.load(handle)["design"]["corpus"]
    cost_model = CalibratedCost.from_calibration(args.calibration)
    quadratic_model = QuadraticCost()
    results = {}
    all_records = []
    for path in args.efficiency:
        if not os.path.exists(path):
            print(f"Falta {path}: se omite (requiere TASK-0703).")
            continue
        with open(path, encoding="utf-8") as handle:
            efficiency = json.load(handle)
        corpus_path = CORPORA[efficiency["corpus"]]
        if require_frozen_corpus(corpus_path) != efficiency["corpus_sha256"]:
            raise ValueError(f"{path} se midió sobre otra versión del corpus.")
        records = call_records(efficiency, cost_model, quadratic_model)
        all_records.extend(records)
        name = os.path.splitext(os.path.basename(path))[0]
        results[name] = {"source": os.path.relpath(os.path.abspath(path), config.ROOT_DIR),
                         "source_sha256": corpus_sha256(path),
                         "overlaps_calibration_corpus": os.path.relpath(corpus_path, config.ROOT_DIR) == calibration_corpus,
                         **validate(records)}
        fit = results[name]["per_call"]["calibrated_direct"]
        print(f"{name}: {len(records)} llamadas, R² directo {fit['r2']:.3f}, EAM {fit['mae_ms']:.0f} ms; "
              f"R² t² {results[name]['per_call']['quadratic_linear']['r2']:.3f}")
    if not results:
        print("No hay mediciones por método; no se escribe ningún resultado.")
        sys.exit(1)
    pooled = validate(all_records)
    meets = pooled["per_call"]["calibrated_direct"]["r2"] >= R2_CRITERION
    if not meets:
        print(f"ATENCIÓN: R² directo {pooled['per_call']['calibrated_direct']['r2']:.3f} < {R2_CRITERION}. "
              "Detener, registrar e informar antes de escribir resultados (TASK-0704).")
    result = {
        **run_metadata({"r2_criterion": R2_CRITERION, "predicted_tie_share": PREDICTED_TIE_SHARE}),
        "calibration_path": os.path.relpath(os.path.abspath(args.calibration), config.ROOT_DIR),
        "calibration_corpus": calibration_corpus,
        "cost_model": {"fixed_ms": cost_model.fixed_ms, "per_token_ms": cost_model.per_token_ms,
                       "per_token_squared_ms": cost_model.per_token_squared_ms},
        "quadratic_model": {"coherence_lambda": quadratic_model.coherence_lambda,
                            "fixed_cost": quadratic_model.fixed_cost},
        "criterion_met": meets,
        "pooled": pooled,
        "by_source": results,
        "records": all_records,
    }
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(f"Guardado en {args.output}")


if __name__ == "__main__":
    main()

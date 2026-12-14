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
from src.segmentation.methods import BASELINE, DP_CALIBRATED, DP_NO_COHERENCE, segment_all
from src.segmentation.metrics import boundary_cuts
from src.segmentation.provenance import run_metadata
from src.segmentation.segmentation_metrics import boundaries_from_cuts, pk

ABLATION_METHODS = (DP_CALIBRATED, DP_NO_COHERENCE, BASELINE)
ALTERNATIVE_TOKENIZER = "gpt-4o"


def segment_with(prepared, section_cuts, lmax, cost_model):
    spans_by_method = segment_all(prepared, config.LMIN, lmax, cost_model, methods=ABLATION_METHODS)
    reference = boundaries_from_cuts(section_cuts, prepared.num_sentences)
    result = {}
    for method, spans in spans_by_method.items():
        cuts = boundary_cuts(spans)
        result[method] = {"num_calls": len(spans), "cuts": cuts,
                          "pk": pk(reference, boundaries_from_cuts(cuts, prepared.num_sentences))}
    return result


def compare_document(document, cost_model):
    reference = prepare_document(document)
    alternative = prepare_document(document, model=ALTERNATIVE_TOKENIZER)
    row = {"id": document["id"], "tokens": reference.prepared.total_tokens,
           "tokens_alternative": alternative.prepared.total_tokens, "by_lmax": {}}
    for lmax in config.LMAX_LONG:
        base = segment_with(reference.prepared, reference.section_cuts, lmax, cost_model)
        other = segment_with(alternative.prepared, alternative.section_cuts, lmax, cost_model)
        row["by_lmax"][str(lmax)] = {
            method: {"num_calls": base[method]["num_calls"], "num_calls_alternative": other[method]["num_calls"],
                     "pk": base[method]["pk"], "pk_alternative": other[method]["pk"],
                     "same_cuts": base[method]["cuts"] == other[method]["cuts"]}
            for method in ABLATION_METHODS}
    return row


def summarize(rows):
    summary = {"token_ratio": statistics.mean(row["tokens_alternative"] / row["tokens"] for row in rows)}
    for lmax in config.LMAX_LONG:
        summary[str(lmax)] = {}
        for method in ABLATION_METHODS:
            entries = [row["by_lmax"][str(lmax)][method] for row in rows]
            summary[str(lmax)][method] = {
                field: statistics.mean(entry[field] for entry in entries)
                for field in ("num_calls", "num_calls_alternative", "pk", "pk_alternative")}
            summary[str(lmax)][method]["documents_with_same_cuts"] = sum(entry["same_cuts"] for entry in entries)
        calibrated = [row["by_lmax"][str(lmax)][DP_CALIBRATED] for row in rows]
        no_coherence = [row["by_lmax"][str(lmax)][DP_NO_COHERENCE] for row in rows]
        summary[str(lmax)]["coherence_gain"] = statistics.mean(
            b["pk"] - a["pk"] for a, b in zip(calibrated, no_coherence))
        summary[str(lmax)]["coherence_gain_alternative"] = statistics.mean(
            b["pk_alternative"] - a["pk_alternative"] for a, b in zip(calibrated, no_coherence))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Ablación del tokenizador sobre B-evaluación (descriptiva)")
    parser.add_argument("--output", default=os.path.join(config.OUTPUTS_DIR, "tokenizer_ablation.json"))
    args = parser.parse_args()

    digest = require_frozen_corpus(config.CORPUS_LONG_PATH)
    cost_model = CalibratedCost.from_calibration(config.LATENCY_CALIBRATION_PATH,
                                                 coherence_weight_ms=config.COHERENCE_WEIGHT_MS)
    rows = []
    for document in load_corpus(config.CORPUS_LONG_PATH, "eval"):
        rows.append(compare_document(document, cost_model))
        print(f"{document['id']:<22} tokens {rows[-1]['tokens']} frente a {rows[-1]['tokens_alternative']}",
              flush=True)
    summary = summarize(rows)
    print(f"Razón media de tokens {ALTERNATIVE_TOKENIZER}/{config.TOKENIZER_MODEL}: {summary['token_ratio']:.3f}")
    for lmax in config.LMAX_LONG:
        entry = summary[str(lmax)]
        print(f"lmax {lmax}: " + "  ".join(
            f"{method} llamadas {entry[method]['num_calls']:.2f}→{entry[method]['num_calls_alternative']:.2f} "
            f"Pk {entry[method]['pk']:.3f}→{entry[method]['pk_alternative']:.3f} "
            f"cortes iguales {entry[method]['documents_with_same_cuts']}/{len(rows)}"
            for method in ABLATION_METHODS)
            + f"  mejora por coherencia {entry['coherence_gain']:.3f}→{entry['coherence_gain_alternative']:.3f}")
    result = {
        **run_metadata({"tokenizer": config.TOKENIZER_MODEL, "alternative_tokenizer": ALTERNATIVE_TOKENIZER,
                        "lmax": list(config.LMAX_LONG), "lmin": config.LMIN,
                        "coherence_weight_ms": config.COHERENCE_WEIGHT_MS,
                        "note": "el modelo de costo está calibrado en tokens de Gemma; con el tokenizador "
                                "alternativo solo se comparan llamadas y cortes, no latencia"}),
        "corpus_sha256": digest,
        "summary": summary,
        "documents": rows,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(f"Guardado en {args.output}")


if __name__ == "__main__":
    main()

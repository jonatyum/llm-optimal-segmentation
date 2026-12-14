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
from src.segmentation.corpus import corpus_sha256, load_corpus, prepare_document, require_frozen_corpus
from src.segmentation.methods import BASELINE, DP_CALIBRATED, DP_NO_COHERENCE
from src.segmentation.provenance import run_metadata

CASE_METHODS = (DP_CALIBRATED, DP_NO_COHERENCE, BASELINE)
CASE_LMAX = "2000"
SELECTION_RULE = ("diferencia de Pk (DP calibrado menos DP sin coherencia) promediada sobre los tres lmax: "
                  "el documento con mayor mejora, el de la mediana y el de mayor empeoramiento; se describen "
                  "con lmax = 2000, el valor central")


def pk_delta(record, lmax):
    methods = record["by_lmax"][lmax]
    return methods[DP_CALIBRATED]["boundaries"]["pk"] - methods[DP_NO_COHERENCE]["boundaries"]["pk"]


def boundary_auc(block_sims, section_cuts):
    boundaries = [block_sims[cut - 1] for cut in section_cuts]
    interior = [similarity for gap, similarity in enumerate(block_sims, 1) if gap not in set(section_cuts)]
    if not boundaries or not interior:
        return None
    wins = sum((b < i) + 0.5 * (b == i) for b in boundaries for i in interior)
    return wins / (len(boundaries) * len(interior))


def describe_cuts(cuts, section_cuts, block_sims):
    return [{"cut": cut, "block_similarity": block_sims[cut - 1],
             "distance_to_section_boundary": min(abs(cut - boundary) for boundary in section_cuts)}
            for cut in cuts]


def describe_method(record, lmax, method, block_sims):
    description = record["by_lmax"][lmax][method]
    return {"num_calls": description["num_calls"], "pk": description["boundaries"]["pk"],
            "window_diff": description["boundaries"]["window_diff"],
            "cuts": describe_cuts(description["cuts"], record["section_cuts"], block_sims)}


def diagnose(record, prepared):
    block_sims = prepared.block_sims
    section_similarities = [block_sims[cut - 1] for cut in record["section_cuts"]]
    by_lmax = {}
    for lmax in record["by_lmax"]:
        cuts = record["by_lmax"][lmax][DP_CALIBRATED]["cuts"]
        reference_cuts = record["by_lmax"][lmax][DP_NO_COHERENCE]["cuts"]
        by_lmax[lmax] = {
            "pk_delta": pk_delta(record, lmax),
            "num_calls": len(cuts) + 1,
            "num_sections": len(record["section_cuts"]) + 1,
            "cuts_on_section_boundaries": sum(cut in record["section_cuts"] for cut in cuts),
            "cuts_on_section_boundaries_without_coherence": sum(cut in record["section_cuts"]
                                                                for cut in reference_cuts),
            "mean_cut_block_similarity": statistics.mean(block_sims[cut - 1] for cut in cuts) if cuts else None,
        }
    return {
        "id": record["id"],
        "mean_pk_delta": statistics.mean(entry["pk_delta"] for entry in by_lmax.values()),
        "section_boundary_auc": boundary_auc(block_sims, record["section_cuts"]),
        "mean_section_boundary_similarity": statistics.mean(section_similarities),
        "mean_block_similarity": statistics.mean(block_sims),
        "by_lmax": by_lmax,
    }


def main():
    parser = argparse.ArgumentParser(description="Estudios de caso y análisis de fallos sobre B-evaluación")
    parser.add_argument("--benchmark", default=os.path.join(config.OUTPUTS_DIR, "benchmark_long_eval.json"))
    parser.add_argument("--output", default=os.path.join(config.OUTPUTS_DIR, "case_studies.json"))
    args = parser.parse_args()

    with open(args.benchmark, encoding="utf-8") as handle:
        benchmark = json.load(handle)
    digest = require_frozen_corpus(config.CORPUS_LONG_PATH)
    if benchmark["corpus_sha256"] != digest:
        raise ValueError(f"{args.benchmark} se generó con otro corpus ({benchmark['corpus_sha256']}).")
    documents = {document["id"]: document for document in load_corpus(config.CORPUS_LONG_PATH, benchmark["split"])}
    prepared = {record["id"]: prepare_document(documents[record["id"]]).prepared for record in benchmark["documents"]}

    diagnostics = sorted((diagnose(record, prepared[record["id"]]) for record in benchmark["documents"]),
                         key=lambda row: row["mean_pk_delta"])
    selected = {"mayor_mejora": diagnostics[0], "mediana": diagnostics[len(diagnostics) // 2],
                "mayor_empeoramiento": diagnostics[-1]}
    records = {record["id"]: record for record in benchmark["documents"]}
    cases = {}
    for label, row in selected.items():
        record = records[row["id"]]
        block_sims = prepared[row["id"]].block_sims
        cases[label] = {
            "id": row["id"],
            "title": documents[row["id"]]["title"],
            "lmax": int(CASE_LMAX),
            "section_cuts": record["section_cuts"],
            "methods": {method: describe_method(record, CASE_LMAX, method, block_sims) for method in CASE_METHODS},
            "diagnosis": row,
        }
    worse = [row for row in diagnostics if row["mean_pk_delta"] > 1e-9]
    ties = [row for row in diagnostics if abs(row["mean_pk_delta"]) <= 1e-9]
    for row in diagnostics:
        print(f"{row['id']:<22} ΔPk medio {row['mean_pk_delta']:+.3f}  AUC fronteras "
              f"{row['section_boundary_auc']:.3f}  " + "  ".join(
                  f"lmax {lmax}: {entry['cuts_on_section_boundaries']}/{entry['num_calls'] - 1} cortes en frontera "
                  f"(sin coherencia {entry['cuts_on_section_boundaries_without_coherence']})"
                  for lmax, entry in row["by_lmax"].items()))
    result = {
        **run_metadata({"benchmark": os.path.relpath(os.path.abspath(args.benchmark), config.ROOT_DIR),
                        "case_lmax": int(CASE_LMAX)}),
        "corpus_sha256": digest,
        "benchmark_sha256": corpus_sha256(args.benchmark),
        "selection_rule": SELECTION_RULE,
        "cases": cases,
        "failure_analysis": {
            "documents_worse_with_coherence": [row["id"] for row in worse],
            "documents_tied": [row["id"] for row in ties],
            "mean_auc_worse": statistics.mean(row["section_boundary_auc"] for row in worse) if worse else None,
            "mean_auc_rest": statistics.mean(row["section_boundary_auc"] for row in diagnostics
                                             if row not in worse),
            "diagnostics": diagnostics,
        },
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(f"Guardado en {args.output}")


if __name__ == "__main__":
    main()

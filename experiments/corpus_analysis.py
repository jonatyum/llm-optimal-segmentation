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
from src.segmentation.provenance import run_metadata

from run_benchmark import CORPORA


def mean_or_none(values):
    return statistics.mean(values) if values else None


def coefficient_of_variation(values):
    if len(values) < 2 or statistics.mean(values) == 0:
        return None
    return statistics.stdev(values) / statistics.mean(values)


def describe_document(document):
    prepared_document = prepare_document(document)
    prepared = prepared_document.prepared
    words = len(document["text"].split())
    return {
        "id": document["id"],
        "domain": document.get("domain"),
        "split": document.get("split"),
        "num_sentences": prepared.num_sentences,
        "tokens": prepared.total_tokens,
        "words": words,
        "tokens_per_word": prepared.total_tokens / words,
        "mean_sentence_tokens": prepared.total_tokens / prepared.num_sentences,
        "max_sentence_tokens": max(prepared.token_lens),
        "mean_adjacent_similarity": mean_or_none(prepared.sims),
        "mean_block_similarity": mean_or_none(prepared.block_sims),
        "num_sections": len(prepared_document.section_cuts) + 1 if "sections" in document else None,
    }


def summarize(rows):
    tokens = [row["tokens"] for row in rows]
    coherence = [row["mean_adjacent_similarity"] for row in rows if row["mean_adjacent_similarity"] is not None]
    domains = sorted({row["domain"] for row in rows if row["domain"]})
    by_domain = {}
    for domain in domains:
        values = [row["mean_adjacent_similarity"] for row in rows if row["domain"] == domain]
        by_domain[domain] = {"documents": len(values), "mean_adjacent_similarity": mean_or_none(values)}
    return {
        "documents": len(rows),
        "tokens_total": sum(tokens),
        "tokens_mean": statistics.mean(tokens),
        "tokens_min": min(tokens),
        "tokens_max": max(tokens),
        "sentences_total": sum(row["num_sentences"] for row in rows),
        "tokens_per_word": sum(tokens) / sum(row["words"] for row in rows),
        "num_domains": len(domains),
        "mean_adjacent_similarity": mean_or_none(coherence),
        "adjacent_similarity_cv_between_documents": coefficient_of_variation(coherence),
        "by_domain": by_domain,
    }


def main():
    parser = argparse.ArgumentParser(description="Caracterización de los corpus con las herramientas vigentes")
    parser.add_argument("--corpus", nargs="+", choices=sorted(CORPORA), default=sorted(CORPORA))
    parser.add_argument("--output", default=os.path.join(config.OUTPUTS_DIR, "corpus_analysis.json"))
    args = parser.parse_args()

    corpora = {}
    for name in args.corpus:
        digest = require_frozen_corpus(CORPORA[name])
        rows = [describe_document(document) for document in load_corpus(CORPORA[name])]
        corpora[name] = {"path": os.path.relpath(CORPORA[name], config.ROOT_DIR), "sha256": digest,
                         "summary": summarize(rows), "documents": rows}
        summary = corpora[name]["summary"]
        print(f"{name}: {summary['documents']} documentos, tokens {summary['tokens_min']}–{summary['tokens_max']} "
              f"(media {summary['tokens_mean']:.0f}), {summary['num_domains']} dominios, "
              f"tokens por palabra {summary['tokens_per_word']:.2f}, similitud media "
              f"{summary['mean_adjacent_similarity']:.3f}")
    result = {
        **run_metadata({"tokenizer": config.TOKENIZER_MODEL, "spacy_model": config.SPACY_MODEL,
                        "embedding_model": config.EMBEDDING_MODEL,
                        "embedding_model_revision": config.EMBEDDING_MODEL_REVISION,
                        "coherence_block_size": config.COHERENCE_BLOCK_SIZE}),
        "corpora": corpora,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(f"Guardado en {args.output}")


if __name__ == "__main__":
    main()

import argparse
import hashlib
import json
import os
import random
import re
import sys
from datetime import datetime, timezone

import ollama

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
DEFAULT_OUTLINE = os.path.join(DATA_DIR, "corpus_long_outline.json")
DEFAULT_CORPUS = os.path.join(DATA_DIR, "corpus_long.json")
DEFAULT_METADATA = os.path.join(DATA_DIR, "corpus_long_generation.json")
DEFAULT_CACHE = os.path.join(DATA_DIR, "corpus_long_cache.jsonl")

MODEL = "gemma2:2b"
SEED = 20261114
TEMPERATURE = 0.7
NUM_CTX = 2048
NUM_PREDICT = 420
MAX_ATTEMPTS = 5
RETRY_SEED_STEP = 100000
WORD_RANGES = [(70, 100), (110, 150), (150, 190)]
MIN_WORDS = 50
MAX_WORDS = 260
FORBIDDEN_MARKS = ("*", "#", "\n-", "\n1.", "•")
SYSTEM_PROMPT = (
    "Eres un redactor de textos divulgativos en español. Escribe un único párrafo "
    "expositivo, en prosa continua, sin títulos, sin listas, sin negritas y sin "
    "dirigirte al lector. Alterna oraciones breves con oraciones largas. No menciones "
    "la sección ni el documento."
)
PROMPT_TEMPLATE = (
    "Tema del documento: {title}.\nSección: {section}.\n"
    "Desarrolla en un párrafo de entre {low} y {high} palabras esta idea: {point}."
)


def parse_script(path):
    documents = []
    with open(path, encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if line.startswith("# "):
                doc_id, title, domain, group = [part.strip() for part in line[2:].split("|")]
                documents.append({"id": doc_id, "title": title, "domain": domain,
                                  "length_group": group, "sections": []})
            elif line.startswith("## "):
                documents[-1]["sections"].append({"title": line[3:].strip(), "points": []})
            elif line.startswith("- "):
                documents[-1]["sections"][-1]["points"].append(line[2:].strip())
    return documents


def assign_splits(documents):
    rng = random.Random(SEED)
    groups = sorted({doc["length_group"] for doc in documents})
    dev_ids = set()
    for group in groups:
        ids = sorted(doc["id"] for doc in documents if doc["length_group"] == group)
        dev_ids.add(rng.choice(ids))
    for doc in documents:
        doc["split"] = "dev" if doc["id"] in dev_ids else "eval"


def clean(text):
    return re.sub(r"\s+", " ", text).strip()


def is_valid(raw, text, done_reason):
    words = len(text.split())
    if done_reason != "stop":
        return False
    if not MIN_WORDS <= words <= MAX_WORDS:
        return False
    if any(mark in raw for mark in FORBIDDEN_MARKS):
        return False
    return text.endswith((".", "»", '"'))


def load_cache(path):
    cache = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                cache[record["key"]] = record
    return cache


def generate_paragraph(title, section, point, index, rng):
    low, high = rng.choice(WORD_RANGES)
    prompt = PROMPT_TEMPLATE.format(title=title, section=section, low=low, high=high, point=point)
    rejected = []
    for attempt in range(MAX_ATTEMPTS):
        seed = SEED + index + attempt * RETRY_SEED_STEP
        response = ollama.generate(
            model=MODEL, system=SYSTEM_PROMPT, prompt=prompt,
            options={"temperature": TEMPERATURE, "seed": seed,
                     "num_predict": NUM_PREDICT, "num_ctx": NUM_CTX},
        )
        text = clean(response.response)
        if is_valid(response.response, text, response.done_reason):
            return {"text": text, "gemma_tokens": response.eval_count, "seed": seed,
                    "attempts": attempt + 1, "target_words": [low, high],
                    "prompt": prompt, "rejected": rejected}
        rejected.append({"seed": seed, "words": len(text.split()),
                         "done_reason": response.done_reason})
    raise RuntimeError(f"Sin párrafo válido tras {MAX_ATTEMPTS} intentos: {point}")


def build_document(doc, cache, cache_handle, counter):
    rng = random.Random(f"{SEED}-{doc['id']}")
    sections = []
    paragraphs = []
    section_start_paragraphs = []
    for section in doc["sections"]:
        section_start_paragraphs.append(len(paragraphs))
        items = []
        for point in section["points"]:
            index = counter[0]
            counter[0] += 1
            key = f"{doc['id']}|{section['title']}|{point}"
            target_rng_state = rng.random()
            if key not in cache:
                record = generate_paragraph(doc["title"], section["title"], point, index,
                                            random.Random(f"{SEED}-{key}-{target_rng_state}"))
                record["key"] = key
                cache[key] = record
                cache_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                cache_handle.flush()
            record = cache[key]
            items.append({"point": point, "text": record["text"],
                          "gemma_tokens": record["gemma_tokens"], "seed": record["seed"],
                          "attempts": record["attempts"]})
            paragraphs.append(record["text"])
        sections.append({"title": section["title"], "paragraphs": items,
                         "gemma_tokens": sum(item["gemma_tokens"] for item in items)})
        print(f"{doc['id']:<24} {section['title'][:40]:<40} "
              f"{sections[-1]['gemma_tokens']:>6} tokens", flush=True)
    text = "\n\n".join(paragraphs)
    offsets = []
    position = 0
    for paragraph in paragraphs:
        offsets.append(position)
        position += len(paragraph) + 2
    return {
        "id": doc["id"], "title": doc["title"], "domain": doc["domain"],
        "length_group": doc["length_group"], "split": doc["split"],
        "gemma_tokens": sum(section["gemma_tokens"] for section in sections),
        "words": len(text.split()),
        "num_sections": len(sections), "num_paragraphs": len(paragraphs),
        "section_start_paragraphs": section_start_paragraphs,
        "section_start_chars": [offsets[i] for i in section_start_paragraphs],
        "sections": sections, "text": text,
    }


def sha256_of(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", help="Guion de texto con documentos, secciones e ideas")
    parser.add_argument("--outline", default=DEFAULT_OUTLINE)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    parser.add_argument("--metadata", default=DEFAULT_METADATA)
    parser.add_argument("--cache", default=DEFAULT_CACHE)
    args = parser.parse_args()

    if args.script:
        documents = parse_script(args.script)
        assign_splits(documents)
        with open(args.outline, "w", encoding="utf-8") as handle:
            json.dump({"seed": SEED, "documents": documents}, handle, ensure_ascii=False, indent=1)
    with open(args.outline, encoding="utf-8") as handle:
        documents = json.load(handle)["documents"]

    cache = load_cache(args.cache)
    counter = [0]
    corpus = []
    with open(args.cache, "a", encoding="utf-8") as cache_handle:
        for doc in documents:
            corpus.append(build_document(doc, cache, cache_handle, counter))

    with open(args.corpus, "w", encoding="utf-8") as handle:
        json.dump(corpus, handle, ensure_ascii=False, indent=1)

    used = [cache[f"{doc['id']}|{section['title']}|{point}"]
            for doc in documents for section in doc["sections"] for point in section["points"]]
    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "model_details": ollama.show(MODEL).details.model_dump(),
        "seed": SEED, "temperature": TEMPERATURE, "num_ctx": NUM_CTX,
        "num_predict": NUM_PREDICT, "max_attempts": MAX_ATTEMPTS,
        "word_ranges": WORD_RANGES, "min_words": MIN_WORDS, "max_words": MAX_WORDS,
        "system_prompt": SYSTEM_PROMPT, "prompt_template": PROMPT_TEMPLATE,
        "outline_sha256": sha256_of(args.outline),
        "corpus_sha256": sha256_of(args.corpus),
        "paragraphs": len(used),
        "paragraphs_with_retries": sum(1 for record in used if record["attempts"] > 1),
        "rejected_generations": sum(len(record["rejected"]) for record in used),
        "documents": [{key: doc[key] for key in ("id", "length_group", "split", "gemma_tokens",
                                                 "words", "num_sections", "num_paragraphs")}
                      for doc in corpus],
    }
    with open(args.metadata, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=1)
    print(json.dumps(metadata["documents"], ensure_ascii=False, indent=1))
    print("corpus_sha256", metadata["corpus_sha256"])


if __name__ == "__main__":
    sys.exit(main())

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.segmentation import config
from src.segmentation.tokenizer import count_tokens_batch

API_URL = "https://es.wikipedia.org/w/api.php"
USER_AGENT = "llm-optimal-segmentation/1.0 (corpus de investigacion)"
LICENSE = "CC BY-SA 4.0"
ARTICLES = (
    ("tiahuanaco", "Tiahuanaco", "Historia y arqueología"),
    ("sistema_inmunitario", "Sistema inmunitario", "Biología"),
    ("inteligencia_artificial", "Inteligencia artificial", "Tecnología"),
)
EXCLUDED_SECTIONS = {"véase también", "referencias", "notas", "bibliografía", "enlaces externos",
                     "fuentes", "lecturas adicionales", "notas y referencias", "galería"}
MIN_PARAGRAPH_WORDS = 15
MAX_TOKENS = 15000
LENGTH_GROUPS = (("5k", 4300, 6500), ("8k", 6500, 10000), ("12k", 10000, MAX_TOKENS))
SECTION_HEADING = re.compile(r"^==\s*([^=].*?)\s*==$")
ANY_HEADING = re.compile(r"^=+\s*.*?\s*=+$")


def fetch_article(title):
    query = urllib.parse.urlencode({
        "action": "query", "prop": "extracts|revisions", "explaintext": 1, "rvprop": "ids|timestamp",
        "format": "json", "formatversion": 2, "titles": title,
    })
    request = urllib.request.Request(f"{API_URL}?{query}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        page = json.load(response)["query"]["pages"][0]
    revision = page["revisions"][0]
    return page["title"], page["extract"], revision["revid"], revision["timestamp"]


def parse_sections(extract):
    sections = [{"title": "Introducción", "paragraphs": []}]
    for raw in extract.split("\n"):
        line = raw.strip()
        if not line:
            continue
        heading = SECTION_HEADING.match(line)
        if heading:
            sections.append({"title": heading.group(1), "paragraphs": []})
            continue
        if ANY_HEADING.match(line):
            continue
        if len(line.split()) >= MIN_PARAGRAPH_WORDS:
            sections[-1]["paragraphs"].append({"text": line})
    return [section for section in sections
            if section["paragraphs"] and section["title"].lower() not in EXCLUDED_SECTIONS]


def limit_tokens(sections):
    kept, total, truncated = [], 0, False
    for section in sections:
        tokens = sum(count_tokens_batch([p["text"] for p in section["paragraphs"]]))
        if total + tokens > MAX_TOKENS:
            truncated = True
            break
        section["gemma_tokens"] = tokens
        kept.append(section)
        total += tokens
    return kept, total, truncated


def length_group(tokens):
    for name, low, high in LENGTH_GROUPS:
        if low <= tokens <= high:
            return name
    return None


def build_document(doc_id, title, domain):
    page_title, extract, revid, timestamp = fetch_article(title)
    sections, tokens, truncated = limit_tokens(parse_sections(extract))
    paragraphs = [p["text"] for s in sections for p in s["paragraphs"]]
    starts, count = [], 0
    for section in sections:
        starts.append(count)
        count += len(section["paragraphs"])
    return {
        "id": doc_id,
        "title": page_title,
        "domain": domain,
        "length_group": length_group(tokens),
        "split": "real",
        "gemma_tokens": tokens,
        "words": sum(len(p.split()) for p in paragraphs),
        "num_sections": len(sections),
        "num_paragraphs": len(paragraphs),
        "section_start_paragraphs": starts,
        "sections": sections,
        "text": "\n\n".join(paragraphs),
        "source": {
            "url": f"https://es.wikipedia.org/w/index.php?oldid={revid}",
            "revision_id": revid,
            "revision_timestamp": timestamp,
            "license": LICENSE,
            "truncated_at_section": truncated,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=config.CORPUS_REAL_PATH)
    args = parser.parse_args()
    documents = [build_document(*article) for article in ARTICLES]
    for document in documents:
        if document["length_group"] is None or document["gemma_tokens"] <= config.LLM_NUM_CTX:
            raise ValueError(f"{document['id']} queda fuera de los rangos: {document['gemma_tokens']} tokens.")
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(documents, handle, ensure_ascii=False, indent=2)
    with open(args.output, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    for document in documents:
        print(f"{document['id']:<26} {document['length_group']:<4} tokens={document['gemma_tokens']:>6} "
              f"secciones={document['num_sections']:>2} párrafos={document['num_paragraphs']:>3} "
              f"revisión={document['source']['revision_id']} truncado={document['source']['truncated_at_section']}")
    print(f"{datetime.now(timezone.utc).isoformat()} SHA-256 {digest}\nGuardado en {args.output}")


if __name__ == "__main__":
    main()

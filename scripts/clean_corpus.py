import json
import lzma
import re
from collections import Counter, defaultdict
from itertools import chain
from multiprocessing import Pool
from pathlib import Path

from tqdm import tqdm

from normalize import normalize

ROOT = Path("data/corpus")
CC100_MAX_BYTES = 750_000_000
URDU_LETTER = re.compile(r"[\u0621-\u063a\u0641-\u064a\u0671-\u06d3\u06fa-\u06ff]")
MARKUP_RESIDUE = re.compile(r"\{\{|\}\}|\[\[|\]\]|^\||\|\||<[a-z/]")
LATIN_LETTER = re.compile(r"[A-Za-z]")
URDU_ONLY_LETTER = re.compile(r"[\u0679\u0688\u0691\u06ba\u06d2]")
MIN_URDU_LINE_SHARE = 0.5
MIN_LETTER_SHARE = 0.6
MIN_URDU_ONLY_SHARE = 0.01
MIN_WORDS = 30


def read_jsonl(path, source):
    with open(path, encoding="utf-8") as source_file:
        for line in source_file:
            yield source, json.loads(line)["text"]


def read_cc100(path):
    size, doc = 0, []
    for line in lzma.open(path, "rt", encoding="utf-8"):
        size += len(line.encode())
        if line.strip():
            doc.append(line)
        elif doc:
            yield "cc100", "".join(doc)
            doc = []
        if size >= CC100_MAX_BYTES:
            break


def keep_line(line):
    if MARKUP_RESIDUE.search(line):
        return False
    urdu = len(URDU_LETTER.findall(line))
    letters = urdu + len(LATIN_LETTER.findall(line))
    compact = len(line.replace(" ", ""))
    return urdu >= 3 and urdu / letters >= MIN_URDU_LINE_SHARE and letters / compact >= MIN_LETTER_SHARE


def is_urdu_doc(text):
    urdu = len(URDU_LETTER.findall(text))
    return urdu > 0 and len(URDU_ONLY_LETTER.findall(text)) / urdu >= MIN_URDU_ONLY_SHARE


def clean(item):
    source, raw = item
    text = normalize(raw)
    lines = [line.strip() for line in text.split("\n")]
    filtered = "\n".join(line for line in lines if keep_line(line))
    doc = "\n".join(dict.fromkeys(filtered.split("\n")))
    sizes = {
        "raw": len(raw.encode()),
        "normalized": len(text.encode()),
        "filtered": len(filtered.encode()),
        "line_deduped": len(doc.encode()),
    }
    valid = len(doc.split()) >= MIN_WORDS and is_urdu_doc(doc)
    return source, doc if valid else None, sizes


def main():
    documents = chain(
        read_jsonl(ROOT / "interim/wiki.jsonl", "wikipedia"),
        read_jsonl(ROOT / "raw/scraped/express.jsonl", "express"),
        read_jsonl(ROOT / "raw/scraped/voa.jsonl", "voa"),
        read_jsonl(ROOT / "raw/scraped/wikisource.jsonl", "wikisource"),
        read_cc100(ROOT / "raw/cc100/ur.txt.xz"),
    )
    stats = defaultdict(Counter)
    (ROOT / "stats").mkdir(parents=True, exist_ok=True)
    with Pool() as pool, open(ROOT / "interim/filtered.jsonl", "w", encoding="utf-8") as sink:
        for source, doc, sizes in tqdm(pool.imap(clean, documents, chunksize=64), unit="doc", mininterval=30):
            stats[source].update(sizes, docs_in=1, docs_kept=doc is not None)
            if doc is not None:
                sink.write(json.dumps({"source": source, "text": doc}, ensure_ascii=False) + "\n")
                stats[source]["kept_bytes"] += len(doc.encode())
    with open(ROOT / "stats/clean.json", "w") as sink:
        json.dump(stats, sink, indent=2)
    for source, counts in stats.items():
        print(f"{source}: {dict(counts)}")


if __name__ == "__main__":
    main()

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("data/corpus")
END_OF_TEXT = "<|endoftext|>"

SEED = 0
MIN_REPEAT_DOCS = 10
MIN_WORDS = 10
SPLITS = {"train": 0.98, "val": 0.01, "test": 0.01}


def load(path):
    with open(path, encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def drop_duplicate_docs(docs, stats):
    seen, unique = set(), []
    for doc in docs:
        digest = hashlib.md5(doc["text"].encode()).digest()
        if digest in seen:
            stats[doc["source"]]["duplicate_doc_bytes"] += len(doc["text"].encode())
            continue
        seen.add(digest)
        unique.append(doc)
    return unique


def drop_boilerplate_lines(docs, stats):
    doc_frequency = Counter()
    for doc in docs:
        doc_frequency.update(set(doc["text"].split("\n")))
    boilerplate = {line for line, count in doc_frequency.items() if count >= MIN_REPEAT_DOCS}
    kept = []
    for doc in docs:
        lines = [line for line in doc["text"].split("\n") if line not in boilerplate]
        removed = len(doc["text"].encode()) - len("\n".join(lines).encode())
        stats[doc["source"]]["boilerplate_bytes"] += max(removed, 0)
        text = "\n".join(lines)
        if len(text.split()) >= MIN_WORDS:
            kept.append({"source": doc["source"], "text": text})
        else:
            stats[doc["source"]]["short_doc_bytes"] += len(text.encode())
    return kept


def split(docs):
    rng = random.Random(SEED)
    rng.shuffle(docs)
    train_end = int(len(docs) * SPLITS["train"])
    val_end = train_end + int(len(docs) * SPLITS["val"])
    return {"train": docs[:train_end], "val": docs[train_end:val_end], "test": docs[val_end:]}


def main():
    stats = defaultdict(Counter)
    docs = drop_duplicate_docs(load(ROOT / "interim/filtered.jsonl"), stats)
    docs = drop_boilerplate_lines(docs, stats)
    for name, part in split(docs).items():
        with open(ROOT / f"{name}.txt", "w", encoding="utf-8") as sink:
            for doc in part:
                sink.write(doc["text"] + END_OF_TEXT)
        print(f"{name}: {len(part)} docs")
    for doc in docs:
        source = stats[doc["source"]]
        source["docs"] += 1
        source["bytes"] += len(doc["text"].encode())
        source["words"] += len(doc["text"].split())
    words = Counter(word for doc in docs for word in doc["text"].split())
    totals = {
        "docs": len(docs),
        "bytes": sum(s["bytes"] for s in stats.values()),
        "words": sum(words.values()),
        "unique_words": len(words),
    }
    with open(ROOT / "stats/dedup.json", "w") as sink:
        json.dump({"sources": stats, "totals": totals}, sink, indent=2)
    print(totals)


if __name__ == "__main__":
    main()

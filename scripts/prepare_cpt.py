import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from transformers import AutoTokenizer

SEP = "<|endoftext|>"
FINEWEB = "datasets/HuggingFaceFW/fineweb/sample/10BT/000_00000.parquet"


def read_urdu_docs(path, max_chars):
    docs, chars = [], 0
    with open(path, encoding="utf-8") as f:
        buffer = ""
        while chars < max_chars:
            block = f.read(1 << 24)
            if not block:
                break
            parts = (buffer + block).split(SEP)
            buffer = parts.pop()
            for doc in parts:
                docs.append(doc.strip())
                chars += len(doc)
    return [d for d in docs if d]


def read_fineweb_docs(row_groups, avoid=0):
    fs = HfFileSystem()
    parquet = pq.ParquetFile(fs.open(FINEWEB, block_size=1 << 20))
    total = parquet.metadata.num_row_groups
    picks = np.linspace(0, total - 1, row_groups).astype(int)
    if avoid:
        used = set(np.linspace(0, total - 1, avoid).astype(int))
        free = [i for i in range(total) if i not in used]
        picks = [free[int(j)] for j in np.linspace(0, len(free) - 1, row_groups)]
    seen, docs = set(), []
    for i in picks:
        print(f"fineweb row group {i}")
        for text in parquet.read_row_group(int(i), columns=["text"]).column("text").to_pylist():
            digest = hashlib.md5(text.encode()).digest()
            if digest not in seen:
                seen.add(digest)
                docs.append(text.strip())
    return docs


def pack(tokenizer, docs, target_tokens, seq):
    ids, chars, used = [], 0, 0
    for doc in docs:
        tokens = tokenizer(doc, add_special_tokens=False)["input_ids"]
        ids.extend(tokens + [tokenizer.eos_token_id])
        chars += len(doc)
        used += 1
        if len(ids) >= target_tokens:
            break
    stats = {"docs": used, "chars": chars, "chars_per_token": round(chars / len(ids), 3)}
    rows = min(len(ids), target_tokens) // seq
    if rows * seq < target_tokens:
        print(f"warning: only {rows * seq} of {target_tokens} tokens available")
    return np.array(ids[:rows * seq], dtype=np.uint32).reshape(rows, seq), stats


def save(out, name, docs, tokenizer, target, seq, stats):
    array, stats[name] = pack(tokenizer, docs, target, seq)
    stats[name]["tokens"] = int(array.size)
    np.save(out / f"{name}.npy", array)
    print(name, stats[name])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen2.5-0.5B")
    parser.add_argument("--urdu-dir", default="data/corpus")
    parser.add_argument("--out", default="data/cpt")
    parser.add_argument("--seq", type=int, default=1024)
    parser.add_argument("--urdu-train-tokens", type=int, default=14_000_000)
    parser.add_argument("--english-train-tokens", type=int, default=8_000_000)
    parser.add_argument("--eval-tokens", type=int, default=500_000)
    parser.add_argument("--fineweb-row-groups", type=int, default=16)
    parser.add_argument("--eval-from", help="copy eval splits from this dir and train english only on row groups it did not use")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rng = random.Random(0)
    stats = {}

    urdu_dir = Path(args.urdu_dir)
    train = read_urdu_docs(urdu_dir / "train.txt", args.urdu_train_tokens * 2)
    rng.shuffle(train)
    save(out, "urdu_train", train, tokenizer, args.urdu_train_tokens, args.seq, stats)

    if args.eval_from:
        source = Path(args.eval_from)
        old = json.loads((source / "stats.json").read_text())
        for name in ["urdu_val", "urdu_test", "english_val", "english_test"]:
            shutil.copy(source / f"{name}.npy", out / f"{name}.npy")
            stats[name] = old[name]
        english = read_fineweb_docs(args.fineweb_row_groups, avoid=16)
        save(out, "english_train", english, tokenizer, args.english_train_tokens, args.seq, stats)
        (out / "stats.json").write_text(json.dumps(stats, indent=2))
        return

    for split in ["val", "test"]:
        docs = read_urdu_docs(urdu_dir / f"{split}.txt", args.eval_tokens * 3)
        save(out, f"urdu_{split}", docs, tokenizer, args.eval_tokens, args.seq, stats)

    english = read_fineweb_docs(args.fineweb_row_groups)
    rng.shuffle(english)
    save(out, "english_val", english[:1000], tokenizer, args.eval_tokens, args.seq, stats)
    save(out, "english_test", english[1000:2000], tokenizer, args.eval_tokens, args.seq, stats)
    save(out, "english_train", english[2000:], tokenizer, args.english_train_tokens, args.seq, stats)

    (out / "stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

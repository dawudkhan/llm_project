import argparse
import json
import re
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

LATIN_WORD = re.compile(r"[A-Za-z]{2,}")


def wants_urdu(row):
    if row["id"].startswith("translation_en-ur"):
        return True
    return row["lang"] == "ur" and not row["id"].startswith("translation_ur-en")


def code_switched(row):
    return any(word not in row["prompt"] for word in LATIN_WORD.findall(row["response"]))


def repeats(text, n=4, times=3):
    words = text.split()
    grams = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    return bool(grams) and max(grams.values()) >= times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--generations", default="eval/results/generations")
    parser.add_argument("--flores", default="eval/results/flores")
    parser.add_argument("--tokenizer", default="models/Qwen2.5-0.5B")
    parser.add_argument("--out", default="eval/results/failures.json")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    length = lambda text: len(tokenizer(text)["input_ids"])
    results = {}
    for name in args.models:
        rows = [json.loads(line) for line in (Path(args.generations) / f"{name}.jsonl").read_text().splitlines() if line]
        urdu = [r for r in rows if wants_urdu(r)]
        result = {
            "urdu_answers": len(urdu),
            "code_switched": sum(code_switched(r) for r in urdu),
            "answers": len(rows),
            "repetitive": sum(repeats(r["response"]) for r in rows),
            "hit_length_limit": sum(length(r["response"]) >= 380 for r in rows),
        }
        flores = Path(args.flores) / f"{name}.jsonl"
        if flores.exists():
            rows = [json.loads(line) for line in flores.read_text().splitlines() if line]
            result["flores_outputs"] = len(rows)
            result["flores_hit_length_limit"] = sum(length(r["response"]) >= 250 for r in rows)
        results[name] = result
        print(name, result)

    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

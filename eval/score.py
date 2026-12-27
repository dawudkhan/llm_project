import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
from sacrebleu.metrics import CHRF

URDU_LETTER = re.compile(r"[\u0600-\u06FF]")
LATIN_LETTER = re.compile(r"[A-Za-z]")
TARGET = {"ur": "ur", "en": "en", "en-ur": "ur", "ur-en": "en"}


def language(text):
    urdu = len(URDU_LETTER.findall(text))
    latin = len(LATIN_LETTER.findall(text))
    if urdu + latin == 0:
        return "none"
    return "ur" if urdu / (urdu + latin) > 0.7 else "en" if urdu / (urdu + latin) < 0.1 else "mixed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--generations", default="eval/results/generations")
    parser.add_argument("--judgments", default="eval/results/judgments.jsonl")
    parser.add_argument("--out", default="eval/results/scores.json")
    args = parser.parse_args()

    chrf = CHRF()
    judgments = pd.DataFrame([json.loads(line) for line in Path(args.judgments).read_text().splitlines() if line])
    results = defaultdict(dict)

    for name in args.names:
        rows = [json.loads(line) for line in (Path(args.generations) / f"{name}.jsonl").read_text().splitlines() if line]
        results[name]["language_match"] = round(sum(language(r["response"]) == TARGET[r["lang"]] for r in rows) / len(rows), 3)
        for direction in ["en-ur", "ur-en"]:
            pairs = [r for r in rows if r["lang"] == direction]
            score = chrf.corpus_score([r["response"] for r in pairs], [[r["reference"] for r in pairs]]).score
            results[name][f"chrf_{direction}"] = round(score, 1)

        mine = judgments[judgments["model"] == name]
        results[name]["judge_overall"] = round(mine["score"].mean(), 2)
        for (task, lang), group in mine.groupby(["task", "lang"]):
            results[name][f"judge_{task}_{lang}"] = round(group["score"].mean(), 2)

    table = pd.DataFrame(results)
    print(table.to_string())
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path

import numpy as np
from sacrebleu.metrics import CHRF

from significance import bootstrap_chrf_p

DIRECTIONS = {"en-ur": ("eng_Latn", "urd_Arab", "Translate into Urdu:"), "ur-en": ("urd_Arab", "eng_Latn", "Translate into English:")}


def build(args):
    root = Path(args.flores) / "devtest"
    lines = {lang: (root / f"{lang}.devtest").read_text(encoding="utf-8").splitlines() for lang in ("eng_Latn", "urd_Arab")}
    with open(args.out, "w", encoding="utf-8") as f:
        for direction, (src, tgt, instruction) in DIRECTIONS.items():
            for i, (source, target) in enumerate(zip(lines[src], lines[tgt])):
                row = {"id": f"flores_{direction}_{i:04d}", "task": "translation", "lang": direction, "prompt": f"{instruction} {source}", "reference": target}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}")


def load(generations, name):
    rows = [json.loads(line) for line in (Path(generations) / f"{name}.jsonl").read_text().splitlines() if line]
    return {r["id"]: r for r in rows}


def score(args):
    chrf = CHRF()
    gens = {name: load(args.generations, name) for name in args.models}
    results = {}
    print(f"{'model':16} {'en-ur':>7} {'ur-en':>7}")
    for name, rows in gens.items():
        results[name] = {}
        for direction in DIRECTIONS:
            items = [r for r in rows.values() if r["lang"] == direction]
            results[name][direction] = round(chrf.corpus_score([r["response"] for r in items], [[r["reference"] for r in items]]).score, 2)
        print(f"{name:16} {results[name]['en-ur']:7.2f} {results[name]['ur-en']:7.2f}")

    tests = {}
    for pair in args.pairs:
        a, b = pair.split(":")
        for direction in DIRECTIONS:
            ids = sorted(i for i, r in gens[a].items() if r["lang"] == direction)
            refs = [gens[a][i]["reference"] for i in ids]
            delta, p = bootstrap_chrf_p([gens[a][i]["response"] for i in ids], [gens[b][i]["response"] for i in ids], refs, args.rounds, np.random.default_rng(0))
            tests[f"{a} vs {b} {direction}"] = {"diff": round(delta, 2), "p": round(p, 4)}
            print(f"{a} vs {b} {direction}: diff {delta:+.2f} p={p:.3f}")
    Path(args.out).write_text(json.dumps({"chrf": results, "bootstrap": tests}, indent=1))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--flores", default="downloads/flores/flores200_dataset")
    b.add_argument("--out", default="eval/flores_prompts.jsonl")
    s = sub.add_parser("score")
    s.add_argument("models", nargs="+")
    s.add_argument("--pairs", nargs="*", default=[], help="a:b model pairs for paired bootstrap")
    s.add_argument("--generations", default="eval/results/flores")
    s.add_argument("--rounds", type=int, default=1000)
    s.add_argument("--out", default="eval/results/scores_flores.json")
    args = parser.parse_args()
    build(args) if args.cmd == "build" else score(args)


if __name__ == "__main__":
    main()

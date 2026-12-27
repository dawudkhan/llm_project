import argparse
import json
from pathlib import Path

import numpy as np
from sacrebleu.metrics import CHRF


def permutation_p(diffs, rounds, rng):
    diffs = np.asarray(diffs, dtype=float)
    observed = abs(diffs.mean())
    signs = rng.choice([-1, 1], size=(rounds, len(diffs)))
    extreme = (np.abs((signs * diffs).mean(axis=1)) >= observed - 1e-12).sum()
    return float((extreme + 1) / (rounds + 1))


def bootstrap_chrf_p(a, b, refs, rounds, rng):
    chrf = CHRF()
    stats_a = np.array(chrf._extract_corpus_statistics(a, [refs]))
    stats_b = np.array(chrf._extract_corpus_statistics(b, [refs]))
    score = lambda stats, idx: chrf._compute_score_from_stats(stats[idx].sum(axis=0).tolist()).score
    full = np.arange(len(refs))
    delta = score(stats_a, full) - score(stats_b, full)
    worse = 0
    for _ in range(rounds):
        idx = rng.integers(0, len(refs), len(refs))
        if (score(stats_a, idx) - score(stats_b, idx)) * np.sign(delta) <= 0:
            worse += 1
    return delta, min(1.0, 2 * (worse + 1) / (rounds + 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--judgments", nargs="+", default=["eval/results/judgments.jsonl", "eval/results/judgments_luna_none.jsonl", "eval/results/judgments_gemma.jsonl"])
    parser.add_argument("--generations", default="eval/results/generations")
    parser.add_argument("--rounds", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    print(f"{args.a} vs {args.b}")
    for path in args.judgments:
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
        scores = {(r["model"], r["id"]): (r["score"], r["task"] + "_" + r["lang"]) for r in rows}
        ids = sorted({i for m, i in scores if m == args.a} & {i for m, i in scores if m == args.b})
        groups = {"overall": ids}
        for i in ids:
            groups.setdefault(scores[(args.a, i)][1], []).append(i)
        print(f"\n{Path(path).name} ({len(ids)} prompts)")
        for group, members in groups.items():
            diffs = [scores[(args.a, i)][0] - scores[(args.b, i)][0] for i in members]
            p = permutation_p(diffs, args.rounds, rng)
            print(f"  {group:24} diff {np.mean(diffs):+.2f}  wins {sum(d > 0 for d in diffs)}/{sum(d < 0 for d in diffs)}  p={p:.3f}")

    gens = {}
    for name in (args.a, args.b):
        gens[name] = {r["id"]: r for r in map(json.loads, (Path(args.generations) / f"{name}.jsonl").read_text().splitlines())}
    print("\nchrf (paired bootstrap)")
    for direction in ("en-ur", "ur-en"):
        ids = sorted(i for i, r in gens[args.a].items() if r["task"] == "translation" and i.startswith(f"translation_{direction}"))
        refs = [gens[args.a][i]["reference"] for i in ids]
        delta, p = bootstrap_chrf_p([gens[args.a][i]["response"] for i in ids], [gens[args.b][i]["response"] for i in ids], refs, 2000, rng)
        print(f"  {direction}  diff {delta:+.1f}  n={len(ids)}  p={p:.3f}")


if __name__ == "__main__":
    main()

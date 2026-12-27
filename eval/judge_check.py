import argparse
import json
from itertools import combinations
from pathlib import Path

from scipy.stats import spearmanr

from judge import BACKENDS, judge_median

HERE = Path(__file__).parent


def pairwise_agreement(rows):
    agree = total = 0
    for group in {r["group"] for r in rows}:
        for a, b in combinations([r for r in rows if r["group"] == group], 2):
            if abs(a["gold"] - b["gold"]) < 2:
                continue
            total += 1
            better, worse = (a, b) if a["gold"] > b["gold"] else (b, a)
            agree += better["judge"] > worse["judge"]
    return agree, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("judges", nargs="+")
    parser.add_argument("--backend", choices=list(BACKENDS), default="ollama")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--reasoning-effort", help="e.g. none, which also allows temperature 0")
    args = parser.parse_args()

    lines = (HERE / "judge_calibration.jsonl").read_text().splitlines()
    items = [json.loads(line) for line in lines if line]

    for model in args.judges:
        rows = []
        for item in items:
            score, scores, reason = judge_median(args.backend, model, item["prompt"], item["response"], samples=args.samples, effort=args.reasoning_effort)
            rows.append({**item, "judge": score, "samples": scores, "reason": reason})
            print(f"{item['id']}: gold {item['gold']}, judge {score} {scores}")

        label = f"{model}@{args.reasoning_effort}" if args.reasoning_effort else model
        out = HERE / "results" / f"judge_check_{label.replace('/', '_').replace(':', '_')}.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))

        rho = spearmanr([r["gold"] for r in rows], [r["judge"] for r in rows]).statistic
        agree, total = pairwise_agreement(rows)
        print(f"{label}: spearman {round(rho, 2)}, pairwise {agree}/{total}")


if __name__ == "__main__":
    main()

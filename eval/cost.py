import argparse
import json
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--usage", default="eval/results/usage.jsonl")
    parser.add_argument("--input-price", type=float, default=0.10, help="usd per million input tokens")
    parser.add_argument("--output-price", type=float, default=0.50, help="usd per million output tokens")
    args = parser.parse_args()

    totals = defaultdict(lambda: {"calls": 0, "input": 0, "output": 0})
    for line in Path(args.usage).read_text().splitlines():
        row = json.loads(line)
        t = totals[row["model"]]
        t["calls"] += 1
        t["input"] += row["usage"].get("prompt_tokens", 0)
        t["output"] += row["usage"].get("completion_tokens", 0)

    for model, t in totals.items():
        usd = (t["input"] * args.input_price + t["output"] * args.output_price) / 1e6
        print(model, t["calls"], "calls,", t["input"], "input tokens,", t["output"], "output tokens, usd", round(usd, 4))


if __name__ == "__main__":
    main()

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM


@torch.no_grad()
def perplexity(model, array, batch):
    total, count = 0.0, 0
    for start in range(0, len(array), batch):
        ids = torch.from_numpy(array[start:start + batch].astype(np.int64)).cuda()
        logits = model(input_ids=ids).logits[:, :-1].float()
        targets = ids[:, 1:]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
        total += loss.item()
        count += targets.numel()
    return math.exp(total / count)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", help="name=path pairs")
    parser.add_argument("--data", default="data/cpt")
    parser.add_argument("--splits", default="urdu_test,english_test")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--out", default="eval/results/perplexity.json")
    args = parser.parse_args()

    out = Path(args.out)
    results = json.loads(out.read_text()) if out.exists() else {}
    splits = {s: np.load(Path(args.data) / f"{s}.npy") for s in args.splits.split(",")}

    for pair in args.models:
        name, path = pair.split("=")
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
        results[name] = {split: round(perplexity(model, array, args.batch), 3) for split, array in splits.items()}
        print(name, results[name])
        del model
        torch.cuda.empty_cache()

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

STOP_IDS = [151645, 151643]


def generate(model, tokenizer, prompts, max_new_tokens):
    texts = [
        tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    inputs = tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.1,
            eos_token_id=STOP_IDS,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    return [t.strip() for t in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", help="name=path pairs")
    parser.add_argument("--prompts", default="eval/prompts.jsonl")
    parser.add_argument("--out", default="eval/results/generations")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args()

    items = [json.loads(line) for line in Path(args.prompts).read_text().splitlines() if line]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for pair in args.models:
        name, path = pair.split("=")
        tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for start in range(0, len(items), args.batch):
                batch = items[start:start + args.batch]
                for item, response in zip(batch, generate(model, tokenizer, [i["prompt"] for i in batch], args.max_new_tokens)):
                    f.write(json.dumps({**item, "model": name, "response": response}, ensure_ascii=False) + "\n")
                print(f"{name}: {start + len(batch)}/{len(items)}")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

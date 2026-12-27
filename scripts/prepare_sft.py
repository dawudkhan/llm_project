import argparse
import json
import random
import re
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from normalize import normalize

URDU_LETTER = re.compile(r"[\u0600-\u06FF]")
LATIN_LETTER = re.compile(r"[A-Za-z]")


def parquet(repo, filename):
    return pd.read_parquet(hf_hub_download(repo, filename, repo_type="dataset"))


def urdu_share(text):
    urdu = len(URDU_LETTER.findall(text))
    latin = len(LATIN_LETTER.findall(text))
    return urdu / max(urdu + latin, 1)


def example(prompt, response, source, lang):
    return {"prompt": prompt.strip(), "response": response.strip(), "source": source, "lang": lang}


def urdu_instruct(n, rng):
    df = parquet("large-traversaal/urdu-instruct", "data/train-00000-of-00001.parquet")
    df = df[df["category"] != "reasoning"]
    rows = [example(r.instruction, r.output, f"urdu-instruct/{r.category}", "ur") for r in df.itertuples()]
    return rng.sample(rows, min(n, len(rows)))


def aya_urdu():
    rows, offset = [], 0
    where = urllib.parse.quote("\"language\"='Urdu'")
    while True:
        url = (
            "https://datasets-server.huggingface.co/filter?dataset=CohereLabs/aya_dataset"
            f"&config=default&split=train&where={where}&offset={offset}&length=100"
        )
        page = json.load(urllib.request.urlopen(url))
        rows += [example(r["row"]["inputs"], r["row"]["targets"], "aya", "ur") for r in page["rows"]]
        offset += 100
        if offset >= page["num_rows_total"]:
            return rows


def alpaca_pairs(n_urdu, n_english, rng):
    df = parquet("Telugu-LLM-Labs/urdu_alpaca_yahma_cleaned_filtered", "data/train-00000-of-00001.parquet")
    df = df[(df["input"] == "") & (df["urdu_input"] == "")]
    picks = df.sample(n=n_urdu + n_english, random_state=rng.randint(0, 2**31)).itertuples()
    rows = []
    for i, r in enumerate(picks):
        if i < n_urdu:
            rows.append(example(r.urdu_instruction, r.urdu_output, "alpaca-urdu", "ur"))
        else:
            rows.append(example(r.instruction, r.output, "alpaca-english", "en"))
    return rows


def no_robots(n, rng):
    df = parquet("HuggingFaceH4/no_robots", "data/train-00000-of-00001.parquet")
    rows = []
    for messages in df["messages"]:
        roles = [m["role"] for m in messages]
        if roles == ["user", "assistant"]:
            rows.append(example(messages[0]["content"], messages[1]["content"], "no_robots", "en"))
    return rng.sample(rows, min(n, len(rows)))


SUMMARY_PROMPTS = {
    1: ["درج ذیل متن کا خلاصہ ایک جملے میں لکھیں:", "اس خبر کا ایک جملے میں خلاصہ کریں:"],
    2: ["درج ذیل متن کا خلاصہ دو جملوں میں لکھیں:", "اس متن کو دو جملوں میں مختصر کریں:"],
}
TO_URDU = ["Translate into Urdu:", "Translate this sentence into Urdu:", "اردو میں ترجمہ کریں:", "Urdu translation:"]
TO_ENGLISH = ["اس جملے کا انگریزی میں ترجمہ کریں:", "انگریزی میں ترجمہ کریں:", "Translate into English:", "Translate this Urdu sentence into English:"]


def xlsum(path, n, rng, eval_texts):
    rows = []
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        text, summary = r["text"].strip(), r["summary"].strip()
        sentences = summary.count("۔")
        if not 400 <= len(text) <= 1200 or sentences not in SUMMARY_PROMPTS:
            continue
        if any(snippet in text for snippet in eval_texts):
            continue
        words = summary.split()
        if sum(w in text for w in words) / len(words) < 0.7:
            continue
        prompt = rng.choice(SUMMARY_PROMPTS[sentences]) + "\n\n" + text
        rows.append(example(prompt, summary, "xlsum", "ur"))
    return rng.sample(rows, min(n, len(rows)))


def tatoeba(path, n_to_urdu, rng):
    pairs = json.loads(Path(path).read_text())
    rng.shuffle(pairs)
    rows = []
    for i, (english, urdu) in enumerate(pairs):
        if i < n_to_urdu:
            rows.append(example(f"{rng.choice(TO_URDU)} {english}", urdu, "tatoeba/en-ur", "ur"))
        else:
            rows.append(example(f"{rng.choice(TO_ENGLISH)} {urdu}", english, "tatoeba/ur-en", "ur"))
    return rows


def keep(row, tokenizer, max_tokens, eval_prompts):
    if not row["prompt"] or not row["response"] or row["prompt"] in eval_prompts:
        return False
    if len(tokenizer(row["prompt"] + row["response"])["input_ids"]) > max_tokens:
        return False
    if row["lang"] == "ur":
        translating_to_english = "انگریزی" in row["prompt"] or "English" in row["prompt"] or row["source"] == "tatoeba/ur-en"
        return translating_to_english or urdu_share(row["response"]) > 0.8
    return urdu_share(row["response"]) < 0.05


def to_chat(row):
    return {
        "prompt": [{"role": "user", "content": row["prompt"]}],
        "completion": [{"role": "assistant", "content": row["response"]}],
        "source": row["source"],
        "lang": row["lang"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen2.5-0.5B")
    parser.add_argument("--out", default="data/sft")
    parser.add_argument("--urdu-instruct", type=int, default=5000)
    parser.add_argument("--alpaca-urdu", type=int, default=1500)
    parser.add_argument("--alpaca-english", type=int, default=1500)
    parser.add_argument("--no-robots", type=int, default=3500)
    parser.add_argument("--xlsum", help="urdu_train.jsonl from csebuetnlp/xlsum")
    parser.add_argument("--xlsum-n", type=int, default=1500)
    parser.add_argument("--tatoeba", help="json list of [english, urdu] pairs from tatoeba exports")
    parser.add_argument("--tatoeba-to-urdu", type=int, default=1400)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--val-frac", type=float, default=0.02)
    args = parser.parse_args()

    rng = random.Random(0)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts_file = Path("eval/prompts.jsonl")
    eval_prompts = set()
    if prompts_file.exists():
        eval_prompts = {json.loads(line)["prompt"] for line in prompts_file.read_text().splitlines() if line}
    eval_texts = {p.split("\n\n", 1)[-1][i:i + 40] for p in eval_prompts for i in (0, 100, 200) if len(p) > 300}
    eval_sentences = {p.split(":", 1)[-1].strip() for p in eval_prompts}

    rows = urdu_instruct(args.urdu_instruct, rng) + aya_urdu()
    rows += alpaca_pairs(args.alpaca_urdu, args.alpaca_english, rng) + no_robots(args.no_robots, rng)
    if args.xlsum:
        rows += xlsum(args.xlsum, args.xlsum_n, rng, eval_texts)
    if args.tatoeba:
        rows += [r for r in tatoeba(args.tatoeba, args.tatoeba_to_urdu, rng) if r["prompt"].split(":", 1)[-1].strip() not in eval_sentences]
    for row in rows:
        if row["lang"] == "ur":
            row["prompt"], row["response"] = normalize(row["prompt"]), normalize(row["response"])

    seen, kept = set(), []
    for row in rows:
        if row["prompt"] not in seen and keep(row, tokenizer, args.max_tokens, eval_prompts):
            seen.add(row["prompt"])
            kept.append(row)
    rng.shuffle(kept)

    n_val = int(len(kept) * args.val_frac)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in [("val", kept[:n_val]), ("train", kept[n_val:])]:
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for row in part:
                f.write(json.dumps(to_chat(row), ensure_ascii=False) + "\n")

    sources = pd.Series([r["source"] for r in kept]).value_counts().to_dict()
    stats = {"raw": len(rows), "kept": len(kept), "val": n_val, "by_source": sources}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()

---
license: apache-2.0
language:
- ur
- en
base_model: Qwen/Qwen2.5-0.5B
pipeline_tag: text-generation
tags:
- urdu
- continual-pretraining
- instruction-tuning
---

# qwen2.5-0.5b urdu-english

Qwen2.5-0.5B adapted to Urdu and English in two stages, as a course project:

1. **Continual pre-training** on 100M tokens: 70% Urdu (Urdu Wikipedia, CC-100 Urdu, Urdu Wikisource and news, cleaned and deduplicated) and 30% English replay from FineWeb.
2. **Supervised fine-tuning** on 15k single-turn chat examples, two thirds of them Urdu (urdu-instruct, Urdu Alpaca, Aya, XL-Sum Urdu, Tatoeba), plus English (No Robots, Alpaca).

Both stages are full fine-tuning. The model uses Qwen's ChatML chat template.

## results

| model | Urdu ppl | English ppl | FLORES en-ur | FLORES ur-en | LLM judge (1-10) |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 13.53 | 22.59 | | | 2.00 |
| Qwen2.5-0.5B-Instruct | 14.52 | 24.10 | 14.6 | 22.6 | 2.98 |
| this model | 4.18 | 25.24 | 21.1 | 32.8 | 3.73 |

Perplexity is on held-out Urdu and English web and encyclopedia text, FLORES is chrF on FLORES-200 devtest, and the judge is gpt-6-luna scoring 60 Urdu and English prompts (QA, summarization, translation).

## use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "dawud-khan/qwen2.5-0.5b-urdu"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name)
messages = [{"role": "user", "content": "اس جملے کا انگریزی میں ترجمہ کریں: سردیوں میں دن چھوٹے ہوتے ہیں۔"}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
output = model.generate(**inputs, max_new_tokens=128, repetition_penalty=1.1)
print(tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## limitations

- It is a 0.5B model and gets most factual questions wrong, especially in Urdu (about 2/10 from the judge on Urdu QA). Answers are fluent and confidently wrong.
- Summaries can add facts that are not in the source.
- English reading comprehension (Belebele) is lower than for Qwen2.5-0.5B-Instruct (40.9 against 50.1).
- Do not use it where correctness matters.

Code, data preparation and the full report: https://github.com/dawudkhan/llm_project.

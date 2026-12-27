# urdu-english qwen2.5-0.5b

continual pre-training (cpt) and instruction tuning (sft) of qwen2.5-0.5b for urdu and english. the report is `report/report.pdf`.

| model | urdu ppl | english ppl | flores en-ur | flores ur-en | judge (1-10) |
|---|---|---|---|---|---|
| qwen2.5-0.5b (base) | 13.53 | 22.59 | | | 2.00 |
| qwen2.5-0.5b-instruct | 14.52 | 24.10 | 14.6 | 22.6 | 2.98 |
| direct sft | 8.92 | 25.46 | 18.6 | 24.4 | 3.60 |
| cpt 100m (70% urdu) + sft, final | 4.17 | 25.23 | 21.2 | 32.9 | 3.92 |

perplexity is on held-out test text, flores is chrf on flores-200 devtest, the judge is gpt-6-luna on 60 prompts. sft rows are means of two training seeds.

## layout

```
scripts/    corpus cleaning, cpt and sft data, training
eval/       perplexity, generation, llm judge, flores, significance, failure counts
pipeline/   run.sh runs every stage in order, pause.sh and resume.sh stop and continue it
report/     figures.py and tables.py build the figures and tables from eval/results and the local runs/ and data/ logs, report.tex the report
demo/       gradio chat
eval/results/  every score, judgment and generation behind the report
```

## setup

```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv venv --python 3.12 .venv-eval
uv pip install --python .venv-eval/bin/python -r requirements-eval.txt
```

`lm-eval` lives in its own environment, `.venv-eval`, so its pins do not touch training.

the judge needs an openai key in `.env` (`OPENAI_API_KEY=...`). requests are sent with `store: false`. the second judge, gemma3:12b, runs locally through ollama (`ollama pull gemma3:12b`). the report and figures need xelatex and the noto naskh arabic font.

## urdu corpus

the urdu text is the corpus from assignment 1, expected at `data/corpus/{train,val,test}.txt`, with documents separated by `<|endoftext|>`. its raw sources (urdu wikipedia dump, cc-100 urdu, and scraped wikisource, voa urdu and express urdu) were collected in assignment 1 and are not redistributed here. from the raw files the cleaning is:

```
python scripts/extract_wiki.py data/corpus/raw/wiki/urwiki-latest-pages-articles.xml.bz2 data/corpus/interim/wiki.jsonl
python scripts/clean_corpus.py   # normalise, drop non-urdu and markup lines, repeated lines, short docs
python scripts/dedup_split.py    # exact dedup, boilerplate lines, 98/1/1 split
```

`clean_corpus.py` reads `data/corpus/raw/scraped/{express,voa,wikisource}.jsonl` and `data/corpus/raw/cc100/ur.txt.xz`. if the corpus already exists elsewhere, a link is enough: `ln -s /path/to/corpus data/corpus`.

## running everything

```
bash pipeline/resume.sh   # start, or continue after a pause (progress in runs/logs/pipeline.log)
bash pipeline/pause.sh    # training saves a checkpoint and stops, then the machine can sleep
```

`pipeline/run.sh` holds every command, one function per stage. finished stages are recorded in `runs/stages/` and finished training runs are skipped, so the script can be stopped and restarted at any point.

| stage | what it does |
|---|---|
| download | base and instruct models, xl-sum urdu, tatoeba, flores-200 devtest |
| data | packed cpt data (`data/cpt`: 14m urdu + 8m english tokens, `data/cpt100`: 71m + 31m, shared 0.5m-token val and test sets per language), sft data v1 and v2, flores prompts |
| cpt | 15m-token runs at 50, 70 and 90% urdu, lora at 70 and 90%, and 100m tokens at 70% |
| sft | v1 data on base and cpt-ur70, v2 data on base, cpt-ur70 and cpt100-ur70, each with seeds 0 and 1 |
| perplexity | test perplexity for every model, validation perplexity for the cpt models |
| generate | answers to `eval/prompts.jsonl` and flores translations |
| judge | gpt-6-luna (median of 3), gpt-6-luna without reasoning, gemma3:12b |
| score | judge averages, chrf, bootstrap tests, failure counts |
| bench | hellaswag, arc-easy, piqa, winogrande, belebele (english, urdu) with lm-eval |
| report | figures, tables and `report/report.pdf` |

on one rtx 4070 laptop gpu (8 gb) all training takes under a day. full fine-tuning fits in 8 gb with fp32 weights, bf16 autocast, 8-bit adamw and gradient checkpointing (7.1 gb peak for cpt). `scripts/bench_train.py` measures speed and memory of full and lora training before committing to a long run.

the cpt mix was chosen with this rule: the lowest urdu validation perplexity among full-cpt mixes whose english validation perplexity stays within 5% of the base model's. it picks 70/30 (`eval/results/perplexity_val.json`).

### single steps

any stage can also be run by hand, for example:

```
python scripts/train_cpt.py --urdu-frac 0.7 --out runs/cpt-ur70
python scripts/train_sft.py --model runs/cpt-ur70/final --out runs/sft-cpt-v2
python eval/generate.py sft-cpt-v2=runs/sft-cpt-v2/final
set -a; . ./.env; set +a                                 # load the openai key
python eval/judge_check.py gpt-6-luna --backend openai    # judge against the 22 hand-scored answers
python eval/significance.py sft-cpt100-v2 sft-base-v2     # judge permutation tests between two models
python eval/cost.py                                       # api spend so far
```

## demo

```
python demo/app.py                      # loads runs/sft-cpt100-v2/final
python demo/app.py --model dawud-khan/qwen2.5-0.5b-urdu   # the uploaded weights
python demo/app.py --device cpu --share
```

## notes

- `eval/prompts.jsonl`: one urdu summarization prompt (`summarization_ur_01`) was replaced after training with an xl-sum test article, because the original wikipedia passage contradicted itself. `prepare_sft.py` reads this file only to keep eval prompts out of the sft data.
- `eval/results/lm_eval` files have the local path and environment details removed (`eval/clean_lm_eval.py`).

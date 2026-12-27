import json
import sys
from glob import glob
from pathlib import Path

from scipy.stats import spearmanr

sys.path.insert(0, "eval")
from judge_check import pairwise_agreement

R = Path("eval/results")
OUT = Path("report/tables")
ENGLISH_TASKS = [("hellaswag", "acc_norm,none"), ("arc_easy", "acc_norm,none"), ("piqa", "acc_norm,none"), ("winogrande", "acc,none")]
SEEDS = {"sft-base-v2": "sft-base-v2-s1", "sft-cpt-v2": "sft-cpt-v2-s1", "sft-cpt100-v2": "sft-cpt100-v2-s1"}


def load(name):
    return json.loads((R / name).read_text())


def bench(name):
    files = sorted(glob(f"{R}/lm_eval/{name}/*/results_*.json"))
    if not files:
        return None
    r = json.loads(Path(files[-1]).read_text())["results"]
    english = sum(r[t][m] for t, m in ENGLISH_TASKS) / len(ENGLISH_TASKS) * 100
    return {"english": english, "hellaswag": r["hellaswag"]["acc_norm,none"] * 100,
            "belebele_en": r["belebele_eng_Latn"]["acc,none"] * 100, "belebele_ur": r["belebele_urd_Arab"]["acc,none"] * 100}


def mean(table, name, key):
    names = [name] + ([SEEDS[name]] if name in SEEDS and SEEDS[name] in table else [])
    return sum(table[n][key] for n in names) / len(names)


def write(name, rows, spec, header):
    body = "\n".join(" & ".join(row) + r" \\" for row in rows)
    text = f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
    (OUT / f"{name}.tex").write_text(text)
    print(text)


def cpt_table():
    val, test = load("perplexity_val.json"), load("perplexity.json")
    runs = [("base", "base model", "-", "-"), ("cpt-ur50", "full", "50/50", "15M"), ("cpt-ur70", "full", "70/30", "15M"),
            ("cpt-ur90", "full", "90/10", "15M"), ("cpt-ur70-lora", "LoRA", "70/30", "15M"), ("cpt-ur90-lora", "LoRA", "90/10", "15M"),
            ("cpt100-ur70", "full", "70/30", "100M")]
    rows = []
    for name, mode, mix, tokens in runs:
        b = bench(name)
        rows.append([mode, mix, tokens, f"{val[name]['urdu_val']:.2f}", f"{val[name]['english_val']:.2f}",
                     f"{test[name]['urdu_test']:.2f}", f"{test[name]['english_test']:.2f}",
                     f"{b['english']:.1f}", f"{b['hellaswag']:.1f}", f"{b['belebele_en']:.1f}", f"{b['belebele_ur']:.1f}"])
    write("cpt", rows, "lllrrrrrrrr",
          r" & & & \multicolumn{2}{c}{val PPL} & \multicolumn{2}{c}{test PPL} & Eng. & & \multicolumn{2}{c}{Belebele} \\ \cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){10-11}"
          "\n" r"CPT & Urdu/Eng. & tokens & ur & en & ur & en & avg & HellaSwag & en & ur")


def main_table():
    ppl, flores = load("perplexity.json"), load("scores_flores.json")["chrf"]
    judges = [load("scores.json"), load("scores_luna_none.json"), load("scores_gemma.json")]
    models = [("base", "base"), ("instruct", "Qwen2.5-0.5B-Instruct"), ("sft-base-v2", "direct SFT"),
              ("sft-cpt-v2", "CPT 15M + SFT"), ("sft-cpt100-v2", "CPT 100M + SFT (final)")]
    rows = []
    for name, label in models:
        b = bench(name)
        row = [label, f"{mean(ppl, name, 'urdu_test'):.2f}", f"{mean(ppl, name, 'english_test'):.2f}"]
        row += [f"{mean(j, name, 'judge_overall'):.2f}" for j in judges]
        row += [f"{mean(flores, name, d):.1f}" if name in flores else "-" for d in ["en-ur", "ur-en"]]
        row += [f"{b['english']:.1f}", f"{b['belebele_en']:.1f}", f"{b['belebele_ur']:.1f}"]
        rows.append(row)
    write("main", rows, "lrrrrrrrrrr",
          r" & \multicolumn{2}{c}{test PPL} & \multicolumn{3}{c}{judge (out of 10)} & \multicolumn{2}{c}{FLORES chrF} & Eng. & \multicolumn{2}{c}{Belebele} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(lr){10-11}"
          "\n" r"model & ur & en & Luna & Luna-off & Gemma & en-ur & ur-en & avg & en & ur")


def task_table():
    s = load("scores.json")
    keys = ["judge_qa_ur", "judge_qa_en", "judge_summarization_ur", "judge_summarization_en", "judge_translation_en-ur", "judge_translation_ur-en"]
    models = [("base", "base"), ("instruct", "Instruct"), ("sft-base-v2", "direct SFT"), ("sft-cpt-v2", "CPT 15M + SFT"), ("sft-cpt100-v2", "CPT 100M + SFT")]
    rows = [[label] + [f"{mean(s, name, k):.1f}" for k in keys] + [f"{mean(s, name, 'language_match') * 100:.0f}"] for name, label in models]
    write("tasks", rows, "lrrrrrrr", r"model & QA ur & QA en & sum. ur & sum. en & en-ur & ur-en & right language (\%)")


def sft_data_table():
    stats = json.loads(Path("data/sft/stats.json").read_text())
    groups = [("English instructions", ["no_robots", "alpaca-english"]), ("Urdu instructions", ["urdu-instruct/qa", "urdu-instruct/generation",
              "urdu-instruct/ethics", "urdu-instruct/classification", "urdu-instruct/sentiment", "alpaca-urdu", "aya"]),
              ("Urdu translation (urdu-instruct)", ["urdu-instruct/translation"]), ("Urdu summarization (XL-Sum)", ["xlsum"]),
              ("Tatoeba en-ur / ur-en", ["tatoeba/en-ur", "tatoeba/ur-en"])]
    rows = [[label, f"{sum(stats['by_source'][k] for k in keys):,}"] for label, keys in groups]
    rows.append(["total (train + val)", f"{stats['kept']:,}"])
    write("sft_data", rows, "lr", "source & examples")


def judge_table():
    files = [("gpt-6-luna, reasoning on, median of 3", "judge_check_gpt-6-luna.json"), ("gpt-6-luna, reasoning off", "judge_check_gpt-6-luna@none.json"),
             ("gemma3:12b (local)", "judge_check_gemma3_12b.json"), ("llama3.1:8b (local)", "judge_check_llama3.1_8b.json")]
    rows = []
    for label, f in files:
        items = load(f)
        rho = spearmanr([r["gold"] for r in items], [r["judge"] for r in items]).statistic
        agree, total = pairwise_agreement(items)
        rows.append([label, f"{rho:.2f}", f"{agree} / {total}"])
    write("judges", rows, "lrr", "judge & Spearman & pairs ordered right")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for make in [cpt_table, main_table, task_table, sft_data_table, judge_table]:
        make()


if __name__ == "__main__":
    main()

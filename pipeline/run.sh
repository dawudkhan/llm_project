# runs the whole project in order: downloads, data, cpt, sft, evaluation, figures and report.
# finished stages are recorded in runs/stages and skipped on the next run.
# bash pipeline/pause.sh stops it after a checkpoint; bash pipeline/resume.sh continues.
cd "$(dirname "$0")/.."
py=.venv/bin/python
log=runs/logs
marks=runs/stages
mkdir -p $log $marks

cpts="cpt-ur50 cpt-ur70 cpt-ur90 cpt-ur70-lora cpt-ur90-lora cpt100-ur70"
sfts="sft-base sft-cpt sft-base-v2 sft-cpt-v2 sft-cpt100-v2 sft-base-v2-s1 sft-cpt-v2-s1 sft-cpt100-v2-s1"
chats="base instruct $sfts"
translators="instruct $sfts"

stage() {
    local name=$1 code
    shift
    [ -f $marks/$name.done ] && return
    [ -f runs/PAUSE ] && { echo "paused before $name"; exit 3; }
    echo "$(date +%H:%M) start $name"
    "$@" >> $log/$name.log 2>&1
    code=$?
    [ $code -eq 3 ] && { echo "$(date +%H:%M) paused in $name"; exit 3; }
    [ $code -ne 0 ] && { echo "$(date +%H:%M) failed $name ($code), see $log/$name.log"; exit $code; }
    touch $marks/$name.done
    echo "$(date +%H:%M) done $name"
}

path() {
    case $1 in
        base) echo models/Qwen2.5-0.5B ;;
        instruct) echo models/Qwen2.5-0.5B-Instruct ;;
        *) echo runs/$1/final ;;
    esac
}

pairs() {
    local model
    for model in "$@"; do echo "$model=$(path $model)"; done
}

download() {
    set -o pipefail
    .venv/bin/hf download Qwen/Qwen2.5-0.5B --local-dir models/Qwen2.5-0.5B &&
    .venv/bin/hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir models/Qwen2.5-0.5B-Instruct &&
    mkdir -p downloads/xlsum downloads/tatoeba downloads/flores &&
    curl -fsSL https://huggingface.co/datasets/csebuetnlp/xlsum/resolve/main/data/urdu_XLSum_v2.0.tar.bz2 | tar -xj -C downloads/xlsum &&
    for f in per_language/urd/urd_sentences.tsv.bz2 per_language/eng/eng_sentences.tsv.bz2 links.tar.bz2; do
        curl -fsSL -o downloads/tatoeba/$(basename $f) https://downloads.tatoeba.org/exports/$f || return 1
    done &&
    tar -xjf downloads/tatoeba/links.tar.bz2 -C downloads/tatoeba &&
    curl -fsSL https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz |
        tar -xz -C downloads/flores ./flores200_dataset/devtest/eng_Latn.devtest ./flores200_dataset/devtest/urd_Arab.devtest
}

data() {
    $py scripts/prepare_cpt.py &&
    $py scripts/prepare_cpt.py --out data/cpt100 --urdu-train-tokens 71000000 --english-train-tokens 31000000 --fineweb-row-groups 56 --eval-from data/cpt &&
    $py scripts/tatoeba_pairs.py --urdu downloads/tatoeba/urd_sentences.tsv.bz2 --english downloads/tatoeba/eng_sentences.tsv.bz2 --links downloads/tatoeba/links.csv --out downloads/tatoeba/pairs.json &&
    $py scripts/prepare_sft.py --out data/sft-v1 &&
    $py scripts/prepare_sft.py --out data/sft --xlsum downloads/xlsum/urdu_train.jsonl --tatoeba downloads/tatoeba/pairs.json &&
    $py eval/flores.py build
}

# each run is skipped once it has written run.json, and otherwise continues from its last checkpoint
train_cpt() {
    [ -f runs/$1/run.json ] || $py scripts/train_cpt.py --out runs/$1 --resume "${@:2}"
}

train_sft() {
    [ -f runs/$1/run.json ] || $py scripts/train_sft.py --out runs/$1 --resume "${@:2}"
}

cpt() {
    train_cpt cpt-ur50 --urdu-frac 0.5 &&
    train_cpt cpt-ur70 --urdu-frac 0.7 &&
    train_cpt cpt-ur90 --urdu-frac 0.9 &&
    train_cpt cpt-ur70-lora --urdu-frac 0.7 --mode lora &&
    train_cpt cpt-ur90-lora --urdu-frac 0.9 --mode lora &&
    train_cpt cpt100-ur70 --urdu-frac 0.7 --data data/cpt100 --tokens 100000000 --eval-steps 250
}

sft() {
    local seed suffix
    train_sft sft-base --model models/Qwen2.5-0.5B --data data/sft-v1 &&
    train_sft sft-cpt --model runs/cpt-ur70/final --data data/sft-v1 || return $?
    for seed in 0 1; do
        suffix=$([ $seed = 1 ] && echo -s1)
        train_sft sft-base-v2$suffix --model models/Qwen2.5-0.5B --seed $seed &&
        train_sft sft-cpt-v2$suffix --model runs/cpt-ur70/final --seed $seed &&
        train_sft sft-cpt100-v2$suffix --model runs/cpt100-ur70/final --seed $seed || return $?
    done
}

perplexity() {
    $py eval/perplexity.py $(pairs base instruct $cpts $sfts) &&
    $py eval/perplexity.py $(pairs base $cpts) --splits urdu_val,english_val --out eval/results/perplexity_val.json
}

generate() {
    $py eval/generate.py $(pairs $chats) &&
    $py eval/generate.py $(pairs $translators) --prompts eval/flores_prompts.jsonl --out eval/results/flores --batch 16 --max-new-tokens 256
}

judge() {
    set -a; . ./.env; set +a
    $py -u eval/judge.py $chats --backend openai --judge gpt-6-luna --samples 3 &&
    $py -u eval/judge.py $chats --backend openai --judge gpt-6-luna --samples 1 --reasoning-effort none --out eval/results/judgments_luna_none.jsonl &&
    $py -u eval/judge.py $chats --backend ollama --judge gemma3:12b --samples 1 --out eval/results/judgments_gemma.jsonl
    local code=$?
    ollama stop gemma3:12b
    return $code
}

score() {
    $py eval/score.py $chats &&
    $py eval/score.py $chats --judgments eval/results/judgments_luna_none.jsonl --out eval/results/scores_luna_none.json &&
    $py eval/score.py $chats --judgments eval/results/judgments_gemma.jsonl --out eval/results/scores_gemma.json &&
    $py eval/flores.py score $translators --rounds 2000 --pairs sft-cpt-v2:sft-base-v2 sft-cpt100-v2:sft-cpt-v2 \
        sft-cpt-v2-s1:sft-base-v2-s1 sft-cpt100-v2-s1:sft-cpt-v2-s1 sft-base-v2-s1:sft-base-v2 sft-cpt-v2-s1:sft-cpt-v2 \
        sft-cpt100-v2-s1:sft-cpt100-v2 sft-cpt:sft-base sft-base-v2:sft-base sft-cpt100-v2:instruct &&
    $py eval/failures.py $chats
}

bench() {
    local tasks=hellaswag,arc_easy,piqa,winogrande,belebele_eng_Latn,belebele_urd_Arab
    local model
    for model in base $cpts instruct sft-base-v2 sft-cpt-v2 sft-cpt100-v2; do
        [ -f runs/PAUSE ] && return 3
        ls eval/results/lm_eval/$model/*/results_*.json > /dev/null 2>&1 && continue
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv-eval/bin/lm_eval --model hf --model_args pretrained=$(path $model),dtype=bfloat16 \
            --tasks $tasks --device cuda --batch_size 4 --output_path eval/results/lm_eval/$model || return 1
    done
    $py eval/clean_lm_eval.py
}

report() {
    $py report/figures.py && $py report/tables.py &&
    (cd report && xelatex -interaction=nonstopmode report.tex && xelatex -interaction=nonstopmode report.tex)
}

for name in download data cpt sft perplexity generate judge score bench report; do
    stage $name $name
done
echo "$(date +%H:%M) all stages done"

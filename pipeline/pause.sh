# asks the running pipeline to stop: training saves a checkpoint and exits, other stages are stopped.
cd "$(dirname "$0")/.."
touch runs/PAUSE
pkill -f "^bash pipeline/run.sh"
pkill -f "bin/lm_eval"
pkill -f "eval/(generate|judge|perplexity).py"
ollama stop gemma3:12b 2>/dev/null
echo "waiting for training to save a checkpoint..."
for i in $(seq 300); do
    pgrep -f "scripts/train_(cpt|sft).py" > /dev/null || break
    sleep 2
done
if pgrep -f "scripts/train_(cpt|sft).py" > /dev/null; then
    echo "trainer did not stop in 10 min, killing it (it resumes from its last complete checkpoint)"
    pkill -f "scripts/train_(cpt|sft).py"
fi
echo "paused. continue with: bash pipeline/resume.sh"

# starts the pipeline in the background, or continues it after a pause. progress: tail -f runs/logs/pipeline.log
cd "$(dirname "$0")/.."
if pgrep -f "^bash pipeline/run.sh" > /dev/null; then echo "pipeline already running"; exit 1; fi
rm -f runs/PAUSE
mkdir -p runs/logs
inhibit=""
command -v systemd-inhibit > /dev/null && inhibit="systemd-inhibit --what=sleep:idle:handle-lid-switch --who=urdu-llm --mode=block"
setsid nohup $inhibit bash pipeline/run.sh >> runs/logs/pipeline.log 2>&1 < /dev/null &
echo "started, progress: tail -f runs/logs/pipeline.log"

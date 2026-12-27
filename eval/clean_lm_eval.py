import json
import sys
from pathlib import Path

ROOT = str(Path.cwd()) + "/"


def strip_paths(value):
    if isinstance(value, dict):
        return {k: strip_paths(v) for k, v in value.items()}
    if isinstance(value, list):
        return [strip_paths(v) for v in value]
    if isinstance(value, str):
        return value.replace(ROOT, "")
    return value


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "eval/results/lm_eval")
    for path in folder.glob("*/*/results_*.json"):
        data = json.loads(path.read_text())
        data.pop("pretty_env_info", None)
        path.write_text(json.dumps(strip_paths(data), indent=2, ensure_ascii=False))
        print(f"cleaned {path}")


if __name__ == "__main__":
    main()

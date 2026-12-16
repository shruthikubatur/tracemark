"""Download only ALFWorld single-agent rows from Who&When Pro (private raw data).

Run after: python -m pip install datasets
"""
import argparse
import json
from pathlib import Path
from datasets import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/raw/whowhen_alfworld.jsonl")
    parser.add_argument("--limit", type=int, default=150)
    args = parser.parse_args()
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    rows = load_dataset("Leoxx/whowhen_pro", "default", split="text", streaming=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            if str(row.get("benchmark", "")).lower() != "alfworld":
                continue
            if str(row.get("framework", "")).lower() != "alfagent":
                continue
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
            if count >= args.limit:
                break
    print(f"Saved {count} private raw ALFWorld rows to {path}")
    if not count:
        raise RuntimeError("No ALFWorld/alfagent rows found; check dataset revision")


if __name__ == "__main__":
    main()

"""Ask one or more LLMs to propose failure labels for normalized traces.

Without --yes the script only prints what it would send. Example:
    python scripts/prelabel_traces.py \
        --input outputs/crmarena/normalized.jsonl \
        --config prelabel_config.yaml \
        --output outputs/crmarena/prelabels/run_001.jsonl --limit 5
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import islice
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tracemark.prelabel.providers import ProviderError  # noqa: E402
from tracemark.prelabel.runner import (  # noqa: E402
    ConfigError,
    check_output,
    describe_plan,
    execute_plan,
    load_config,
    make_plan,
)


def _iter_traces(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, type=Path, help="Path to normalized.jsonl")
    parser.add_argument("--config", required=True, type=Path, help="Path to the YAML config")
    parser.add_argument("--output", required=True, type=Path, help="Path for run_<id>.jsonl")
    parser.add_argument("--limit", type=int, help="Use only the first N traces")
    parser.add_argument("--yes", action="store_true", help="Send the traces to the listed models")
    args = parser.parse_args(argv)
    if args.output.suffix != ".jsonl":
        parser.error("--output must end in .jsonl")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if not args.input.is_file():
        parser.error(f"no file at {args.input}")

    cache_dir = args.output.parent / "cache"
    try:
        config = load_config(args.config)
        check_output(args.output, config)
        plan = make_plan(islice(_iter_traces(args.input), args.limit), config, cache_dir)
        print(describe_plan(plan, config))
        if not args.yes:
            print("\nNothing was sent. Add --yes to run this plan.")
            return 0
        failures = execute_plan(plan, config, output=args.output, cache_dir=cache_dir)
    except (ConfigError, ProviderError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.output.is_file():
        print(f"\nWrote {args.output}")
    if failures:
        print(f"{len(failures)} call(s) failed. Run the same command again to retry them.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

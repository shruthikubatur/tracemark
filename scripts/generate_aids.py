"""Write neutral reading aids for normalized traces with an LLM.

Without --yes the script only prints what it would send. Example:
    python scripts/generate_aids.py \
        --input outputs/crmarena/normalized.jsonl \
        --config aids_config.yaml \
        --output outputs/crmarena/aids/aids_001.jsonl --limit 5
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

from tracemark.aids.runner import (  # noqa: E402
    describe_plan,
    execute_plan,
    load_config,
    make_plan,
)
from tracemark.aids.view import SealedDataError, check_input_path  # noqa: E402
from tracemark.llm.config import ConfigError  # noqa: E402
from tracemark.llm.providers import ProviderError  # noqa: E402


def _iter_traces(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input", required=True, type=Path, help="The normalized.jsonl that annotators open"
    )
    parser.add_argument("--config", required=True, type=Path, help="Path to the YAML config")
    parser.add_argument("--output", required=True, type=Path, help="Path for the aids JSONL")
    parser.add_argument("--limit", type=int, help="Use only the first N traces")
    parser.add_argument(
        "--retry-rejected", action="store_true", help="Send traces whose aids were rejected again"
    )
    parser.add_argument("--yes", action="store_true", help="Send the traces to the model")
    args = parser.parse_args(argv)
    if args.output.suffix != ".jsonl":
        parser.error("--output must end in .jsonl")
    if args.output.parent.name != "aids":
        parser.error("--output must be in a folder named aids, apart from traces and labels")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    cache_dir = args.output.parent / "cache"
    try:
        check_input_path(args.input)
        if not args.input.is_file():
            parser.error(f"no file at {args.input}")
        config = load_config(args.config)
        plan = make_plan(
            islice(_iter_traces(args.input), args.limit),
            config,
            cache_dir,
            retry_rejected=args.retry_rejected,
        )
        print(describe_plan(plan, config))
        if not args.yes:
            print("\nNothing was sent. Add --yes to run this plan.")
            return 0
        failures = execute_plan(plan, config, output=args.output, cache_dir=cache_dir)
    except (ConfigError, ProviderError, SealedDataError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.output.is_file():
        print(f"\nWrote {args.output}")
    if failures:
        print(f"{len(failures)} trace(s) failed. Run the same command again to retry them.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

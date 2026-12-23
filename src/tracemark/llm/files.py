"""Read and write run files and cached replies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tracemark.llm.providers import redact_keys


def read_cache(cache_dir: Path, key: str) -> dict[str, Any] | None:
    try:
        return json.loads((cache_dir / f"{key}.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def write_text(path: Path, text: str) -> None:
    """Write through a temporary file. Every file a run creates goes through here."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(redact_keys(text), encoding="utf-8")
    tmp.replace(path)


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

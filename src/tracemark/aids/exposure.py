"""Record whether an annotator had, and opened, reading aids for an episode."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EVENTS = ("shown", "opened")


def aid_exposure_path(annotations_path: str | Path) -> Path:
    path = Path(annotations_path)
    return path.with_name(f"{path.stem}.aids_exposure.jsonl")


def load_aid_exposures(path: Path, episode_id: str) -> list[dict[str, Any]]:
    """This episode's exposure events, oldest first."""
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if r["episode_id"] == episode_id]


def record_aid_exposure(path: Path, record: dict[str, Any], event: str) -> None:
    """Add an event once per aid. "shown": the closed panel was there. "opened": it was open."""
    if event not in EVENTS:
        raise ValueError(f"Unknown event {event!r}")
    for row in load_aid_exposures(path, record["episode_id"]):
        if (row["aid_id"], row["event"]) == (record["aid_id"], event):
            return
    row = {
        "episode_id": record["episode_id"],
        "aid_id": record["aid_id"],
        "event": event,
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provenance": record["provenance"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def build_reading_aids(
    *, setting_on: bool, available: bool, exposures: list[dict[str, Any]], existing: dict | None
) -> dict[str, Any]:
    """The `reading_aids` block for a label about to be saved.

    `shown` and `opened` cover every session so far. Turning aids off later does
    not undo them.
    """
    opened = [r for r in exposures if r["event"] == "opened"]
    previous = (existing or {}).get("reading_aids") or {}
    out: dict[str, Any] = {
        "setting": "on" if setting_on else "off",
        "available": available,
        "shown": bool(exposures) or bool(previous.get("shown")),
        "opened": bool(opened) or bool(previous.get("opened")),
    }
    if exposures:
        last = (opened or exposures)[-1]
        out["aid_id"] = last["aid_id"]
        out["provenance"] = last["provenance"]
    elif previous.get("aid_id"):
        out["aid_id"], out["provenance"] = previous["aid_id"], previous["provenance"]
    if out["opened"]:
        # True means a label was already saved when the aids were first opened.
        out["label_saved_before_opening"] = (
            previous["label_saved_before_opening"]
            if "label_saved_before_opening" in previous
            else existing is not None
        )
    return out

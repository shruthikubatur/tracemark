"""Record whether, and how, pre-labels shaped a human label."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tracemark.prelabel.aggregate import proposal, root_cause_label


def assistance_mode(row: dict[str, Any] | None) -> str | None:
    """"blind", "assisted", or "unknown" for records older than this feature.

    None means there is no saved record.
    """
    if row is None:
        return None
    mode = (row.get("assistance") or {}).get("mode")
    return mode if mode in ("blind", "assisted") else "unknown"


def exposure_path(annotations_path: str | Path) -> Path:
    path = Path(annotations_path)
    return path.with_name(f"{path.stem}.exposure.jsonl")


def load_exposures(path: Path) -> dict[str, list[str]]:
    """Which runs were shown for each episode, oldest first."""
    out: dict[str, list[str]] = {}
    if path.is_file():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    out.setdefault(row["episode_id"], []).append(row["prelabel_run_id"])
    return out


def record_exposure(path: Path, episode_id: str, run_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "episode_id": episode_id,
        "prelabel_run_id": run_id,
        "first_shown_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _human_values(label: dict[str, Any], proposed_step: int | None) -> tuple[dict[str, Any], bool]:
    """The saved label's value for each consensus field, and whether it has other step labels."""
    steps = label.get("step_labels") or []
    roots = [sl for sl in steps if sl.get("is_root_cause")]
    root = next((sl for sl in roots if sl["step"] == proposed_step), None) or root_cause_label(label)
    values = {
        "is_failure_trace": bool(label.get("is_failure_trace")),
        "root_cause_step": root["step"] if root else None,
        "primitive": root["primitive"] if root else None,
        "subtype": root["subtype"] if root else None,
        "tag": root.get("tag") or None if root else None,
        "looping.present": bool((label.get("looping") or {}).get("present")),
        "external_system.present": bool((label.get("external_system") or {}).get("present")),
    }
    return values, any(sl is not root for sl in steps)


def compare_with_consensus(label: dict[str, Any], consensus: dict[str, Any]) -> dict[str, str]:
    """How each saved field relates to the consensus.

    accepted: same value. edited: a different value. rejected: the human left it
    empty. added: the consensus had no single value, for example because of a tie.
    """
    proposed = proposal(consensus)
    human, has_other_labels = _human_values(label, proposed["root_cause_step"])
    out: dict[str, str] = {}
    for name, value in human.items():
        suggestion = proposed[name]
        if suggestion in (None, ""):
            if value is not None:
                out[name] = "added" if suggestion is None else "edited"
        elif value is None:
            out[name] = "rejected"
        else:
            out[name] = "accepted" if value == suggestion else "edited"
    # The consensus never covers these, so any content in them comes from the human.
    if has_other_labels:
        out["other_step_labels"] = "added"
    if label.get("propagation_events"):
        out["propagation_events"] = "added"
    return out


def build_assistance(
    label: dict[str, Any],
    *,
    existing: dict[str, Any] | None,
    shown_run_ids: list[str],
    run_id: str | None = None,
    consensus: dict[str, Any] | None = None,
    used_as_starting_point: bool = False,
) -> dict[str, Any]:
    """The `assistance` block for a record about to be saved.

    `shown_run_ids` lists the runs this annotator has seen for this episode, now
    or earlier. Hiding pre-labels again does not make a label blind.
    """
    previous = (existing or {}).get("assistance") or {}
    previous_mode = assistance_mode(existing)

    if not shown_run_ids and previous_mode != "assisted":
        out: dict[str, Any] = {"mode": "blind"}
        if previous_mode == "unknown" or previous.get("prior_mode"):
            out["prior_mode"] = "unknown"
        return out

    out = {
        "mode": "assisted",
        "prelabel_run_id": run_id
        or (shown_run_ids[-1] if shown_run_ids else previous.get("prelabel_run_id")),
        "used_as_starting_point": used_as_starting_point
        or bool(previous.get("used_as_starting_point")),
        "per_field": compare_with_consensus(label, consensus) if consensus else {},
    }
    if previous.get("version_before_assistance"):
        out["version_before_assistance"] = deepcopy(previous["version_before_assistance"])
    elif previous_mode in ("blind", "unknown"):
        out["version_before_assistance"] = deepcopy(existing)
    return out

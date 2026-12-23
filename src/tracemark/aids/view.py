"""What the aid model may see, and the checks that keep sealed data out."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from tracemark.llm.trace_text import events_view, view_sha256

# The outcome, reward, step outcome and all metadata are left out on purpose.
# Annotators see them, but a model that knows the answer could steer its notes.
EVENT_FIELDS = (
    "action_type",
    "action_name",
    "tool_name",
    "tool_args",
    "agent_thought",
    "action_payload",
    "observation",
    "state_snapshot",
)

# Names that datasets and our own export scripts use for reference labels.
_SEALED_NAME = re.compile(
    r"\b(?:mistake_(?:agent|step|reason)"
    r"|reference_(?:label|(?:ui_|native_)?step)"
    r"|(?:critical_)?failure_step"
    r"|decisive(?:_error)?_step"
    r"|root_cause(?:_step)?"
    r"|inject(?:ed|ion)_\w+"
    r"|gold_(?:step|label)"
    r"|native_to_ui_step"
    r"|adapter_format_diagnostics"
    r"|step_labels)\b",
    re.IGNORECASE,
)
_SEALED_FOLDERS = (("data", "private"), ("data", "raw"))
_SEALED_PARENTS = {"annotations", "prelabels"}
_SEALED_FILE = re.compile(r"gold|reference|label|sealed", re.IGNORECASE)


class SealedDataError(ValueError):
    """The input is, or contains, something annotators must not see."""


def check_input_path(path: Path) -> None:
    """Refuse raw data, private references and label files. Links are followed first."""
    for p in (path.absolute(), path.resolve()):
        folders = p.parent.parts
        if (
            any(pair in _SEALED_FOLDERS for pair in zip(folders, folders[1:]))
            or p.parent.name in _SEALED_PARENTS
            or _SEALED_FILE.search(p.name)
        ):
            raise SealedDataError(
                f"{path} looks like raw data, a reference file or a label file. "
                "Use the normalized.jsonl that annotators open."
            )


# A quoted value right after a status or stage field, as in: Status = 'Not Started'
_STATUS_VALUE = re.compile(
    r"""(?:status|stage)\w*["']?\s*[:=]\s*(["'])([^"'\n]{1,40})\1""", re.IGNORECASE
)


@dataclass(frozen=True)
class TraceFacts:
    """What the aid rules need to know about a trace."""

    steps: frozenset[int]
    tool_steps: frozenset[int]
    status_values: frozenset[str]


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            # Keeps the field name beside its value.
            yield from [f"{k}: '{v}'"] if isinstance(v, str) else []
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def trace_facts(trace: dict[str, Any]) -> TraceFacts:
    events = trace.get("events") or []
    tool_steps = {
        int(e.get("step_index", 0))
        for e in events
        if e.get("observation")
        and (
            e.get("tool_name")
            or e.get("tool_args")
            or str(e.get("action_type") or "").startswith("tool")
        )
    }
    values = {
        m.group(2) for text in _strings(aid_view(trace)) for m in _STATUS_VALUE.finditer(text)
    }
    return TraceFacts(
        steps=frozenset(int(e.get("step_index", 0)) for e in events),
        tool_steps=frozenset(tool_steps),
        status_values=frozenset(values),
    )


def _keys(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from _keys(v)
    elif isinstance(value, list):
        for v in value:
            yield from _keys(v)


def _reasoning_stops_early(trace: dict[str, Any]) -> bool:
    """True if thoughts appear regularly and then end well before the trace does.

    In Who&When Pro the last thought sits right before the injected step.
    """
    has = [bool(str(e.get("agent_thought") or "").strip()) for e in trace.get("events") or []]
    steps = [i for i, present in enumerate(has) if present]
    if not steps:
        return False
    tail = len(has) - 1 - steps[-1]
    longest_gap = max((b - a - 1 for a, b in zip(steps, steps[1:])), default=0)
    return tail >= 3 and tail > 2 * longest_gap


def aid_view(trace: dict[str, Any]) -> dict[str, Any]:
    """The goal and the listed event fields. Nothing else is ever sent."""
    return {"goal": trace.get("goal"), "events": events_view(trace, EVENT_FIELDS)}


def aid_trace_sha256(trace: dict[str, Any]) -> str:
    return view_sha256(aid_view(trace))


def check_trace(trace: dict[str, Any]) -> None:
    """Raise if the trace holds a reference label or the known reasoning cutoff."""
    found = {k for k in _keys(trace) if _SEALED_NAME.search(k)}
    text = json.dumps(aid_view(trace), ensure_ascii=False)
    found |= {m.group(0) for m in _SEALED_NAME.finditer(text)}
    if found:
        raise SealedDataError(f"trace contains reference fields: {', '.join(sorted(found))}")
    if _reasoning_stops_early(trace):
        raise SealedDataError(
            "the reasoning stops partway, which can mark the failure step. "
            "Remove the reasoning from every trace first"
        )
